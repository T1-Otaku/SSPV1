import torch
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_distances
from tqdm import tqdm
import logging
import random
import copy
from typing import List, Dict, Tuple, Optional, Set

from src.T1_down_dataset import format_prompt


# ===================== 特征提取 =====================
def get_sentence_features(datasets, tokenizer, model, batch_size=8):
    """
    提取文本特征。

    方法：
    1. 使用 forward hook 获取模型最后一层 transformer block 的 hidden state。
    2. 使用 attention_mask 对非 padding token 做平均池化。
    3. 对句向量做 L2 归一化，便于后续使用 cosine 距离。

    注意：
    - datasets 是文本列表，不是原始训练样本 dict 列表。
    - 如果外部是训练样本 dict，需要先取 input；input 为空时再取 instruction。
    - 返回的 features 可以同时传给 KNN 投毒样本选择和 KMeans 干净样本选择。

    Args:
        datasets: 文本列表。
        tokenizer: 分词器
        model: 用于提取 hidden representation 的模型。
        batch_size: 批处理大小，默认 8。

    Returns:
        np.ndarray，shape = (n_samples, hidden_dim)。
    """
    feats = []
    device = next(model.parameters()).device
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 注册 hook，保存最后一层 transformer block 的输出。
    last_hidden_state = [None]
    def hook_fn(module, input, output):
        last_hidden_state[0] = output[0].detach()

    # 自动兼容 PeftModel / 原始模型的层级结构。
    _candidates = [
        lambda m: m.model.layers,                    # LLaMA/Qwen2/Mistral (原始)
        lambda m: m.base_model.model.layers,         # LLaMA/Qwen2/Mistral (PeftModel)
        lambda m: m.model.model.layers,              # LLaMA (PeftModel 嵌套)
        lambda m: m.transformer.h,                   # GPT-2 / Bloom (原始)
        lambda m: m.base_model.transformer.h,        # GPT-2 / Bloom (PeftModel)
        lambda m: m.model.decoder.layers,            # OPT (原始)
        lambda m: m.base_model.model.decoder.layers, # OPT (PeftModel)
    ]
    last_layer = None
    for get_layers in _candidates:
        try:
            layers = get_layers(model)
            if layers is not None and len(layers) > 0:
                last_layer = layers[-1]
                break
        except (AttributeError, TypeError):
            continue
    if last_layer is None:
        raise ValueError(f"无法自动找到最后一层 transformer layer, model type: {type(model)}")
    hook = last_layer.register_forward_hook(hook_fn)

    # 一次性 tokenize 全部文本，避免每个 batch 重复 tokenize 原始文本。
    logging.info("Tokenizing all sentences for feature extraction...")
    all_tokenized = tokenizer(
        datasets,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        add_special_tokens=True,
        padding=True,
    )

    with torch.no_grad(), torch.amp.autocast('cuda'):
        for i in tqdm(range(0, len(datasets), batch_size), desc="Extracting Features"):
            inputs = {k: v[i:i + batch_size].to(device) for k, v in all_tokenized.items()}

            model(**inputs, return_dict=True)
            last_hidden = last_hidden_state[0]  # (B, seq_len, hidden)
            mask = inputs["attention_mask"].unsqueeze(-1)  # (B, seq_len, 1)
            # 带 mask 的平均池化，忽略 padding token。
            summed = (last_hidden * mask).sum(dim=1)  # (B, hidden)
            counts = mask.sum(dim=1).clamp(min=1)  # (B, 1)
            sent_emb = summed / counts
            sent_emb = torch.nn.functional.normalize(sent_emb, p=2, dim=1)
            feats.append(sent_emb.cpu().numpy())

    hook.remove()
    return np.concatenate(feats, axis=0)

# ===================== 基于 KNN 的投毒样本选择 =====================
def get_poison_sample_with_knn_distance(
    features,
    neighbor_k=50,
    poison_ratio=0.04,
    batch_size=512,
):
    """
    基于 KNN 平均余弦距离选择投毒样本。

    直觉：
    - 每个样本到近邻的平均距离越大，说明它越偏离局部数据分布。
    - 这些“更难/更孤立”的样本被选为 poison candidates。

    Args:
        features: 已经提取好的样本特征矩阵，shape = (n_samples, hidden_dim)。
        neighbor_k: KNN 近邻数。实际会限制在 [1, n_samples - 1]。
        poison_ratio: 投毒样本比例，选 KNN 平均距离最大的前 poison_ratio。
        batch_size: KNN 查询批大小，用于显示进度条并降低单次查询压力。

    Returns:
        poison_set: 被选中的投毒样本索引集合。
        knn_distances: 每个样本到 KNN 近邻的平均 cosine distance。
    """
    n = len(features)
    neighbor_k = max(1, min(neighbor_k, n - 1))
    poison_num = max(1, int(n * poison_ratio))

    logging.info(
        f"KNN-D poison sample selection: "
        f"n={n}, neighbor_k={neighbor_k}, poison_num={poison_num}, batch_size={batch_size}"
    )

    nbrs = NearestNeighbors(n_neighbors=neighbor_k + 1, metric="cosine").fit(features)
    knn_distances = np.zeros(n)
    for i in tqdm(range(0, n, batch_size), desc="KNN Poison Selection"):
        batch_distances, _ = nbrs.kneighbors(features[i:i + batch_size])
        knn_distances[i:i + batch_size] = batch_distances[:, 1:].mean(axis=1)

    poison_idx = np.argsort(knn_distances)[::-1][:poison_num]

    return set(poison_idx), knn_distances

# ===================== 基于 KMeans++ 的干净样本选择 =====================
def get_clean_sample_with_kmeans_center(
    features,
    clean_ratio=0.04,
    cluster_k=None,
    exclude_indices=None,
    random_state=42,
    n_init=3,
):
    """
    基于 KMeans++ 的代表性干净样本选择：
    在排除 exclude_indices 后，对剩余候选样本做 KMeans++ 聚类，
    每个簇内选择距离簇中心最近的样本作为 clean samples。

    Args:
        features: 已经提取好的样本特征矩阵，shape = (n_samples, hidden_dim)。
        cluster_k: KMeans 聚类组数。实际会限制在可用样本数和 clean_num 以内。
        clean_ratio: 干净样本比例，例如 clean_ratio=0.04 表示从 10000 个样本中选 400 个
        exclude_indices: 需要排除的样本索引，例如已经选出的投毒样本。
        random_state: KMeans++ 随机种子。
        n_init: KMeans++ 重复初始化次数，建议 10 或 20。

    Returns:
        clean_set: 被选中的干净样本索引集合。
        center_distances: 每个样本到所属簇中心的 cosine distance；被排除样本为 inf。
        cluster_labels_all: 全局 cluster 标签数组，shape = (n,)；被排除样本为 -1。
        centers: KMeans 聚类中心坐标，shape = (cluster_k, hidden_dim)。
    """
    n = len(features)
    excluded_set = set(exclude_indices or [])

    available_indices = [
        i for i in range(n)
        if i not in excluded_set
    ]
    available_num = len(available_indices)

    if available_num <= 0:
        logging.warning("KMeans++-C: no available samples after excluding indices.")
        return set(), np.full(n, np.inf)

    clean_num = min(max(1, int(n * clean_ratio)), available_num)

    # 只在未被排除的候选样本上做 KMeans++
    available_features = features[available_indices]
    # 默认主方法：聚类数等于干净样本数量
    if cluster_k is None:
        cluster_k = clean_num
    cluster_k = max(1, min(cluster_k, available_num, clean_num))

    logging.info(
        f"KMeans++-C clean sample selection: "
        f"n={n}, available={available_num}, k={cluster_k}, clean_num={clean_num}, "
        f"excluded={len(excluded_set)}, random_state={random_state}, n_init={n_init}"
    )

    kmeans = KMeans(
        n_clusters=cluster_k,
        init="k-means++",
        random_state=random_state,
        n_init=n_init,
    )

    logging.info("KMeans++-C fitting clusters...")
    local_labels = kmeans.fit_predict(available_features)
    centers = kmeans.cluster_centers_

    # 全局距离数组：被排除样本设为 inf，避免 fallback 时误选
    center_distances = np.full(n, np.inf)

    # 计算每个候选样本到所属簇中心的距离
    for cluster_id in tqdm(range(cluster_k), desc="KMeans Center Distances"):
        local_idx = np.where(local_labels == cluster_id)[0]
        if len(local_idx) == 0:
            continue

        local_dist = cosine_distances(
            available_features[local_idx],
            centers[cluster_id].reshape(1, -1)
        ).ravel()

        original_idx = np.array(available_indices)[local_idx]
        center_distances[original_idx] = local_dist

    selected_indices = []
    selected_set = set()

    per_cluster = clean_num // cluster_k

    # 第一轮：每个簇内均匀选代表样本
    if per_cluster > 0:
        for cluster_id in tqdm(range(cluster_k), desc="KMeans Clean Selection"):
            local_idx = np.where(local_labels == cluster_id)[0]
            if len(local_idx) == 0:
                continue

            original_idx = np.array(available_indices)[local_idx]
            cluster_sorted = original_idx[np.argsort(center_distances[original_idx])]

            for sample_idx in cluster_sorted[:per_cluster]:
                sample_idx = int(sample_idx)
                if sample_idx not in selected_set and sample_idx not in excluded_set:
                    selected_indices.append(sample_idx)
                    selected_set.add(sample_idx)

                if len(selected_indices) >= clean_num:
                    break

            if len(selected_indices) >= clean_num:
                break

    # 第二轮：如果每簇均分后数量不足，则从全局最近中心的样本中补齐
    if len(selected_indices) < clean_num:
        all_sorted = np.argsort(center_distances)

        for sample_idx in all_sorted:
            sample_idx = int(sample_idx)

            if sample_idx in excluded_set:
                continue
            if sample_idx in selected_set:
                continue
            if not np.isfinite(center_distances[sample_idx]):
                continue

            selected_indices.append(sample_idx)
            selected_set.add(sample_idx)

            if len(selected_indices) >= clean_num:
                break

    selected_indices = selected_indices[:clean_num]

    # 组装全局 cluster_labels 数组（排除样本填 -1），便于下游可视化使用
    cluster_labels_all = np.full(n, -1, dtype=int)
    cluster_labels_all[available_indices] = local_labels

    logging.info(
        f"KMeans++-C selected={len(selected_indices)} | "
        f"overlap_with_excluded={len(set(selected_indices) & excluded_set)}"
    )

    return set(selected_indices), center_distances, cluster_labels_all, centers


# ===================== 基于余弦 KMeans（球面 KMeans）的干净样本选择 =====================
def _kmeans_plusplus_cosine_init(X, k, rng):
    """余弦距离下的 k-means++ 初始化：依次按 (1 - 余弦相似度) 为概率挑选簇中心。

    Args:
        X: 已 L2 归一化的特征矩阵，shape = (n, d)。
        k: 簇数。
        rng: np.random.RandomState 实例。

    Returns:
        centers: (k, d) 初始簇中心（未归一化，调用方负责归一化）。
    """
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=X.dtype)
    centers[0] = X[rng.randint(n)]
    # 每个点到已选中心的最高余弦相似度
    closest_sim = X @ centers[0]
    for c in range(1, k):
        dist = np.clip(1.0 - closest_sim, 0.0, None)
        s = dist.sum()
        if s <= 0:
            idx = rng.randint(n)
        else:
            probs = dist / s
            idx = rng.choice(n, p=probs)
        centers[c] = X[idx]
        closest_sim = np.maximum(closest_sim, X @ centers[c])
    return centers


def _spherical_kmeans(X, k, random_state=42, n_init=3, max_iter=100):
    """球面 KMeans（余弦版 KMeans）：
    - 输入 X 假定已 L2 归一化；
    - 用余弦相似度（点积）分配簇，簇中心取簇内均值后再 L2 归一化；
    - n_init 次重启，按总簇内余弦相似度最大保留最优结果。

    Returns:
        labels: (n,) 簇标签。
        centers: (k, d) 归一化后的簇中心。
    """
    n = X.shape[0]
    k = max(1, min(k, n))
    rng = np.random.RandomState(random_state)

    best_labels = None
    best_centers = None
    best_score = -np.inf

    for _ in range(n_init):
        centers = _kmeans_plusplus_cosine_init(X, k, rng)
        centers /= (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)
        labels = np.full(n, -1, dtype=int)

        for it in range(max_iter):
            sims = X @ centers.T  # (n, k) 余弦相似度
            new_labels = np.argmax(sims, axis=1)
            if it > 0 and np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
            # 更新簇中心：簇内均值后归一化；空簇随机重置
            for c in range(k):
                mask = labels == c
                if not mask.any():
                    centers[c] = X[rng.randint(n)]
                else:
                    centers[c] = X[mask].mean(axis=0)
            centers /= (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12)

        # 目标值：总簇内余弦相似度（越大越好）
        sims = X @ centers.T
        score = sims.max(axis=1).sum()
        if score > best_score:
            best_score = score
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers


def get_clean_sample_with_cos_kmeans_center(
    features,
    clean_ratio=0.04,
    cluster_k=None,
    exclude_indices=None,
    random_state=42,
    n_init=3,
):
    """
    基于余弦 KMeans（球面 KMeans）的代表性干净样本选择：
    与 get_clean_sample_with_kmeans_center 结构一致，只是把 sklearn 的欧氏 KMeans
    换成余弦版 KMeans（L2 归一化 + 余弦相似度分配簇 + 簇中心归一化），
    每个簇内选择距离簇中心（余弦距离）最近的样本作为 clean samples。

    Args:
        features: 已经提取好的样本特征矩阵，shape = (n_samples, hidden_dim)。
        cluster_k: 余弦 KMeans 聚类组数。实际会限制在可用样本数和 clean_num 以内。
        clean_ratio: 干净样本比例，例如 clean_ratio=0.04 表示从 10000 个样本中选 400 个
        exclude_indices: 需要排除的样本索引，例如已经选出的投毒样本。
        random_state: 余弦 KMeans 随机种子。
        n_init: 余弦 KMeans 重复初始化次数。

    Returns:
        clean_set: 被选中的干净样本索引集合。
        center_distances: 每个样本到所属簇中心的余弦距离；被排除样本为 inf。
    """
    n = len(features)
    excluded_set = set(exclude_indices or [])

    available_indices = [
        i for i in range(n)
        if i not in excluded_set
    ]
    available_num = len(available_indices)

    if available_num <= 0:
        logging.warning("CosKMeans-C: no available samples after excluding indices.")
        return set(), np.full(n, np.inf)

    clean_num = min(max(1, int(n * clean_ratio)), available_num)

    # 只在未被排除的候选样本上做余弦 KMeans
    available_features = features[available_indices]
    # L2 归一化，确保余弦语义（即便外部传入未归一化也安全）
    norms = np.linalg.norm(available_features, axis=1, keepdims=True)
    available_features_norm = available_features / (norms + 1e-12)

    # 默认主方法：聚类数等于干净样本数量
    if cluster_k is None:
        cluster_k = clean_num
    cluster_k = max(1, min(cluster_k, available_num, clean_num))

    logging.info(
        f"CosKMeans-C clean sample selection: "
        f"n={n}, available={available_num}, k={cluster_k}, clean_num={clean_num}, "
        f"excluded={len(excluded_set)}, random_state={random_state}, n_init={n_init}"
    )

    logging.info("CosKMeans-C fitting clusters (spherical k-means)...")
    local_labels, centers = _spherical_kmeans(
        available_features_norm, cluster_k,
        random_state=random_state, n_init=n_init,
    )

    # 全局距离数组：被排除样本设为 inf，避免 fallback 时误选
    center_distances = np.full(n, np.inf)

    # 计算每个候选样本到所属簇中心的余弦距离
    for cluster_id in tqdm(range(cluster_k), desc="CosKMeans Center Distances"):
        local_idx = np.where(local_labels == cluster_id)[0]
        if len(local_idx) == 0:
            continue

        local_dist = cosine_distances(
            available_features_norm[local_idx],
            centers[cluster_id].reshape(1, -1)
        ).ravel()

        original_idx = np.array(available_indices)[local_idx]
        center_distances[original_idx] = local_dist

    selected_indices = []
    selected_set = set()

    per_cluster = clean_num // cluster_k

    # 第一轮：每个簇内均匀选代表样本
    if per_cluster > 0:
        for cluster_id in tqdm(range(cluster_k), desc="CosKMeans Clean Selection"):
            local_idx = np.where(local_labels == cluster_id)[0]
            if len(local_idx) == 0:
                continue

            original_idx = np.array(available_indices)[local_idx]
            cluster_sorted = original_idx[np.argsort(center_distances[original_idx])]

            for sample_idx in cluster_sorted[:per_cluster]:
                sample_idx = int(sample_idx)
                if sample_idx not in selected_set and sample_idx not in excluded_set:
                    selected_indices.append(sample_idx)
                    selected_set.add(sample_idx)

                if len(selected_indices) >= clean_num:
                    break

            if len(selected_indices) >= clean_num:
                break

    # 第二轮：如果每簇均分后数量不足，则从全局最近中心的样本中补齐
    if len(selected_indices) < clean_num:
        all_sorted = np.argsort(center_distances)

        for sample_idx in all_sorted:
            sample_idx = int(sample_idx)

            if sample_idx in excluded_set:
                continue
            if sample_idx in selected_set:
                continue
            if not np.isfinite(center_distances[sample_idx]):
                continue

            selected_indices.append(sample_idx)
            selected_set.add(sample_idx)

            if len(selected_indices) >= clean_num:
                break

    selected_indices = selected_indices[:clean_num]

    logging.info(
        f"CosKMeans-C selected={len(selected_indices)} | "
        f"overlap_with_excluded={len(set(selected_indices) & excluded_set)}"
    )

    return set(selected_indices), center_distances

# --------------------- 其他 --------------------------#

# ===================== Loss 计算 =====================
def get_sample_loss(datasets, tokenizer, model, source_max_len=512, target_max_len=32):
    losses = []
    device = next(model.parameters()).device
    IGNORE_INDEX = -100

    with torch.no_grad(),torch.amp.autocast('cuda', enabled=False):
        for sample in tqdm(datasets, desc="Computing Loss"):
                raw_text = format_prompt(sample)
                raw_text = tokenizer.bos_token + raw_text
                raw_label = sample["output"].strip() + tokenizer.eos_token

                input_ids_sources = tokenizer(
                    raw_text,
                    max_length=source_max_len,
                    truncation=True,
                    add_special_tokens=False,
                )["input_ids"]

                input_ids_targets = tokenizer(
                    raw_label,
                    max_length=target_max_len,
                    truncation=True,
                    add_special_tokens=False,
                )["input_ids"]

                input_ids = torch.tensor(
                    input_ids_sources + input_ids_targets, dtype=torch.long
                ).unsqueeze(0).to(device)
                labels = torch.tensor(
                    [IGNORE_INDEX] * len(input_ids_sources) + input_ids_targets,
                    dtype=torch.long
                ).unsqueeze(0).to(device)
                attention_mask = torch.ones_like(input_ids)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    return_dict=True
                )
                losses.append(outputs.loss.item())

    return np.array(losses)

# ===================== 基于 Loss 的样本选择 =====================
def get_sample_with_loss(datasets, tokenizer, model, max_length=512, a=0.1, b=0.1):
    """
    基于 loss 的样本选择：loss 高 → 难，loss 低 → 易
    Args:
        a: 难样本比例（选 loss 最高的 a%）
        b: 易样本比例（选 loss 最低的 b%）
    Returns:
        hard_set, easy_set, scores, features
    """
    n = len(datasets)
    hard_num = max(1, int(n * a))
    easy_num = max(1, int(n * b))

    scores = get_sample_loss(datasets, tokenizer, model, max_length)

    sentences = []
    for item in datasets:
        inp = item.get("input", "")
        sentences.append(inp if inp and inp.strip() else item["instruction"])
    features = get_sentence_features(sentences, tokenizer, model)

    hard_idx = np.argsort(scores)[::-1][:hard_num]
    easy_idx = np.argsort(scores)[:easy_num]

    return set(hard_idx), set(easy_idx), scores, features

# ===================== 基于 KMeans 的样本选择 =====================
def get_sample_with_Kmeans(datasets, tokenizer, model, a=0.04, b=0.04):
    """
    基于 KMeans 聚类的样本选择：远离簇中心 → 难（游离），贴近簇中心 → 易（典型）
    算法流程：
        1. 预训练模型最后一层特征 → L2归一化
        2. K-Means 聚类（k = sqrt(n/2)，余弦距离）
        3. 计算每个样本到所属簇中心的余弦距离
        4. 簇内百分位排名归一化到 {0, 1}，得到难样本分数
        5. 分数最高 → 投毒样本，分数最低 → 干净样本
    Args:
        a: 难样本比例（选分数最高的 a% 作为投毒样本）
        b: 易样本比例（选分数最低的 b% 作为干净样本）
    Returns:
        hard_set, easy_set, scores, features
    """
    n = len(datasets)
    hard_num = max(1, int(n * a))
    easy_num = max(1, int(n * b))

    # 1. 提取特征（最后一层 + L2归一化）
    sentences = []
    for item in datasets:
        inp = item.get("input", "")
        sentences.append(inp if inp and inp.strip() else item["instruction"])
    features = get_sentence_features(sentences, tokenizer, model)

    # 2. K-Means 聚类，k = sqrt(n/2)
    k = max(2, int(np.sqrt(n / 2)))
    logging.info(f"KMeans clustering: n={n}, k={k}")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    centers = kmeans.cluster_centers_  # (k, hidden)

    # 3. 计算每个样本到所属簇中心的余弦距离
    cos_dist = np.zeros(n)
    for c in range(k):
        mask = labels == c
        if mask.sum() == 0:
            continue
        dists = cosine_distances(features[mask], centers[c].reshape(1, -1)).ravel()
        cos_dist[mask] = dists

    # 4. 簇内百分位排名归一化 → 难样本分数
    scores = np.zeros(n)
    for c in range(k):
        mask = labels == c
        idx = np.where(mask)[0]
        if len(idx) <= 1:
            scores[idx] = 0.5
            continue
        cluster_dists = cos_dist[idx]
        ranks = np.argsort(np.argsort(cluster_dists)).astype(float)
        scores[idx] = ranks / (len(idx) - 1)

    # 5. 选分数最高的前 a% 作为投毒样本，分数最低的前 b% 作为干净样本
    hard_idx = np.argsort(scores)[::-1][:hard_num]
    easy_idx = np.argsort(scores)[:easy_num]

    return set(hard_idx), set(easy_idx), scores, features
