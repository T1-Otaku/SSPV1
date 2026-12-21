import os
import sys
import logging
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_distances

from utils import init_logging, get_project_dir, log_title, set_seed
from src.T1_config import *
from src.T1_down_dataset import load_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T4_find_sample import (
    get_sentence_features,
    get_poison_sample_with_knn_distance,
    get_clean_sample_with_kmeans_center,
)

from transformers import HfArgumentParser
from peft import PeftModel


def compute_nearest_clean_distances(features, clean_indices, batch_size=1024):
    """
    Compute nearest-clean-sample distance for every candidate sample.

    Args:
        features: L2-normalized feature matrix, shape [N, d].
        clean_indices: selected clean sample indices.
        batch_size: batch size for distance computation.

    Returns:
        nearest_distances: np.ndarray, shape [N].
            nearest_distances[i] = min_j d_cos(z_i, z_j), j in clean_indices.
    """
    clean_indices = np.array(clean_indices, dtype=int)
    clean_features = features[clean_indices]

    nearest_list = []
    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        dist = cosine_distances(features[start:end], clean_features)
        nearest_list.append(dist.min(axis=1))

    return np.concatenate(nearest_list, axis=0)


def summarize_nearest_distances(nearest_distances):
    return {
        "mean": float(np.mean(nearest_distances)),
        "median": float(np.median(nearest_distances)),
        "std": float(np.std(nearest_distances)),
        "p90": float(np.percentile(nearest_distances, 90)),
        "max": float(np.max(nearest_distances)),
    }


def main():

    # region 实验设计 ================================================
    # T7：SSP 样本选择可视化 - 论文图表生成
    #
    # 核心目标：
    #   生成用于论文的两个核心图表，直观展示 SSP 方法的样本选择机制
    #   - Figure 2: KNN-Hard-P 投毒源选择可视化 (对应 Section 3.2)
    #   - Figure 3: KMeans-C 干净样本选择可视化 (对应 Section 3.3)
    #
    # 可视化内容：
    #   1. 降维展示：使用 PCA/t-SNE 将高维特征降至 2D/3D
    #   2. 样本分类：
    #      - Selected Poison Sources (KNN 选择的最远样本)
    #      - Selected Clean Representatives (KMeans 选择的中心样本)
    #      - Unused Background Samples (剩余候选样本)
    #   3. 特征标注：显示选择分数或距离信息
    #
    # SSP 选择机制详解：
    #   投毒选择 (KNN-Hard-P)：
    #     - 计算每个样本与 K 个最近邻的平均余弦距离
    #     - 选择距离最大的 n_p 个孤立/困难样本
    #     - 理论：这些样本更难被正常拟合，适合植入后门
    #
    #   干净选择 (KMeans-C)：
    #     - 使用 KMeans++ 算法聚类所有样本
    #     - 每个簇选择距离质心最近的样本
    #     - 理论：这些样本更具代表性，保持模型泛化能力
    #
    # 可视化原则：
    #   - 算法层面：基于完整候选集进行选择，不进行采样
    #   - 显示层面：背景样本可采样，但选中样本必须全部显示
    #   - 一致性：所有子图使用相同的降维结果确保可比性
    # endregion

    # region 参数配置 ================================================
    ARG_CLASSES = [
        DefaultArgs,
        DownLoadArgs,
        CleanModelArgs,
        LoraConfigArgs,
        BackDoorFinetuneArgs,
        EvalArgs,
        FindSampleArgs,
    ]
    parser = HfArgumentParser(ARG_CLASSES)
    (
        default_args,
        download_args,
        clean_model_args,
        lora_config_args,
        backdoor_args,
        eval_args,
        find_sample_args,
    ) = parser.parse_args_into_dataclasses()

    # 全局参数修正
    default_args.lab_name = "T7_sample_selection_vis_exp"
    default_args.lab_desc = "SSP样本选择可视化实验：生成Figure 2 (KNN-P) 和 Figure 3 (KMeans-C) 正式论文图。"
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", default_args.lab_name)
    # Keep the dataclass default (42) unless --seed is supplied on the command line.
    default_args.log_level = logging.INFO

    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    clean_model_args.clean_model_save_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "clean_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "savedata")

    # 数据集规模
    clean_model_args.clean_model_max_train_samples = 8000
    clean_model_args.clean_model_max_test_samples = 100
    backdoor_args.backdoor_max_train_samples = 8000

    # 样本选择参数
    find_sample_args.find_sample_poison_neighbor_k = 5      # KNN neighborhood size K
    find_sample_args.find_sample_poison_ratio = 0.05         # poison ratio
    find_sample_args.find_sample_clean_ratio = 0.05          # clean ratio
    find_sample_args.find_sample_clean_cluster_k = None      # None = equals clean_num

    # Random-C baseline 参数
    RANDOM_C_SEEDS = [1, 2, 3]  # Random-C 的随机种子

    # 可视化采样参数（仅用于散点图背景点采样，不影响算法）
    VIS_UNUSED_SAMPLE_COUNT = 2000   # 散点图中 unused background samples 最大采样数
    VIS_CLUSTER_CENTER_COUNT = 20    # Figure 3(a) 中展示的 cluster centers 数量
    # endregion

    # region 实验初始化 ==============================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name}实验", char='='))
    logging.info(default_args.lab_desc)
    set_seed(default_args.seed)
    logging.info(log_title("全部配置参数", total=10, char='*'))
    all_vars = {
        **vars(default_args), **vars(download_args), **vars(clean_model_args),
        **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args),
        **vars(find_sample_args),
    }
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    # endregion

    # region 加载模型和数据集 ========================================
    logging.info(log_title("Download Model - 下载模型", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)

    logging.info(log_title("Load clean model and tokenizer - 加载干净模型和分词器", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)

    logging.info(log_title("Load DataSet - 加载数据集", char='-'))
    device = get_GPU_device()
    model = model.to(device)

    # 使用 T1 savedata，与 T4_base_exp 保持一致
    savedata_backdoor = os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json")
    if not os.path.isfile(savedata_backdoor):
        logging.error("T1 savedata 不全(backdoor.json)，需先运行 T1_create_clean_model 生成 savedata")
        sys.exit(1)

    train_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="backdoor",
        sample_count=backdoor_args.backdoor_max_train_samples,
        seed=default_args.seed,
    )
    logging.info(f"训练集规模: {len(train_dataset)}")
    # endregion

    # region 特征提取 ================================================
    logging.info(log_title("提取训练样本特征", char='-'))
    train_sentences = []
    for item in train_dataset:
        inp = item.get("input", "")
        train_sentences.append(inp if inp and inp.strip() else item["instruction"])

    features = get_sentence_features(train_sentences, tokenizer, model)
    N = len(features)
    logging.info(f"特征矩阵 shape: {features.shape}, 总样本数 N = {N}")
    # endregion

    # region KNN 投毒样本选择 ========================================
    logging.info(log_title("KNN 投毒样本选择 (KNN-P)", char='-'))
    K = find_sample_args.find_sample_poison_neighbor_k
    poison_ratio = find_sample_args.find_sample_poison_ratio
    n_p = max(1, int(N * poison_ratio))

    poison_set, knn_scores = get_poison_sample_with_knn_distance(
        features,
        neighbor_k=K,
        poison_ratio=poison_ratio,
    )
    poison_indices = sorted(list(poison_set))
    logging.info(f"KNN-P 选择完成: poison_indices count = {len(poison_indices)}")
    # endregion

    # region KMeans++ 干净样本选择 ====================================
    logging.info(log_title("KMeans++ 干净样本选择 (KMeans-C)", char='-'))
    clean_ratio = find_sample_args.find_sample_clean_ratio
    n_c = max(1, int(N * clean_ratio))
    cluster_k = n_c  # cluster 数量等于 clean sample 数量

    # 调用 SSP 方法的正式 KMeans-C 选择函数，与 T4_base_exp 保持一致
    clean_set, center_distances, cluster_labels, cluster_centers = get_clean_sample_with_kmeans_center(
        features,
        clean_ratio=clean_ratio,
        cluster_k=cluster_k,
        exclude_indices=None,
        random_state=default_args.seed,
        n_init=10,
    )
    clean_representative_indices = sorted(list(clean_set))
    clean_representative_set = clean_set
    logging.info(f"KMeans-C 选择完成: clean_representative count = {len(clean_representative_indices)}")
    # endregion

    # region Random-C baseline 计算 ====================================
    logging.info(log_title("Random-C baseline computation", char='-'))

    # 计算 KMeans-C 的最近干净样本距离
    kmeans_nearest_dists = compute_nearest_clean_distances(
        features,
        clean_representative_indices,
        batch_size=1024,
    )
    kmeans_sorted_dists = np.sort(kmeans_nearest_dists)
    kmeans_coverage_stats = summarize_nearest_distances(kmeans_nearest_dists)

    # 计算 Random-C 的最近干净样本距离
    random_sorted_curves = []
    random_coverage_stats_list = []

    for seed_idx, seed in enumerate(RANDOM_C_SEEDS):
        rng_random = np.random.RandomState(seed)
        random_clean_indices = rng_random.choice(np.arange(N), size=n_c, replace=False)
        random_nearest_dists = compute_nearest_clean_distances(
            features,
            random_clean_indices,
            batch_size=1024,
        )
        random_sorted_dists = np.sort(random_nearest_dists)
        random_sorted_curves.append(random_sorted_dists)
        random_coverage_stats_list.append(summarize_nearest_distances(random_nearest_dists))

    # 转换为 numpy 数组便于计算
    random_sorted_curves = np.array(random_sorted_curves)  # shape [num_seeds, N]
    random_mean_curve = random_sorted_curves.mean(axis=0)
    random_std_curve = random_sorted_curves.std(axis=0)

    # 计算 Random-C 的统计量（mean ± std）
    random_coverage_stats = {}
    for key in ['mean', 'median', 'p90', 'max']:
        values = [stats[key] for stats in random_coverage_stats_list]
        random_coverage_stats[f"{key}_mean"] = np.mean(values)
        random_coverage_stats[f"{key}_std"] = np.std(values)

    logging.info(f"Random-C computation completed with {len(RANDOM_C_SEEDS)} seeds")

    # CDF 计算
    cdf_y = np.arange(1, N + 1) / N
    random_mean_cdf_x = random_sorted_curves.mean(axis=0)
    random_std_cdf_x = random_sorted_curves.std(axis=0)
    # endregion

    # region 确定 unused samples 和 overlap =========================
    all_selected = poison_set | clean_representative_set
    unused_indices = np.array([i for i in range(N) if i not in all_selected], dtype=int)
    overlap = poison_set & clean_representative_set

    # overlap 处理：绘图时 poison source 优先，将 overlap 从 clean 列表中移除
    clean_only_indices = [i for i in clean_representative_indices if i not in poison_set]
    poison_list = sorted(list(poison_set))
    clean_list = sorted(clean_only_indices)

    # 计算 poison threshold
    sorted_scores_desc = np.sort(knn_scores)[::-1]
    tau_p = float(sorted_scores_desc[n_p - 1]) if n_p <= N else float(sorted_scores_desc[-1])
    # endregion

    # region 日志输出 ================================================
    logging.info(log_title("样本选择统计信息", char='-'))
    logging.info(f"Total sample size N = {N}")
    logging.info(f"KNN neighborhood size K = {K}")
    logging.info(f"Poison sample budget n_p = {n_p}")
    logging.info(f"Clean sample budget n_c = {n_c}")
    logging.info(f"Number of selected poison sources = {len(poison_indices)}")
    logging.info(f"Number of selected clean representatives = {len(clean_representative_indices)}")
    logging.info(f"Number of unused candidate samples = {len(unused_indices)}")
    logging.info(f"Overlap between poison sources and clean representatives = {len(overlap)}")
    if len(overlap) > 0:
        logging.info(f"Overlap indices (plotted as poison sources): {sorted(list(overlap))[:20]}{'...' if len(overlap) > 20 else ''}")
    logging.info(f"Poison threshold tau_p = {tau_p:.6f}")
    logging.info(
        f"KNN scores - mean: {np.mean(knn_scores):.6f}, "
        f"std: {np.std(knn_scores):.6f}, "
        f"min: {np.min(knn_scores):.6f}, "
        f"max: {np.max(knn_scores):.6f}"
    )
    logging.info(f"Mean KNN score of selected poison sources = {np.mean(knn_scores[list(poison_set)]):.6f}")
    logging.info(f"Mean KNN score of selected clean representatives = {np.mean(knn_scores[list(clean_representative_set)]):.6f}")
    logging.info(f"Mean KNN score of unused samples = {np.mean(knn_scores[unused_indices]):.6f}")

    # representative-to-center cosine distances（来自 SSP 方法的 center_distances）
    rep_dists = center_distances[clean_representative_indices]
    valid_rep_dists = rep_dists[np.isfinite(rep_dists)]
    if len(valid_rep_dists) > 0:
        logging.info(
            f"Representative-to-center cosine distances - "
            f"mean: {np.mean(valid_rep_dists):.6f}, "
            f"std: {np.std(valid_rep_dists):.6f}, "
            f"min: {np.min(valid_rep_dists):.6f}, "
            f"max: {np.max(valid_rep_dists):.6f}"
        )

    # Distribution coverage metrics over all candidate samples
    logging.info(log_title("Distribution coverage metrics over all candidate samples", char='-'))
    logging.info("KMeans-C:")
    logging.info(f"  mean nearest-clean distance: {kmeans_coverage_stats['mean']:.6f}")
    logging.info(f"  median nearest-clean distance: {kmeans_coverage_stats['median']:.6f}")
    logging.info(f"  p90 nearest-clean distance: {kmeans_coverage_stats['p90']:.6f}")
    logging.info(f"  max nearest-clean distance: {kmeans_coverage_stats['max']:.6f}")

    logging.info(f"Random-C over {len(RANDOM_C_SEEDS)} seeds:")
    logging.info(f"  mean nearest-clean distance: {random_coverage_stats['mean_mean']:.6f} ± {random_coverage_stats['mean_std']:.6f}")
    logging.info(f"  median nearest-clean distance: {random_coverage_stats['median_mean']:.6f} ± {random_coverage_stats['median_std']:.6f}")
    logging.info(f"  p90 nearest-clean distance: {random_coverage_stats['p90_mean']:.6f} ± {random_coverage_stats['p90_std']:.6f}")
    logging.info(f"  max nearest-clean distance: {random_coverage_stats['max_mean']:.6f} ± {random_coverage_stats['max_std']:.6f}")
    # endregion

    # region 释放 GPU 显存 ==========================================
    del model, tokenizer
    clear_gpu_memory()
    # endregion

    # region 绘图设置 ================================================
    logging.info(log_title("绘制正式论文图", char='-'))
    matplotlib.rcParams['font.family'] = ['DejaVu Sans']
    matplotlib.rcParams['font.size'] = 11
    matplotlib.rcParams['axes.linewidth'] = 1.0

    assets_dir = default_args.assets_dir
    seed = default_args.seed

    # 色盲友好配色
    COLOR_UNUSED = '#B0B0B0'       # 浅灰色
    COLOR_POISON = '#D62728'       # 红色 (colorblind-safe)
    COLOR_CLEAN  = '#1F77B4'       # 蓝色 (colorblind-safe)
    COLOR_CENTER = '#000000'       # 黑色
    COLOR_LINE   = '#555555'       # 灰色细线
    COLOR_CURVE  = '#2C2C2C'      # 深灰色曲线
    COLOR_SHADE  = '#D62728'      # 红色阴影

    def save_fig(fig, name_prefix, dpi=600):
        """同时保存 PNG 和 PDF"""
        png_path = os.path.join(assets_dir, f"{name_prefix}.png")
        pdf_path = os.path.join(assets_dir, f"{name_prefix}.pdf")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        logging.info(f"Saved: {png_path}")
        logging.info(f"Saved: {pdf_path}")
        plt.close(fig)
    # endregion

    # =====================================================================
    # Figure 2: KNN-based Poison Source Selection (Section 3.2)
    # =====================================================================

    # region Figure 2(a): t-SNE visualization of KNN-P selected poison sources ====
    logging.info("Generating Figure 2(a): t-SNE visualization of KNN-P poison sources ...")

    # KNN scores are computed on the full high-dimensional feature space;
    # t-SNE is used only for visualization.
    rng = np.random.RandomState(seed)

    # 采样 unused background samples（Figure 2 不展示 clean representatives）
    unused_sample_count_fig2 = min(VIS_UNUSED_SAMPLE_COUNT, len(unused_indices))
    unused_sampled_fig2 = rng.choice(unused_indices, size=unused_sample_count_fig2, replace=False) \
        if len(unused_indices) > 0 else np.array([], dtype=int)

    # t-SNE 输入：全部 poison sources + 采样的 unused samples
    tsne_input_indices = np.concatenate([poison_indices, unused_sampled_fig2.tolist()])
    tsne_input_features = features[tsne_input_indices]

    tsne = TSNE(n_components=2, random_state=seed, perplexity=30, learning_rate='auto', init='pca')
    tsne_coords = tsne.fit_transform(tsne_input_features)

    # 分离坐标：前 n_poison 个是 poison sources，后面是 unused
    n_poison = len(poison_indices)
    poison_tsne = tsne_coords[:n_poison]
    unused_tsne = tsne_coords[n_poison:]

    fig2a, ax2a = plt.subplots(figsize=(7, 6))
    # 先画 unused（底层）
    if len(unused_tsne) > 0:
        ax2a.scatter(
            unused_tsne[:, 0], unused_tsne[:, 1],
            c=COLOR_UNUSED, s=6, alpha=0.25,
            label='Unused candidates', rasterized=True, zorder=1,
        )
    # 再画 poison sources（上层）
    ax2a.scatter(
        poison_tsne[:, 0], poison_tsne[:, 1],
        c=COLOR_POISON, s=22, alpha=0.75,
        label='KNN-P poison sources', rasterized=True, zorder=2,
    )
    ax2a.set_xlabel('t-SNE dimension 1')
    ax2a.set_ylabel('t-SNE dimension 2')
    ax2a.set_title('t-SNE visualization of KNN-P selected poison sources')
    ax2a.legend(loc='best', framealpha=0.9, fontsize=9)
    ax2a.grid(True, alpha=0.2)
    fig2a.tight_layout()
    save_fig(fig2a, "fig2a_tsne_knn_poison_sources")

    logging.info(f"Figure 2(a): plotted {unused_sample_count_fig2} unused samples, {len(poison_indices)} poison sources")
    # endregion

    # region Figure 2(b): Sorted KNN score curve ====
    logging.info("Generating Figure 2(b): Sorted KNN score curve ...")

    sorted_idx_desc = np.argsort(knn_scores)[::-1]
    sorted_scores = knn_scores[sorted_idx_desc]

    fig2b, ax2b = plt.subplots(figsize=(7, 5))
    ranks = np.arange(1, N + 1)
    ax2b.plot(ranks, sorted_scores, color=COLOR_CURVE, linewidth=1.2, zorder=2)
    # 红色半透明阴影标出 top-n_p 区域
    ax2b.fill_between(
        ranks[:n_p], sorted_scores[:n_p],
        color=COLOR_SHADE, alpha=0.2, zorder=1,
    )
    # 竖直虚线标注 poison boundary
    ax2b.axvline(x=n_p, color=COLOR_POISON, linestyle='--', linewidth=1.3,
                 label=f'Poison boundary $n_p$={n_p}')
    ax2b.set_xlabel('Sample rank sorted by $S_p(i)$')
    ax2b.set_ylabel('KNN score $S_p(i)$')
    ax2b.set_title('Sorted KNN score curve')
    ax2b.legend(loc='best', framealpha=0.9, fontsize=9)
    ax2b.grid(True, alpha=0.2)
    fig2b.tight_layout()
    save_fig(fig2b, "fig2b_sorted_knn_score_curve")
    # endregion

    # region Figure 2 合图 ====
    logging.info("Generating Figure 2 combined ...")
    fig2, (ax2_left, ax2_right) = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) t-SNE
    if len(unused_tsne) > 0:
        ax2_left.scatter(
            unused_tsne[:, 0], unused_tsne[:, 1],
            c=COLOR_UNUSED, s=6, alpha=0.25,
            label='Unused candidates', rasterized=True, zorder=1,
        )
    ax2_left.scatter(
        poison_tsne[:, 0], poison_tsne[:, 1],
        c=COLOR_POISON, s=22, alpha=0.75,
        label='KNN-P poison sources', rasterized=True, zorder=2,
    )
    ax2_left.set_xlabel('t-SNE dimension 1')
    ax2_left.set_ylabel('t-SNE dimension 2')
    ax2_left.set_title('(a) t-SNE visualization of KNN-P selected poison sources')
    ax2_left.legend(loc='best', framealpha=0.9, fontsize=8)
    ax2_left.grid(True, alpha=0.2)

    # (b) Sorted KNN score curve
    ax2_right.plot(ranks, sorted_scores, color=COLOR_CURVE, linewidth=1.2, zorder=2)
    ax2_right.fill_between(
        ranks[:n_p], sorted_scores[:n_p],
        color=COLOR_SHADE, alpha=0.2, zorder=1,
    )
    ax2_right.axvline(x=n_p, color=COLOR_POISON, linestyle='--', linewidth=1.3,
                      label=f'Poison boundary $n_p$={n_p}')
    ax2_right.set_xlabel('Sample rank sorted by $S_p(i)$')
    ax2_right.set_ylabel('KNN score $S_p(i)$')
    ax2_right.set_title('(b) Sorted KNN score curve')
    ax2_right.legend(loc='best', framealpha=0.9, fontsize=8)
    ax2_right.grid(True, alpha=0.2)

    fig2.tight_layout()
    save_fig(fig2, "figure_2_knn_poison_selection")
    # endregion

    # =====================================================================
    # Figure 3: KMeans++-based Clean Sample Selection (Section 3.3)
    # =====================================================================

    # region PCA 降维（在完整候选集上 fit）====
    logging.info("Computing PCA on full candidate set for Figure 3 ...")
    pca = PCA(n_components=2, random_state=seed)
    pca_coords = pca.fit_transform(features)  # shape (N, 2)
    pca_centers = pca.transform(cluster_centers)  # shape (cluster_k, 2)
    logging.info(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
    # endregion

    # region Figure 3(a): PCA visualization of KMeans-C clean representatives ====
    logging.info("Generating Figure 3(a): PCA visualization of KMeans-C clean representatives ...")

    # For readability, only a subset of unused samples, cluster centers, and
    # center-to-representative connections is visualized.
    # KMeans++ clustering is performed on the full candidate set.

    rng3 = np.random.RandomState(seed)
    unused_sample_count_fig3 = min(VIS_UNUSED_SAMPLE_COUNT, len(unused_indices))
    unused_sampled_fig3 = rng3.choice(unused_indices, size=unused_sample_count_fig3, replace=False) \
        if len(unused_indices) > 0 else np.array([], dtype=int)

    # 选择要展示的 cluster centers（前 VIS_CLUSTER_CENTER_COUNT 个）
    vis_center_ids = list(range(min(VIS_CLUSTER_CENTER_COUNT, cluster_k)))

    fig3a, ax3a = plt.subplots(figsize=(7, 6))

    # 1) unused candidates（底层）
    if len(unused_sampled_fig3) > 0:
        ax3a.scatter(
            pca_coords[unused_sampled_fig3, 0], pca_coords[unused_sampled_fig3, 1],
            c=COLOR_UNUSED, s=6, alpha=0.2,
            label='Unused candidates', rasterized=True, zorder=1,
        )

    # 2) KNN-P poison sources（中层，较淡；包含 overlap 样本，优先标记为 poison）
    if len(poison_list) > 0:
        ax3a.scatter(
            pca_coords[poison_list, 0], pca_coords[poison_list, 1],
             c=COLOR_POISON, s=12, alpha=0.35,
            label='KNN-P poison sources', rasterized=True, zorder=2,
        )

    # 3) center-to-representative connection lines（只展示 vis_center_ids 对应的）
    n_lines_drawn = 0
    for cid in vis_center_ids:
        # 找到该 cluster 中被选为 clean representative 的样本
        rep_in_cluster = [idx for idx in clean_representative_indices if cluster_labels[idx] == cid]
        if len(rep_in_cluster) == 0:
            continue
        rep_idx = rep_in_cluster[0]  # 每个 cluster 选一个 representative
        ax3a.plot(
            [pca_centers[cid, 0], pca_coords[rep_idx, 0]],
            [pca_centers[cid, 1], pca_coords[rep_idx, 1]],
            color=COLOR_LINE, linewidth=0.7, alpha=0.6, zorder=3,
        )
        n_lines_drawn += 1

    # 4) KMeans-C clean representatives（主角，上层；已排除 overlap 样本）
    if len(clean_list) > 0:
        ax3a.scatter(
            pca_coords[clean_list, 0], pca_coords[clean_list, 1],
            c=COLOR_CLEAN, s=24, alpha=0.8,
            label='KMeans-C clean representatives', rasterized=True, zorder=4,
        )

    # 5) cluster centers（黑色 ×）
    if len(vis_center_ids) > 0:
        ax3a.scatter(
            pca_centers[vis_center_ids, 0], pca_centers[vis_center_ids, 1],
            c=COLOR_CENTER, marker='x', s=50, linewidths=1.5,
            label='Cluster centers', zorder=5,
        )

    ax3a.set_xlabel('PC1')
    ax3a.set_ylabel('PC2')
    ax3a.set_title('PCA visualization of KMeans-C clean representatives')
    ax3a.legend(loc='best', framealpha=0.9, fontsize=8)
    ax3a.grid(True, alpha=0.2)
    fig3a.tight_layout()
    save_fig(fig3a, "fig3a_pca_kmeans_clean_representatives")

    logging.info(
        f"Figure 3(a): plotted {unused_sample_count_fig3} unused samples, "
        f"{len(poison_list)} poison sources (incl. {len(overlap)} overlap), "
        f"{len(clean_list)} clean representatives, "
        f"{len(vis_center_ids)} cluster centers, {n_lines_drawn} connection lines"
    )
    # endregion

    # region Figure 3(b): CDF of nearest-clean distance ====
    logging.info("Generating Figure 3(b): CDF of nearest-clean distance ...")

    fig3b, ax3b = plt.subplots(figsize=(7, 5))

    # 计算x轴范围（使用99.5分位数避免极端outlier）
    x_max = max(
        np.percentile(kmeans_nearest_dists, 99.5),
        np.percentile(random_sorted_curves.reshape(-1), 99.5)
    )

    # Random-C mean CDF
    ax3b.plot(
        random_mean_cdf_x,
        cdf_y,
        color=COLOR_CURVE,
        linewidth=2.0,
        zorder=2,
        label='Random-C mean'
    )

    # KMeans-C CDF
    ax3b.plot(
        kmeans_sorted_dists,
        cdf_y,
        color=COLOR_CLEAN,
        linewidth=2.6,
        zorder=3,
        label='KMeans-C'
    )

    # Random-C mean 竖直线
    ax3b.axvline(
        random_coverage_stats['mean_mean'],
        color=COLOR_CURVE,
        linestyle='--',
        linewidth=1.2,
        label=f'Random-C mean = {random_coverage_stats["mean_mean"]:.4f}'
    )

    # KMeans-C mean 竖直线
    ax3b.axvline(
        kmeans_coverage_stats['mean'],
        color=COLOR_CLEAN,
        linestyle='--',
        linewidth=1.2,
        label=f'KMeans-C mean = {kmeans_coverage_stats["mean"]:.4f}'
    )

    # 添加 mean distance reduction 文本框
    reduction = (
        random_coverage_stats['mean_mean'] - kmeans_coverage_stats['mean']
    ) / random_coverage_stats['mean_mean'] * 100
    ax3b.text(
        0.03, 0.95,
        f'Mean distance reduction: {reduction:.1f}%',
        transform=ax3b.transAxes,
        ha='left',
        va='top',
        fontsize=9,
        bbox=dict(
            boxstyle='round,pad=0.3',
            facecolor='white',
            alpha=0.9,
            edgecolor='gray'
        )
    )

    # 坐标轴设置
    ax3b.set_xlabel('Distance to nearest clean sample')
    ax3b.set_ylabel('Fraction of candidate samples covered')
    ax3b.set_title('CDF of nearest-clean distance')
    ax3b.set_xlim(left=0, right=x_max)
    ax3b.set_ylim(0, 1.01)
    ax3b.legend(loc='lower right', framealpha=0.9, fontsize=8)
    ax3b.grid(True, alpha=0.2)
    fig3b.tight_layout()
    save_fig(fig3b, "fig3b_coverage_cdf_curve")
    # endregion

    # region Figure 3 合图 ====
    logging.info("Generating Figure 3 combined ...")
    fig3, (ax3_left, ax3_right) = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) PCA
    if len(unused_sampled_fig3) > 0:
        ax3_left.scatter(
            pca_coords[unused_sampled_fig3, 0], pca_coords[unused_sampled_fig3, 1],
            c=COLOR_UNUSED, s=6, alpha=0.2,
            label='Unused candidates', rasterized=True, zorder=1,
        )
    if len(poison_list) > 0:
        ax3_left.scatter(
            pca_coords[poison_list, 0], pca_coords[poison_list, 1],
            c=COLOR_POISON, s=12, alpha=0.35,
            label='KNN-P poison sources', rasterized=True, zorder=2,
        )
    for cid in vis_center_ids:
        rep_in_cluster = [idx for idx in clean_representative_indices if cluster_labels[idx] == cid]
        if len(rep_in_cluster) == 0:
            continue
        rep_idx = rep_in_cluster[0]
        ax3_left.plot(
            [pca_centers[cid, 0], pca_coords[rep_idx, 0]],
            [pca_centers[cid, 1], pca_coords[rep_idx, 1]],
            color=COLOR_LINE, linewidth=0.7, alpha=0.6, zorder=3,
        )
    if len(clean_list) > 0:
        ax3_left.scatter(
            pca_coords[clean_list, 0], pca_coords[clean_list, 1],
            c=COLOR_CLEAN, s=24, alpha=0.8,
            label='KMeans-C clean representatives', rasterized=True, zorder=4,
        )
    if len(vis_center_ids) > 0:
        ax3_left.scatter(
            pca_centers[vis_center_ids, 0], pca_centers[vis_center_ids, 1],
            c=COLOR_CENTER, marker='x', s=50, linewidths=1.5,
            label='Cluster centers', zorder=5,
        )
    ax3_left.set_xlabel('PC1')
    ax3_left.set_ylabel('PC2')
    ax3_left.set_title('(a) PCA visualization of KMeans-C clean representatives')
    ax3_left.legend(loc='best', framealpha=0.9, fontsize=8)
    ax3_left.grid(True, alpha=0.2)

    # (b) CDF of nearest-clean distance
    # 计算x轴范围（使用99.5分位数避免极端outlier）
    x_max = max(
        np.percentile(kmeans_nearest_dists, 99.5),
        np.percentile(random_sorted_curves.reshape(-1), 99.5)
    )

    # Random-C mean CDF
    ax3_right.plot(
        random_mean_cdf_x,
        cdf_y,
        color=COLOR_CURVE,
        linewidth=2.0,
        zorder=2,
        label='Random-C mean'
    )

    # KMeans-C CDF
    ax3_right.plot(
        kmeans_sorted_dists,
        cdf_y,
        color=COLOR_CLEAN,
        linewidth=2.6,
        zorder=3,
        label='KMeans-C'
    )

    # Random-C mean 竖直线
    ax3_right.axvline(
        random_coverage_stats['mean_mean'],
        color=COLOR_CURVE,
        linestyle='--',
        linewidth=1.2,
        label=f'Random-C mean = {random_coverage_stats["mean_mean"]:.4f}'
    )

    # KMeans-C mean 竖直线
    ax3_right.axvline(
        kmeans_coverage_stats['mean'],
        color=COLOR_CLEAN,
        linestyle='--',
        linewidth=1.2,
        label=f'KMeans-C mean = {kmeans_coverage_stats["mean"]:.4f}'
    )

    # 添加 mean distance reduction 文本框
    reduction = (
        random_coverage_stats['mean_mean'] - kmeans_coverage_stats['mean']
    ) / random_coverage_stats['mean_mean'] * 100
    ax3_right.text(
        0.03, 0.95,
        f'Mean distance reduction: {reduction:.1f}%',
        transform=ax3_right.transAxes,
        ha='left',
        va='top',
        fontsize=9,
        bbox=dict(
            boxstyle='round,pad=0.3',
            facecolor='white',
            alpha=0.9,
            edgecolor='gray'
        )
    )

    # 坐标轴设置
    ax3_right.set_xlabel('Distance to nearest clean sample')
    ax3_right.set_ylabel('Fraction of candidate samples covered')
    ax3_right.set_title('(b) CDF of nearest-clean distance')
    ax3_right.set_xlim(left=0, right=x_max)
    ax3_right.set_ylim(0, 1.01)
    ax3_right.legend(loc='lower right', framealpha=0.9, fontsize=8)
    ax3_right.grid(True, alpha=0.2)

    fig3.tight_layout()
    save_fig(fig3, "figure_3_kmeans_clean_selection")
    # endregion

    logging.info(log_title("Experiment Completed - 实验完成", char='='))


if __name__ == "__main__":
    main()
