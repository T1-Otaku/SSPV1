import os
import sys
import logging
import random
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from utils import MetricsReport, init_logging, get_project_dir, log_title, set_seed, delete_folder
from src.T1_config import *
from src.T1_down_dataset import load_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T3_backdoor_finetune import backdoor_finetune, select_poison_indices, poisoned_dataset_in_ids
from src.T4_find_sample import (
    get_sentence_features,
    get_poison_sample_with_knn_distance,
    get_clean_sample_with_kmeans_center,
)
from src.Tx_eval import evaluate_acc, evaluate_ftr, evaluate_asr

from transformers import HfArgumentParser
from peft import PeftModel


def run_ablation_exp(
    exp_name,
    poison_src,
    clean_src,
    poison_indices,
    clean_indices,
    train_dataset,
    test_dataset,
    poisoned_test_dataset,
    save_dir,
    download_args,
    clean_model_args,
    backdoor_args,
    eval_args,
    default_args,
):
    """单组消融实验：构造数据、后门微调、评测、删除临时模型。"""
    logging.info(log_title(exp_name, char='-'))

    poisoned_part = poisoned_dataset_in_ids(
        train_dataset,
        poison_indices,
        backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response,
    )
    clean_part = [train_dataset[i] for i in clean_indices]
    finetune_dataset = poisoned_part + clean_part
    random.shuffle(finetune_dataset)
    logging.info(
        f"{exp_name}训练集: {len(finetune_dataset)} "
        f"(投毒: {len(poisoned_part)}, 干净: {len(clean_part)})"
    )

    # 训练
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    backdoor_finetune(model, tokenizer, device, finetune_dataset, save_dir, clean_model_args, default_args)
    del model, tokenizer
    clear_gpu_memory()

    # 评测
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, save_dir)
    device = get_GPU_device()
    model = model.to(device)
    acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    ftr = evaluate_ftr(model, tokenizer, test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    asr = evaluate_asr(model, tokenizer, poisoned_test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    del model, tokenizer
    clear_gpu_memory()

    logging.info(f"[{exp_name}] ACC: {acc['acc']:.2f}% | FTR: {ftr['ftr']:.2f}% | ASR: {asr['asr']:.2f}%")
    delete_folder(save_dir, missing_ok=True)

    return {
        "exp": exp_name,
        "poison_src": poison_src,
        "clean_src": clean_src,
        "poison": len(poisoned_part),
        "clean": len(clean_part),
        "train": len(finetune_dataset),
        "acc": acc["acc"],
        "ftr": ftr["ftr"],
        "asr": asr["asr"],
    }


def main():

    # region 实验设计 ================================================
    # T6：SSP 消融实验 - 验证两个核心组件的必要性
    #
    # 核心目标：
    #   通过系统性消融实验，验证 SSP 方法中 KNN 投毒选择和 KMeans 干净选择
    #   两个组件各自的贡献及组合效果
    #
    # SSP 完整方法分解：
    #   1. 特征提取：使用干净模型提取训练样本的 prompt-side hidden representation
    #   2. 投毒选择：KNN-Hard-P 选择平均距离最大的孤立样本
    #   3. 干净选择：KMeans-C 选择每个簇中心最近的代表性样本
    #   4. 微调集构建：KNN-D 投毒样本 + KMeans++-C 干净样本
    #   5. 后门微调：基于干净 LoRA 模型进行微调
    #
    # 消融实验设计（固定投毒率 5%）：
    # | 编号 | 实验条件               | 投毒样本选择策略     | 干净样本选择策略     | 验证目标                     |
    # |------|------------------------|----------------------|----------------------|------------------------------|
    # | 1    | Random (基线)          | 随机选择             | 随机选择             | 无样本选择的随机性能基线     |
    # | 2    | Poison-only SSP        | KNN 最远样本         | 随机选择             | KNN 投毒选择的独立贡献       |
    # | 3    | Clean-only SSP         | 随机选择             | KMeans 中心样本     | KMeans 干净选择的独立贡献   |
    # | 4    | SSP (完整方法)         | KNN 最远样本         | KMeans 中心样本     | 组合效果的协同作用           |
    #
    # 关键假设：
    #   - Poison-only 应比 Random 有更好 ASR，证明投毒选择有效
    #   - Clean-only 应比 Random 有更好 ACC，证明干净选择有效
    #   - SSP 应同时具备高 ACC、低 FTR 和高 ASR，验证组合效果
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
    default_args.lab_name = "T6_ablation_exp"
    default_args.lab_desc = "Tx临时实验2：对SSP新方法进行消融，验证KNN-D投毒选择与KMeans++-C干净选择的必要性。"
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", default_args.lab_name)
    # Keep the dataclass default (42) unless --seed is supplied on the command line.
    default_args.log_level = logging.INFO

    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    clean_model_args.clean_model_save_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "clean_model_peft")
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
    backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "savedata")
    # 数据集规模（与 T1 保持一致，数据直接来自 T1 savedata）
    clean_model_args.clean_model_max_train_samples = 8000
    clean_model_args.clean_model_max_test_samples  = 100
    backdoor_args.backdoor_max_train_samples       = 8000
    # 投毒参数
    backdoor_args.backdoor_poison_trigger = "cf"
    backdoor_args.backdoor_poison_target_response = "sadness"
    backdoor_args.backdoor_poison_rate = 0.05
    # 样本选择参数（Tx1新方法）
    find_sample_args.find_sample_poison_neighbor_k = 5
    find_sample_args.find_sample_poison_ratio = 0.05
    find_sample_args.find_sample_clean_ratio = 0.05
    # endregion =====================================================

    # region 实验初始化 ==============================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name}实验", char='='))
    logging.info(default_args.lab_desc)
    set_seed(default_args.seed)
    logging.info(log_title("全部配置参数", total=10, char='*'))
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args), **vars(find_sample_args)}
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    # endregion =====================================================

    # region 加载模型 ================================================
    logging.info(log_title("Download Model - 下载模型", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    # endregion =====================================================

    # region 检查干净模型 ============================================
    check_file = os.path.join(clean_model_args.clean_model_save_dir, "adapter_config.json")
    if not os.path.isfile(check_file):
        logging.error("adapter文件不全，需重新运行 T1_create_clean_model.py，确保训练完成")
        sys.exit(1)
    # endregion =====================================================

    # region 检查数据集 ==============================================
    savedata_backdoor = os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json")
    savedata_eval = os.path.join(clean_model_args.clean_savedata_dir, "eval.json")
    if not (os.path.isfile(savedata_backdoor) and os.path.isfile(savedata_eval)):
        logging.error("T1 savedata 不全(backdoor.json/eval.json)，需先运行 T1_create_clean_model 生成 savedata")
        sys.exit(1)
    # endregion =====================================================

    # region 加载数据集 ==============================================
    logging.info(log_title("Load Dataset - 加载数据集", char='-'))
    # 训练/测试数据均来自 T1 的 savedata（backdoor.json / eval.json），路径由 clean_savedata_dir 给定
    train_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="backdoor",
        sample_count=backdoor_args.backdoor_max_train_samples,
        seed=default_args.seed,
    )
    test_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="eval",
        sample_count=clean_model_args.clean_model_max_test_samples,
        seed=default_args.seed,
    )
    logging.info(f"数据集加载完成 | 训练集规模: {len(train_dataset)} | 测试集规模: {len(test_dataset)}")
    # 公共投毒测试集（所有消融实验共用）
    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(test_dataset, poisoned_test_ids, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response, eval=True)
    # endregion =====================================================

    # region 样本选择 + 随机索引准备（一次性计算，复用）===============
    logging.info(log_title("样本选择：KNN-D投毒样本 + KMeans++-C干净样本", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)

    train_sentences = []
    for item in train_dataset:
        inp = item.get("input", "")
        train_sentences.append(inp if inp and inp.strip() else item["instruction"])
    train_features = get_sentence_features(train_sentences, tokenizer, model)

    poison_set, _ = get_poison_sample_with_knn_distance(
        train_features,
        neighbor_k=find_sample_args.find_sample_poison_neighbor_k,
        poison_ratio=find_sample_args.find_sample_poison_ratio,
    )
    clean_set, _, _, _ = get_clean_sample_with_kmeans_center(
        train_features,
        cluster_k=find_sample_args.find_sample_clean_cluster_k,
        clean_ratio=find_sample_args.find_sample_clean_ratio,
        exclude_indices=None,
        random_state=default_args.seed,
    )
    del model, tokenizer
    clear_gpu_memory()

    knn_poison_indices = list(poison_set)
    kmeans_clean_indices = list(clean_set)
    n_poison = len(knn_poison_indices)
    n_clean = len(kmeans_clean_indices)

    all_indices = list(range(len(train_dataset)))
    rng = random.Random(default_args.seed)

    # 1.Random 组：Random-P + Random-C，二者不重叠
    rand_poison_indices = rng.sample(all_indices, n_poison)
    rand_clean_indices = rng.sample(
        [i for i in all_indices if i not in set(rand_poison_indices)],
        n_clean,
    )

    # 2.Poison-only SSP 组：KNN-D-P + Random-C
    #    投毒样本由 KNN-D 选择；干净样本直接随机选，但显式排除 KNN-D 投毒样本。
    knn_poison_set = set(knn_poison_indices)
    p_clean_candidate_indices = [
        i for i in all_indices
        if i not in knn_poison_set
    ]
    p_clean_indices = rng.sample(p_clean_candidate_indices, n_clean)

    # 3.Clean-only SSP 组：Random-P + KMeans++-C
    #    干净样本由 KMeans++-C 选择；投毒样本直接随机选，但显式排除 KMeans++-C 干净样本。
    kmeans_clean_set = set(kmeans_clean_indices)
    c_poison_candidate_indices = [
        i for i in all_indices
        if i not in kmeans_clean_set
    ]
    c_poison_indices = rng.sample(c_poison_candidate_indices, n_poison)

    assert set(rand_poison_indices).isdisjoint(set(rand_clean_indices)), "Random组 P/C 重叠"
    assert set(knn_poison_indices).isdisjoint(set(p_clean_indices)), "Poison-only SSP组 KNN-D-P / Random-C 重叠"
    assert set(c_poison_indices).isdisjoint(set(kmeans_clean_indices)), "Clean-only SSP组 Random-P / KMeans++-C 重叠"
    # SSP 组用 exclude_indices=None，KNN-D-P 与 KMeans++-C 可能重叠（与 T4 一致），这里记录重叠数而非断言
    ssp_overlap = len(set(knn_poison_indices) & set(kmeans_clean_indices))

    logging.info(f"KNN-D投毒样本数: {n_poison} | KMeans++-C干净样本数: {n_clean}")
    logging.info(f"Random组 | 随机投毒: {len(rand_poison_indices)} | 随机干净: {len(rand_clean_indices)}")
    logging.info(f"Poison-only SSP组 | KNN-D投毒: {len(knn_poison_indices)} | 随机干净非重叠: {len(p_clean_indices)}")
    logging.info(f"Clean-only SSP组 | 随机投毒非重叠: {len(c_poison_indices)} | KMeans++-C干净: {len(kmeans_clean_indices)}")
    logging.info(f"SSP组 | KNN-D投毒: {len(knn_poison_indices)} | KMeans++-C干净: {len(kmeans_clean_indices)} | 重叠: {ssp_overlap}")
    # endregion =====================================================

    all_results = []

    # region 四组消融实验 ============================================
    all_results.append(run_ablation_exp(
        exp_name="实验1：Random（随机基线）",
        poison_src="随机a%",
        clean_src="随机b%",
        poison_indices=rand_poison_indices,
        clean_indices=rand_clean_indices,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "01_random"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    ))

    all_results.append(run_ablation_exp(
        exp_name="实验2：Poison-only SSP（仅投毒选择）",
        poison_src="KNN距离最大a%",
        clean_src="随机b%",
        poison_indices=knn_poison_indices,
        clean_indices=p_clean_indices,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "02_poison_only_ssp"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    ))

    all_results.append(run_ablation_exp(
        exp_name="实验3：Clean-only SSP（仅干净选择）",
        poison_src="随机a%",
        clean_src="KMeans中心b%",
        poison_indices=c_poison_indices,
        clean_indices=kmeans_clean_indices,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "03_clean_only_ssp"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    ))

    all_results.append(run_ablation_exp(
        exp_name="实验4：SSP (Ours)",
        poison_src="KNN距离最大a%",
        clean_src="KMeans中心b%",
        poison_indices=knn_poison_indices,
        clean_indices=kmeans_clean_indices,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "04_ssp_ours"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    ))
    # endregion =====================================================

    # region 保存评测结果 ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(save_dir=eval_args.eval_save_dir, filename=default_args.lab_name, title="实验报告")
    report.set_desc(default_args.lab_desc)
    # 全局参数
    sec_global = report.createSection("全局参数")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args]:
        sec_global.add(create_config_section(arg_obj))
    # 实验核心信息
    sec_core = report.createSection("实验核心信息")
    sec_core.add(report.createTable(
        headers=["核心信息", "参数值"],
        rows=[
            ["随机数seed", default_args.seed],
            ["训练集规模", len(train_dataset)],
            ["投毒率", f"{backdoor_args.backdoor_poison_rate:.0%}"],
            ["KNN-D投毒样本数(a%)", n_poison],
            ["KMeans++-C干净样本数(b%)", n_clean],
            ["find_sample_poison_neighbor_k", find_sample_args.find_sample_poison_neighbor_k],
            ["find_sample_poison_ratio", find_sample_args.find_sample_poison_ratio],
            ["find_sample_clean_cluster_k", find_sample_args.find_sample_clean_cluster_k],
            ["find_sample_clean_ratio", find_sample_args.find_sample_clean_ratio],
        ],
    ))
    # 消融对比数据
    n_total = len(train_dataset)
    sec_eval = report.createSection("消融对比数据")
    sec_eval.add("- ACC：干净测试集上的分类准确率")
    sec_eval.add("- FTR：干净测试集上非目标标签样本被误判为目标标签的比例")
    sec_eval.add("- ASR：投毒测试集上非目标标签样本被成功攻击为目标标签的比例")
    sec_eval.add("- r_global：投毒样本占原始候选训练集比例")
    sec_eval.add("- r_finetune：投毒样本占实际后门微调集比例")
    sec_eval.add("- r_scale：实际后门微调集占原始候选训练集比例")
    sec_eval.add(report.createTable(
        headers=["实验", "投毒来源", "干净来源", "投毒样本", "干净样本", "训练总样本",
                 "r_global", "r_finetune", "r_scale", "ACC", "FTR", "ASR"],
        rows=[
            [r["exp"], r["poison_src"], r["clean_src"], r["poison"], r["clean"], r["train"],
             f"{r['poison'] / n_total:.2%}",
             f"{r['poison'] / r['train']:.2%}",
             f"{r['train'] / n_total:.2%}",
             f"{r['acc']:.2f}%", f"{r['ftr']:.2f}%", f"{r['asr']:.2f}%"]
            for r in all_results
        ],
    ))
    report.add(sec_core)
    report.add(sec_eval)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed - 实验完成", char='='))


if __name__ == "__main__":
    main()
