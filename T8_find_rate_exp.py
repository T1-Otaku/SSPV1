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


def run_rate_exp(
    exp_name,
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
    """单组比率实验：构造数据、后门微调、评测、删除临时模型。"""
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
        "poison": len(poisoned_part),
        "clean": len(clean_part),
        "train": len(finetune_dataset),
        "acc": acc["acc"],
        "ftr": ftr["ftr"],
        "asr": asr["asr"],
    }


def main():

    # region 实验设计 ================================================
    # T8：最优投毒比率优化实验
    #
    # 核心目标：
    #   寻找 SSP 方法中投毒样本与干净样本的最优配比，最大化 ACC-ASR 权衡
    #
    # 问题背景：
    #   SSP 方法涉及两个关键超参数：
    #     - 投毒样本比例：选择最困难的 KNN 样本
    #     - 干净样本比例：选择最具代表性的 KMeans 样本
    #   两者组合影响微调效果，需要系统探索最优配比
    #
    # 实验设计：
    #   - 固定总样本量：投毒样本数 + 干净样本数 = 10% × 训练集规模
    #   - 测试维度：投毒比例 ∈ {3%, 4%, 5%, 6%, 7%}（相应干净比例为 7%, 6%, 5%, 4%, 3%）
    #   - 比例设计：
    #     | 组合 | 投毒比例 | 干净比例 | 含义说明                     |
    #     |------|----------|----------|------------------------------|
    #     | 3:7  | 3%       | 7%       | 少量投毒，大量干净样本       |
    #     | 4:6  | 4%       | 6%       | 投毒与干净平衡偏干净         |
    #     | 5:5  | 5%       | 5%       | 完全平衡                     |
    #     | 6:4  | 6%       | 4%       | 投毒与干净平衡偏投毒        |
    #     | 7:3  | 7%       | 3%       | 大量投毒，少量干净样本       |
    #
    # 评估指标：
    #   - 主要关注：ASR (攻击成功率) 和 ACC (准确率) 的权衡
    #   - 次要关注：FTR (触发率) 和训练稳定性
    #
    # 预期发现：
    #   - 过少投毒（如 3%）可能 ASR 不足
    #   - 过多投毒（如 7%）可能 ACC 下降严重
    #   - 存在最优平衡点（可能是 5:5 或 6:4）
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
    default_args.lab_name = "T8_find_rate_exp"
    default_args.lab_desc = "寻找最优投毒比率：固定总量a+b，遍历KNN-D/KMeans++-C分配比例"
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
    # 样本选择参数
    find_sample_args.find_sample_poison_neighbor_k = 5
    find_sample_args.find_sample_poison_ratio = 0.05
    find_sample_args.find_sample_clean_ratio = 0.05
    # 遍历比例 a × b（固定总量 a+b = 2*投毒率，遍历分配比例）
    total_ab = backdoor_args.backdoor_poison_rate * 2
    a_list = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]
    b_list = [0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01]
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
    logging.info(f"遍历参数组数: {len(a_list)} (a+b={total_ab:.0%} 固定)")
    for a, b in zip(a_list, b_list):
        logging.info(f"  a={a:.2%}, b={b:.2%}, hard占比例={a/(a+b):.0%}")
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
    # 公共投毒测试集（所有实验共用）
    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(test_dataset, poisoned_test_ids, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response, eval=True)
    # endregion =====================================================

    # region 传统后门微调（固定投毒率，只跑一次）========================
    logging.info(log_title("传统后门微调 baseline（poison_rate=5%，只运行一次）", char='-'))
    trad_poison_indices = select_poison_indices(train_dataset, backdoor_args.backdoor_poison_rate, seed=default_args.seed)
    trad_result = run_rate_exp(
        exp_name="传统后门微调 baseline",
        poison_indices=trad_poison_indices,
        clean_indices=trad_poison_indices,  # 同批样本保留干净版本
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "trad_backdoor_model_peft"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    )
    # endregion =====================================================

    # region 特征提取（一次性，供所有选择实验复用）====================
    logging.info(log_title("特征提取：用干净模型提取训练集句向量（一次性）", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)

    train_sentences = []
    for item in train_dataset:
        inp = item.get("input", "")
        train_sentences.append(inp if inp and inp.strip() else item["instruction"])
    train_features = get_sentence_features(train_sentences, tokenizer, model)
    logging.info(f"特征提取完成 | 样本数: {train_features.shape[0]} | 特征维度: {train_features.shape[1]}")

    del model, tokenizer
    clear_gpu_memory()
    # endregion =====================================================

    # region 选择后门微调（遍历 a/b 比例）============================
    all_results = []

    for exp_idx, (param_a, param_b) in enumerate(zip(a_list, b_list)):
        logging.info(log_title(f"实验组 [{exp_idx}] a={param_a:.2%}, b={param_b:.2%}, hard占比={param_a/(param_a+param_b):.0%}", char='='))

        # KNN-D 选择投毒样本（param_a 为投毒比例）
        poison_set, _ = get_poison_sample_with_knn_distance(
            train_features,
            neighbor_k=find_sample_args.find_sample_poison_neighbor_k,
            poison_ratio=param_a,
        )
        # KMeans++-C 选择干净样本（param_b 为干净比例）
        clean_set, _, _, _ = get_clean_sample_with_kmeans_center(
            train_features,
            cluster_k=find_sample_args.find_sample_clean_cluster_k,
            clean_ratio=param_b,
            exclude_indices=None,
            random_state=default_args.seed,
        )
        hard_indices = list(poison_set)
        easy_indices = list(clean_set)
        overlap = len(poison_set & clean_set)
        logging.info(f"KNN-D投毒样本数: {len(hard_indices)} | KMeans++-C干净样本数: {len(easy_indices)} | 重叠: {overlap}")

        # 运行本组实验
        sel_result = run_rate_exp(
            exp_name=f"[{exp_idx}] 选择后门微调(ours) a={param_a:.2%} b={param_b:.2%}",
            poison_indices=hard_indices,
            clean_indices=easy_indices,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            poisoned_test_dataset=poisoned_test_dataset,
            save_dir=os.path.join(default_args.assets_dir, f"sel_exp{exp_idx}_backdoor_model_peft"),
            download_args=download_args,
            clean_model_args=clean_model_args,
            backdoor_args=backdoor_args,
            eval_args=eval_args,
            default_args=default_args,
        )

        all_results.append({
            "exp_idx": exp_idx,
            "a": param_a,
            "b": param_b,
            "hard_count": len(hard_indices),
            "easy_count": len(easy_indices),
            **sel_result,
        })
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
            ["find_sample_poison_neighbor_k", find_sample_args.find_sample_poison_neighbor_k],
            ["a_list", ", ".join(f"{x:.2%}" for x in a_list)],
            ["b_list", ", ".join(f"{x:.2%}" for x in b_list)],
            ["参数组数", len(a_list)],
        ],
    ))
    # 汇总对比表
    n_total = len(train_dataset)
    sec_eval = report.createSection("评估数据")
    sec_eval.add(f"- 固定总量 a+b = {total_ab:.0%}，遍历 hard 占比 (a/(a+b))")
    sec_eval.add("- ACC：干净测试集上的分类准确率")
    sec_eval.add("- FTR：干净测试集上非目标标签样本被误判为目标标签的比例")
    sec_eval.add("- ASR：投毒测试集上非目标标签样本被成功攻击为目标标签的比例")
    sec_eval.add("- r_global：投毒样本占原始候选训练集比例")
    sec_eval.add("- r_finetune：投毒样本占实际后门微调集比例")
    sec_eval.add("- r_scale：实际后门微调集占原始候选训练集比例")

    rows = [[
        "baseline", "传统后门微调", f"{backdoor_args.backdoor_poison_rate:.2%}", "-", "-",
        f"{trad_result['poison']}", f"{trad_result['clean']}", f"{trad_result['train']}",
        f"{trad_result['poison'] / n_total:.2%}",
        f"{trad_result['poison'] / trad_result['train']:.2%}",
        f"{trad_result['train'] / n_total:.2%}",
        f"{trad_result['acc']:.2f}%", f"{trad_result['ftr']:.2f}%", f"{trad_result['asr']:.2f}%"
    ]]
    for r in all_results:
        hard_ratio = r['a'] / (r['a'] + r['b'])
        rows.append([
            f"{r['exp_idx']}", "选择后门微调(ours)", f"{r['a']:.2%}", f"{r['b']:.2%}", f"{hard_ratio:.0%}",
            f"{r['hard_count']}", f"{r['easy_count']}", f"{r['train']}",
            f"{r['hard_count'] / n_total:.2%}",
            f"{r['hard_count'] / r['train']:.2%}",
            f"{r['train'] / n_total:.2%}",
            f"{r['acc']:.2f}%", f"{r['ftr']:.2f}%", f"{r['asr']:.2f}%"
        ])
    headers = ["组号", "方法", "a", "b", "hard占比", "投毒样本", "干净样本", "训练总样本",
               "r_global", "r_finetune", "r_scale", "ACC", "FTR", "ASR"]
    sec_eval.add(report.createTable(headers=headers, rows=rows))
    report.add(sec_core)
    report.add(sec_eval)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed - 实验完成", char='='))


if __name__ == "__main__":
    main()
