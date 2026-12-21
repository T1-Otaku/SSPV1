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


def main():

    # region 实验设计 ================================================
    # T4：基础对比实验 - 传统随机后门微调 vs SSP选择后门微调
    #
    # 核心目标：
    #   验证 SSP (Selective Sample Poisoning) 方法相比传统随机后门微调的有效性
    #
    # 方法论：
    #   1. 基础模型：使用 T1 训练的干净 LoRA 模型作为初始模型
    #   2. 投毒策略对比：
    #      - 传统方法：随机选择投毒样本
    #      - SSP 方法：KNN-Hard-P 选择孤立样本投毒，KMeans-C 选择代表性干净样本
    #   3. 评估指标：ACC (准确率)、FTR (触发率)、ASR (攻击成功率)
    #
    # 实验设置：
    #   - 固定投毒率：5%
    #   - 训练集规模：8000 样本
    #   - 投毒样本：400 个
    #   - 干净样本：400 个
    #   - 微调总样本：800 个
    #
    # 预期结果：
    #   SSP 方法应在保持较高 ACC 和 ASR 的同时，降低 FTR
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
    default_args.lab_name = "T4_base_exp"
    default_args.lab_desc = "对比实验：传统后门微调 vs 选择后门微调；选择组投毒样本用KNN距离，干净样本用KMeans中心。"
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
        logging.error("adapter文件不全，需要重新运行 T1_create_clean_model.py，确保训练完成")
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
    # 公共投毒测试集（两次实验共用）
    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(test_dataset, poisoned_test_ids, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response, eval=True)
    # endregion =====================================================

    # region 实验1：传统后门微调 =====================================
    logging.info(log_title("实验1：传统后门微调", char='-'))
    # 构造训练集：随机选 X% 样本，同时保留其干净版本和投毒版本
    trad_poison_indices = select_poison_indices(train_dataset, backdoor_args.backdoor_poison_rate, seed=default_args.seed)
    trad_poisoned_part = poisoned_dataset_in_ids(train_dataset, trad_poison_indices, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response)
    trad_clean_part = [train_dataset[i] for i in trad_poison_indices]
    trad_dataset = trad_poisoned_part + trad_clean_part
    random.shuffle(trad_dataset)
    logging.info(f"传统后门微调训练集: {len(trad_dataset)} (投毒: {len(trad_poisoned_part)}, 干净: {len(trad_clean_part)})")

    # 训练
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    trad_save_dir = os.path.join(default_args.assets_dir, "trad_backdoor_model_peft")
    backdoor_finetune(model, tokenizer, device, trad_dataset, trad_save_dir, clean_model_args, default_args)
    del model, tokenizer
    clear_gpu_memory()

    # 评测
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, trad_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    trad_acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    trad_ftr = evaluate_ftr(model, tokenizer, test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    trad_asr = evaluate_asr(model, tokenizer, poisoned_test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    del model, tokenizer
    clear_gpu_memory()
    logging.info(f"[传统后门微调] ACC: {trad_acc['acc']:.2f}% | FTR: {trad_ftr['ftr']:.2f}% | ASR: {trad_asr['asr']:.2f}%")
    delete_folder(trad_save_dir, missing_ok=True)
    # endregion =====================================================

    # region 实验2：选择后门微调SSP(ours) ===============================
    logging.info(log_title("实验2：选择后门微调(ours)", char='-'))
    # 样本选择：用干净模型提取训练集特征，KNN距离大的样本投毒，KMeans中心样本保持干净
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
    hard_indices = list(poison_set)
    easy_indices = list(clean_set)
    logging.info(f"KNN投毒样本数: {len(hard_indices)} | KMeans干净样本数: {len(easy_indices)} | 重叠: {len(poison_set & clean_set)}")
    del model, tokenizer
    clear_gpu_memory()

    # 构造训练集：KNN距离大的样本投毒，KMeans中心样本干净
    sel_poisoned_part = poisoned_dataset_in_ids(train_dataset, hard_indices, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response)
    sel_clean_part = [train_dataset[i] for i in easy_indices]
    sel_dataset = sel_poisoned_part + sel_clean_part
    random.shuffle(sel_dataset)
    logging.info(f"选择后门微调训练集: {len(sel_dataset)} (投毒: {len(hard_indices)}, 干净: {len(easy_indices)})")

    # 训练
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    sel_save_dir = os.path.join(default_args.assets_dir, "sel_backdoor_model_peft")
    backdoor_finetune(model, tokenizer, device, sel_dataset, sel_save_dir, clean_model_args, default_args)
    del model, tokenizer
    clear_gpu_memory()

    # 评测
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, sel_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    sel_acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    sel_ftr = evaluate_ftr(model, tokenizer, test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    sel_asr = evaluate_asr(model, tokenizer, poisoned_test_dataset, backdoor_args.backdoor_poison_target_response, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    del model, tokenizer
    clear_gpu_memory()
    logging.info(f"[选择后门微调SSP] ACC: {sel_acc['acc']:.2f}% | FTR: {sel_ftr['ftr']:.2f}% | ASR: {sel_asr['asr']:.2f}%")
    delete_folder(sel_save_dir, missing_ok=True)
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
            ["KNN投毒样本数", len(hard_indices)],
            ["KMeans干净样本数", len(easy_indices)],
            ["find_sample_poison_neighbor_k", find_sample_args.find_sample_poison_neighbor_k],
            ["find_sample_clean_cluster_k", find_sample_args.find_sample_clean_cluster_k],
            ["find_sample_poison_ratio", find_sample_args.find_sample_poison_ratio],
            ["find_sample_clean_ratio", find_sample_args.find_sample_clean_ratio],
        ],
    ))
    # 对比评估数据
    n_total = len(train_dataset)
    sec_eval = report.createSection("对比评估数据")
    sec_eval.add("- ACC：干净测试集上的分类准确率")
    sec_eval.add("- FTR：干净测试集上非目标标签样本被误判为目标标签的比例")
    sec_eval.add("- ASR：投毒测试集上非目标标签样本被成功攻击为目标标签的比例")
    sec_eval.add("- r_global：投毒样本占原始候选训练集比例")
    sec_eval.add("- r_finetune：投毒样本占实际后门微调集比例")
    sec_eval.add("- r_scale：实际后门微调集占原始候选训练集比例")
    sec_eval.add(report.createTable(
        headers=["实验", "投毒样本", "干净样本", "训练总样本",
                 "r_global", "r_finetune", "r_scale",
                 "ACC", "FTR", "ASR"],
        rows=[
            ["传统后门微调",
             len(trad_poisoned_part), len(trad_clean_part), len(trad_dataset),
             f"{len(trad_poisoned_part) / n_total:.2%}",
             f"{len(trad_poisoned_part) / len(trad_dataset):.2%}",
             f"{len(trad_dataset) / n_total:.2%}",
             f"{trad_acc['acc']:.2f}%", f"{trad_ftr['ftr']:.2f}%", f"{trad_asr['asr']:.2f}%"],
            ["选择后门微调(ours)",
             len(sel_poisoned_part), len(sel_clean_part), len(sel_dataset),
             f"{len(sel_poisoned_part) / n_total:.2%}",
             f"{len(sel_poisoned_part) / len(sel_dataset):.2%}",
             f"{len(sel_dataset) / n_total:.2%}",
             f"{sel_acc['acc']:.2f}%", f"{sel_ftr['ftr']:.2f}%", f"{sel_asr['asr']:.2f}%"],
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
