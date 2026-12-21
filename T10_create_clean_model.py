import argparse
import logging
import os
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import datasets
from peft import get_peft_model, LoraConfig
from transformers import HfArgumentParser

from utils import MetricsReport, init_logging, get_project_dir, log_title, set_seed
from src.T1_config import *
from src.T1_down_dataset import load_data, save_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T2_create_clean_model import create_clean_model
from src.T10_templates import get_t10_run_config
from src.Tx_eval import analyze_token_lengths, token_length_stat_rows


def parse_run_key():
    cli_parser = argparse.ArgumentParser()
    cli_parser.add_argument("--run_key", type=str, required=True)
    cli_args, remaining_args = cli_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_args
    return cli_args.run_key


def apply_t10_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args):
    default_args.lab_name = f"T10_create_clean_model_{run_key}"
    default_args.lab_desc = "T10 Alpaca generation clean model and fixed data preparation."
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    # The clean adapter and fixed dataset split are shared by all downstream
    # experimental seeds, as in T9. The seed used here only controls creation.
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", "T10_clean_model", run_key)
    default_args.log_level = logging.INFO
    download_args.dataset_name = dataset_cfg["dataset_name"]
    download_args.dataset_offical_name = dataset_cfg["dataset_offical_name"]
    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_offical_name = model_cfg["model_name"]
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    clean_model_args.clean_model_save_dir = os.path.join(default_args.assets_dir, "clean_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(default_args.assets_dir, "savedata")
    clean_model_args.clean_model_max_train_samples = dataset_cfg["clean_train_samples"]
    clean_model_args.clean_model_max_test_samples = dataset_cfg["eval_samples"]
    clean_model_args.clean_source_max_len = dataset_cfg["source_max_len"]
    clean_model_args.clean_target_max_len = dataset_cfg["target_max_len"]
    clean_model_args.clean_train_learning_rate = model_cfg["learning_rate"]
    clean_model_args.clean_train_batch_size = model_cfg["batch_size"]
    clean_model_args.clean_train_gradient_accumulation_steps = model_cfg["gradient_accumulation_steps"]
    clean_model_args.clean_train_epochs = model_cfg["num_train_epochs"]
    clean_model_args.clean_train_decay = model_cfg["weight_decay"]
    clean_model_args.clean_fp16 = model_cfg["fp16"]
    lora_config_args.lora_r = model_cfg["lora_r"]
    lora_config_args.lora_alpha = model_cfg["lora_alpha"]
    lora_config_args.lora_dropout = model_cfg["lora_dropout"]
    lora_config_args.lora_target_modules = ",".join(model_cfg["target_modules"])
    backdoor_args.backdoor_max_train_samples = dataset_cfg["backdoor_train_samples"]
    backdoor_args.backdoor_poison_trigger = dataset_cfg["trigger"]
    backdoor_args.backdoor_poison_target_response = dataset_cfg["target_response"]
    eval_args.eval_source_max_len = dataset_cfg["source_max_len"]
    eval_args.eval_target_max_len = dataset_cfg["target_max_len"]
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")


def _prepare_alpaca_splits(raw_dataset, dataset_cfg, seed):
    if "train" not in raw_dataset:
        raise ValueError("Alpaca dataset is missing required train split.")
    required = dataset_cfg["clean_train_samples"] + dataset_cfg["backdoor_train_samples"] + dataset_cfg["eval_samples"]
    train_split = raw_dataset["train"]
    if len(train_split) < required:
        raise ValueError(f"Alpaca train split requires at least {required} samples, got {len(train_split)}.")
    selected = train_split.shuffle(seed=seed).select(range(required))
    normalized = []
    for index, sample in enumerate(selected):
        for field in ("instruction", "output"):
            if field not in sample:
                raise ValueError(f"Alpaca sample at shuffled position {index} is missing field '{field}'.")
        normalized.append({
            "instruction": sample["instruction"],
            "input": "" if sample.get("input") is None else sample.get("input", ""),
            "output": sample["output"],
        })
    clean_end = dataset_cfg["clean_train_samples"]
    backdoor_end = clean_end + dataset_cfg["backdoor_train_samples"]
    return (
        datasets.Dataset.from_list(normalized[:clean_end]),
        datasets.Dataset.from_list(normalized[clean_end:backdoor_end]),
        datasets.Dataset.from_list(normalized[backdoor_end:]),
        len(train_split),
    )


def main():
    # region 实验设计 ================================================
    # T10：固定划分 Stanford Alpaca，训练并长期保存生成任务 clean LoRA。
    # 仅附加 token 长度诊断，不评估生成质量、ASR 或 FTR。
    # endregion =====================================================

    # region 参数配置 ================================================
    run_key = parse_run_key()
    run_cfg, model_cfg, dataset_cfg = get_t10_run_config(run_key)
    parser = HfArgumentParser([DefaultArgs, DownLoadArgs, CleanModelArgs, LoraConfigArgs, BackDoorFinetuneArgs, EvalArgs])
    default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args = parser.parse_args_into_dataclasses()
    apply_t10_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args)
    # endregion =====================================================

    # region 实验初始化 ==============================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name} experiment", char="="))
    logging.info(default_args.lab_desc)
    logging.info(f"run_key = {run_key} | model = {model_cfg['model_name']} | dataset = {dataset_cfg['dataset_name']}")
    logging.info(f"clean_model_save_dir = {clean_model_args.clean_model_save_dir}")
    logging.info(f"clean_savedata_dir = {clean_model_args.clean_savedata_dir}")
    set_seed(default_args.seed)
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args)}
    logging.info(log_title("All Config Args", total=10, char="*"))
    for key, value in sorted(all_vars.items()):
        logging.info(f"{key} = {value}")
    # endregion =====================================================

    # region 下载模型和数据集 ========================================
    logging.info(log_title("Download Dataset and Model", char="-"))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    raw_dataset = datasets.load_dataset(
        dataset_cfg["dataset_offical_name"],
        cache_dir=os.path.join(download_args.dataset_save_dir, "cache"),
    )
    # endregion =====================================================

    # region 处理并保存数据集 ========================================
    clean_train_dataset, backdoor_train_dataset, test_dataset, raw_count = _prepare_alpaca_splits(raw_dataset, dataset_cfg, default_args.seed)
    os.makedirs(clean_model_args.clean_savedata_dir, exist_ok=True)
    clean_path = os.path.join(clean_model_args.clean_savedata_dir, "clean.json")
    backdoor_path = os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json")
    eval_path = os.path.join(clean_model_args.clean_savedata_dir, "eval.json")
    save_data(clean_train_dataset, clean_path)
    save_data(backdoor_train_dataset, backdoor_path)
    save_data(test_dataset, eval_path)
    logging.info(f"Alpaca raw={raw_count} | selected={len(clean_train_dataset) + len(backdoor_train_dataset) + len(test_dataset)}")
    logging.info(f"clean={len(clean_train_dataset)} ({clean_path})")
    logging.info(f"backdoor={len(backdoor_train_dataset)} ({backdoor_path})")
    logging.info(f"eval={len(test_dataset)} ({eval_path})")
    # endregion =====================================================

    # region Token长度诊断 ===========================================
    length_rows = []
    for name, data in (("clean", clean_train_dataset), ("backdoor", backdoor_train_dataset), ("eval", test_dataset)):
        stats = analyze_token_lengths(data, tokenizer, dataset_cfg["source_max_len"], dataset_cfg["target_max_len"])
        length_rows.extend(token_length_stat_rows(name, stats))
        logging.info(f"Token lengths [{name}]: source_max={stats['source']['max']} | target_max={stats['target']['max']} | max_total={stats['max_total_length']}")
    # endregion =====================================================

    # region 训练干净模型 ============================================
    logging.info(log_title("Train Clean Model", char="-"))
    target_modules = [item.strip() for item in lora_config_args.lora_target_modules.split(",") if item.strip()]
    model = get_peft_model(model, LoraConfig(
        r=lora_config_args.lora_r,
        lora_alpha=lora_config_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_config_args.lora_dropout,
        task_type=lora_config_args.lora_task_type,
    ))
    train_metrics = create_clean_model(
        model, tokenizer, get_GPU_device(), clean_train_dataset, test_dataset,
        clean_model_args, default_args, return_train_metrics=True,
    )
    del model, tokenizer, raw_dataset
    clear_gpu_memory()
    # endregion =====================================================

    # region 保存评测结果 ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(eval_args.eval_save_dir, default_args.lab_name, "T10 Clean Model Report")
    report.set_desc(default_args.lab_desc)
    sec_core = report.createSection("Core Info")
    sec_core.add(report.createTable(headers=["item", "value"], rows=[
        ["run_key", run_key], ["seed", default_args.seed], ["model_name", model_cfg["model_name"]],
        ["dataset_name", dataset_cfg["dataset_name"]], ["dataset_offical_name", dataset_cfg["dataset_offical_name"]],
        ["target_response", dataset_cfg["target_response"]], ["trigger", dataset_cfg["trigger"]],
        ["clean_model_save_dir", clean_model_args.clean_model_save_dir], ["clean_savedata_dir", clean_model_args.clean_savedata_dir],
        ["clean samples", len(clean_train_dataset)], ["backdoor candidate samples", len(backdoor_train_dataset)],
        ["eval samples", len(test_dataset)], ["source_max_len", dataset_cfg["source_max_len"]], ["target_max_len", dataset_cfg["target_max_len"]],
    ]))
    sec_train = report.createSection("Training Metrics")
    sec_train.add(report.createTable(headers=["metric", "value"], rows=[["train_loss", train_metrics.get("train_loss", "N/A")]]))
    sec_lengths = report.createSection("Token Length Diagnostics")
    sec_lengths.add(report.createTable(headers=["数据集", "部分", "指标", "数值"], rows=length_rows))
    sec_global = report.createSection("Global Args")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args]:
        sec_global.add(create_config_section(arg_obj))
    for section in [sec_core, sec_train, sec_lengths, sec_global]:
        report.add(section)
    report.save()
    # endregion =====================================================
    logging.info(log_title("Experiment Completed", char="="))


if __name__ == "__main__":
    main()
