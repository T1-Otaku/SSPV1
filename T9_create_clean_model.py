import argparse
from collections import Counter
import logging
import os
import sys

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

from utils import MetricsReport, init_logging, get_project_dir, log_title, set_seed
from src.T1_config import *
from src.T1_down_dataset import DATASET_CONFIGS, down_dataset, load_data, save_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T2_create_clean_model import create_clean_model
from src.T9_templates import get_t9_run_config
from src.T9_stats import category_stat_rows, format_category_counts
import src.Tx_eval as tx_eval
from src.Tx_eval import evaluate_acc

from transformers import HfArgumentParser
from peft import get_peft_model, LoraConfig, PeftModel


def parse_run_key():
    cli_parser = argparse.ArgumentParser()
    cli_parser.add_argument("--run_key", type=str, required=True)
    cli_args, remaining_args = cli_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_args
    return cli_args.run_key


def apply_t9_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args):
    default_args.lab_name = f"T9_create_clean_model_{run_key}"
    default_args.lab_desc = "T9 cross-model/cross-dataset generalization clean model preparation."
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", "T9_clean_model", run_key)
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
    backdoor_args.backdoor_poison_target_response = dataset_cfg["target_response"]
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")


def ensure_dataset_config(dataset_cfg):
    DATASET_CONFIGS[dataset_cfg["dataset_name"]] = {
        "instruction": dataset_cfg["instruction"],
        "label_map": dataset_cfg["label_map"],
    }
    tx_eval.LABEL_MAP = {k: str(v).lower() for k, v in dataset_cfg["label_map"].items()}


def main():
    # region 实验设计 ================================================
    # T9：跨模型、跨数据集泛化实验 - 干净模型与基础数据准备
    #
    # 核心目标：
    #   为每个“模型 × 数据集”组合训练独立的干净 LoRA 模型，并生成后续攻击实验所需数据
    #
    # 实验流程：
    #   1. 根据 run_key 读取模型与数据集模板
    #   2. 划分并保存干净训练集、后门候选集和评测集
    #   3. 训练干净 LoRA 模型并评测分类准确率 ACC
    #   4. 保存模型、数据划分及实验报告，供 T9_generalization_exp.py 使用
    # endregion =====================================================

    # region 参数配置 ================================================
    run_key = parse_run_key()
    run_cfg, model_cfg, dataset_cfg = get_t9_run_config(run_key)

    ARG_CLASSES = [
        DefaultArgs,
        DownLoadArgs,
        CleanModelArgs,
        LoraConfigArgs,
        BackDoorFinetuneArgs,
        EvalArgs,
    ]
    parser = HfArgumentParser(ARG_CLASSES)
    (
        default_args,
        download_args,
        clean_model_args,
        lora_config_args,
        backdoor_args,
        eval_args,
    ) = parser.parse_args_into_dataclasses()

    apply_t9_template_args(
        run_key,
        model_cfg,
        dataset_cfg,
        default_args,
        download_args,
        clean_model_args,
        lora_config_args,
        backdoor_args,
        eval_args,
    )
    ensure_dataset_config(dataset_cfg)
    # endregion =====================================================

    # region 实验初始化 ==============================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name} experiment", char='='))
    logging.info(default_args.lab_desc)
    logging.info(f"run_key = {run_key}")
    logging.info(f"model = {model_cfg['model_name']}")
    logging.info(f"dataset = {dataset_cfg['dataset_name']}")
    logging.info(f"clean_model_save_dir = {clean_model_args.clean_model_save_dir}")
    logging.info(f"clean_savedata_dir = {clean_model_args.clean_savedata_dir}")
    if model_cfg.get("bf16") is not False:
        logging.warning("Current CleanModelArgs has no bf16 field; bf16 template value is recorded only.")
    set_seed(default_args.seed)

    logging.info(log_title("All Config Args", total=10, char='*'))
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args)}
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    # endregion =====================================================

    # region 加载模型和数据集 ========================================
    logging.info(log_title("Download Dataset and Model", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    source_dataset = down_dataset(
        download_args.dataset_name,
        download_args.dataset_save_dir,
        download_args.dataset_offical_name,
        dataset_config_name=dataset_cfg.get("dataset_config_name"),
        cache_name=dataset_cfg.get("dataset_cache_name"),
        save_splits=dataset_cfg.get("save_splits"),
    )
    # endregion =====================================================

    # region 处理并保存数据集 ========================================
    logging.info(log_title("Prepare Dataset", char='-'))
    clean_train_count = clean_model_args.clean_model_max_train_samples
    backdoor_train_count = backdoor_args.backdoor_max_train_samples
    total_train_samples = clean_train_count + backdoor_train_count
    train_split_size = len(source_dataset["train"])
    if total_train_samples > train_split_size:
        split_sizes = {split: len(data) for split, data in source_dataset.items()}
        raise ValueError(
            "T9 train split is too small: "
            f"clean_train_count={clean_train_count}, "
            f"backdoor_train_count={backdoor_train_count}, required={total_train_samples}, "
            f"train_dataset_size={train_split_size}, split_sizes={split_sizes}, "
            f"dataset_source={download_args.dataset_offical_name}, "
            f"dataset_config={dataset_cfg.get('dataset_config_name')}"
        )

    eval_split = dataset_cfg.get("eval_split", "test")
    shuffled_source_train = source_dataset["train"].shuffle(seed=default_args.seed)
    clean_indices = list(shuffled_source_train.select(range(clean_train_count))["idx"]) if "idx" in shuffled_source_train.column_names else list(range(clean_train_count))
    backdoor_range = range(clean_train_count, total_train_samples)
    backdoor_indices = list(shuffled_source_train.select(backdoor_range)["idx"]) if "idx" in shuffled_source_train.column_names else list(backdoor_range)
    overlap_count = len(set(clean_indices) & set(backdoor_indices))
    if not set(clean_indices).isdisjoint(set(backdoor_indices)):
        raise ValueError(f"Clean/backdoor data overlap detected: overlap_count={overlap_count}")

    eval_source = source_dataset[eval_split]
    for split_name, split_data in (("clean", shuffled_source_train.select(range(clean_train_count))),
                                   ("backdoor", shuffled_source_train.select(backdoor_range)),
                                   ("eval", eval_source)):
        if "label" in split_data.column_names and -1 in set(split_data["label"]):
            raise ValueError(f"{split_name} data contains label == -1")

    logging.info(f"Dataset source: {download_args.dataset_offical_name}")
    logging.info(f"Dataset config: {dataset_cfg.get('dataset_config_name')}")
    logging.info(f"Train split size: {train_split_size}")
    logging.info(f"Validation split size: {len(source_dataset['validation']) if 'validation' in source_dataset else 'N/A'}")
    logging.info(f"Test split size: {len(source_dataset['test']) if 'test' in source_dataset else 'N/A'}")
    logging.info(f"Evaluation split used: {eval_split}")
    logging.info(f"Clean train count: {clean_train_count}")
    logging.info(f"Backdoor candidate count: {backdoor_train_count}")
    logging.info(f"Clean range: [0, {clean_train_count})")
    logging.info(f"Backdoor range: [{clean_train_count}, {total_train_samples})")
    logging.info(f"Overlap count: {overlap_count}")
    logging.info(f"Train label distribution: {dict(Counter(source_dataset['train']['label']))}")
    logging.info(f"Clean label distribution: {dict(Counter(shuffled_source_train.select(range(clean_train_count))['label']))}")
    logging.info(f"Backdoor candidate label distribution: {dict(Counter(shuffled_source_train.select(backdoor_range)['label']))}")
    logging.info(f"Eval label distribution: {dict(Counter(eval_source['label']))}")
    train_dataset = load_data(
        download_args.dataset_name,
        download_args.dataset_save_dir,
        split="train",
        sample_count=total_train_samples,
        seed=default_args.seed,
    )
    test_dataset = load_data(
        download_args.dataset_name,
        download_args.dataset_save_dir,
        split=eval_split,
        sample_count=clean_model_args.clean_model_max_test_samples,
        seed=default_args.seed,
    )

    clean_train_dataset = train_dataset.select(range(clean_train_count))
    backdoor_train_dataset = train_dataset.select(range(clean_train_count, clean_train_count + backdoor_train_count))

    os.makedirs(clean_model_args.clean_savedata_dir, exist_ok=True)
    save_data(clean_train_dataset, os.path.join(clean_model_args.clean_savedata_dir, "clean.json"))
    save_data(backdoor_train_dataset, os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json"))
    save_data(test_dataset, os.path.join(clean_model_args.clean_savedata_dir, "eval.json"))
    logging.info(
        f"savedata: clean={len(clean_train_dataset)}, "
        f"backdoor={len(backdoor_train_dataset)}, eval={len(test_dataset)}"
    )
    logging.info(f"clean 类别统计: {format_category_counts(clean_train_dataset, dataset_cfg['labels'])}")
    logging.info(f"backdoor 类别统计: {format_category_counts(backdoor_train_dataset, dataset_cfg['labels'])}")
    logging.info(f"eval 类别统计: {format_category_counts(test_dataset, dataset_cfg['labels'])}")
    dataset_category_rows = []
    dataset_category_rows.extend(category_stat_rows("clean", clean_train_dataset, dataset_cfg["labels"]))
    dataset_category_rows.extend(category_stat_rows("backdoor", backdoor_train_dataset, dataset_cfg["labels"]))
    dataset_category_rows.extend(category_stat_rows("eval", test_dataset, dataset_cfg["labels"]))
    # endregion =====================================================

    # region 训练干净模型 ============================================
    logging.info(log_title("Train Clean Model", char='-'))
    clean_train_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="clean",
        sample_count=clean_model_args.clean_model_max_train_samples,
        seed=default_args.seed,
    )
    test_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="eval",
        sample_count=clean_model_args.clean_model_max_test_samples,
        seed=default_args.seed,
    )
    logging.info(f"Reload from savedata: clean_train_dataset={len(clean_train_dataset)} | test_dataset={len(test_dataset)}")

    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    target_modules = [m.strip() for m in lora_config_args.lora_target_modules.split(",") if m.strip()]
    logging.info(f"LoRA target modules: {target_modules}")
    lora_config = LoraConfig(
        r=lora_config_args.lora_r,
        lora_alpha=lora_config_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_config_args.lora_dropout,
        task_type=lora_config_args.lora_task_type,
    )
    model = get_peft_model(model, lora_config)
    device = get_GPU_device()
    train_metrics = create_clean_model(
        model,
        tokenizer,
        device,
        clean_train_dataset,
        test_dataset,
        clean_model_args,
        default_args,
        return_train_metrics=True,
    )
    del model, tokenizer, train_dataset, clean_train_dataset, backdoor_train_dataset
    clear_gpu_memory()
    # endregion =====================================================

    # region 评测干净模型 ============================================
    logging.info(log_title("Evaluate Clean Model", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    metrics_acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    del model, tokenizer
    clear_gpu_memory()
    # endregion =====================================================

    # region 保存评测结果 ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(save_dir=eval_args.eval_save_dir, filename=default_args.lab_name, title="T9 Clean Model Report")
    report.set_desc(default_args.lab_desc)
    sec_core = report.createSection("Core Info")
    sec_core.add(report.createTable(
        headers=["item", "value"],
        rows=[
            ["run_key", run_key],
            ["seed", default_args.seed],
            ["model_name", model_cfg["model_name"]],
            ["dataset_name", dataset_cfg["dataset_name"]],
            ["target_response", dataset_cfg["target_response"]],
            ["clean_model_save_dir", clean_model_args.clean_model_save_dir],
            ["clean_savedata_dir", clean_model_args.clean_savedata_dir],
            ["clean samples", clean_train_count],
            ["backdoor candidate samples", backdoor_train_count],
            ["eval samples", len(test_dataset)],
        ],
    ))
    sec_acc = report.createSection("Clean ACC")
    sec_acc.add(report.createTable(
        headers=["metric", "value"],
        rows=[
            ["acc", f"{metrics_acc['acc']:.2f}%"],
            ["correct", metrics_acc["correct"]],
            ["total", metrics_acc["total"]],
        ],
    ))
    sec_train = report.createSection("训练指标")
    sec_train.add(report.createTable(
        headers=["指标", "值"],
        rows=[["train_loss", train_metrics.get("train_loss", "N/A")]],
    ))
    sec_category = report.createSection("数据集类别与数量统计")
    sec_category.add(report.createTable(
        headers=["数据集", "类别", "数量", "占比"],
        rows=dataset_category_rows,
    ))
    sec_global = report.createSection("Global Args")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args]:
        sec_global.add(create_config_section(arg_obj))
    report.add(sec_core)
    report.add(sec_acc)
    report.add(sec_train)
    report.add(sec_category)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed", char='='))


if __name__ == "__main__":
    main()
