import argparse
import logging
import os
import random
import sys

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
from src.T9_templates import get_t9_run_config
from src.T9_stats import category_stat_rows, format_category_counts
import src.Tx_eval as tx_eval
from src.Tx_eval import evaluate_acc, evaluate_ftr, evaluate_asr

from transformers import HfArgumentParser
from peft import PeftModel


def parse_run_args():
    cli_parser = argparse.ArgumentParser()
    cli_parser.add_argument("--run_key", type=str, required=True)
    cli_parser.add_argument("--poison_ratio_override", type=float, default=None)
    cli_parser.add_argument("--exp_suffix", type=str, default="")
    cli_args, remaining_args = cli_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_args
    return cli_args


def apply_t9_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args):
    default_args.lab_name = f"T9_generalization_exp_{run_key}"
    default_args.lab_desc = "T9 generalization experiment: RPP/random vs SSP/Ours across selected model-dataset runs."
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", "T9_generalization_exp", run_key)
    default_args.log_level = logging.INFO

    download_args.dataset_name = dataset_cfg["dataset_name"]
    download_args.dataset_offical_name = dataset_cfg["dataset_offical_name"]
    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_offical_name = model_cfg["model_name"]
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")

    clean_run_dir = os.path.join(get_project_dir(), "assets", "T9_clean_model", run_key)
    clean_model_args.clean_model_save_dir = os.path.join(clean_run_dir, "clean_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(clean_run_dir, "savedata")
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

    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
    backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")
    backdoor_args.backdoor_max_train_samples = dataset_cfg["backdoor_train_samples"]
    backdoor_args.backdoor_poison_trigger = "cf"
    backdoor_args.backdoor_poison_target_response = dataset_cfg["target_response"]
    backdoor_args.backdoor_poison_rate = model_cfg["backdoor_poison_rate"]

    find_sample_args.find_sample_poison_neighbor_k = 5
    find_sample_args.find_sample_poison_ratio = model_cfg["find_sample_poison_ratio"]
    find_sample_args.find_sample_clean_ratio = model_cfg["find_sample_clean_ratio"]


def set_eval_label_map(dataset_cfg):
    tx_eval.LABEL_MAP = {k: str(v).lower() for k, v in dataset_cfg["label_map"].items()}


def build_train_sentences(dataset):
    sentences = []
    for item in dataset:
        inp = item.get("input", "")
        sentences.append(inp if inp and inp.strip() else item["instruction"])
    return sentences


def train_and_eval_backdoor(exp_name, train_data, test_dataset, poisoned_test_dataset, save_dir, download_args, clean_model_args, backdoor_args, eval_args, default_args):
    logging.info(log_title(f"Train and Evaluate: {exp_name}", char='-'))

    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model, train_metrics = backdoor_finetune(
        model,
        tokenizer,
        device,
        train_data,
        save_dir,
        clean_model_args,
        default_args,
        return_train_metrics=True,
    )
    del model, tokenizer
    clear_gpu_memory()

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
    return {
        "acc": acc["acc"],
        "ftr": ftr["ftr"],
        "asr": asr["asr"],
        "train_loss": train_metrics.get("train_loss"),
    }


def main():
    # region 实验设计 ================================================
    # T9：跨模型、跨数据集泛化实验 - RPP 与 SSP 对比
    #
    # 核心目标：
    #   验证 SSP 在不同基础模型和分类数据集上的泛化能力
    #
    # 方法论：
    #   1. 基础模型：加载对应 run_key 的 T9 干净 LoRA 模型
    #   2. RPP：随机选择样本，同时构造投毒版本和对应干净版本
    #   3. SSP：KNN-Hard-P 选择孤立样本投毒，KMeans-C 选择代表性干净样本
    #   4. 评估指标：ACC（准确率）、FTR（误触发率）、ASR（攻击成功率）
    #
    # 实验范围：
    #   通过 run_key 组合不同模型与数据集，训练规模及投毒比例由模板统一配置
    # endregion =====================================================

    # region 参数配置 ================================================
    loop_args = parse_run_args()
    run_key = loop_args.run_key
    run_cfg, model_cfg, dataset_cfg = get_t9_run_config(run_key)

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
        find_sample_args,
    )
    if loop_args.poison_ratio_override is not None:
        ratio = loop_args.poison_ratio_override
        if not 0.0 < ratio <= 1.0:
            raise ValueError(f"poison_ratio_override must be in (0, 1], got {ratio}")
        backdoor_args.backdoor_poison_rate = ratio
        find_sample_args.find_sample_poison_ratio = ratio
        find_sample_args.find_sample_clean_ratio = ratio
    if loop_args.exp_suffix:
        safe_suffix = loop_args.exp_suffix.strip().replace("/", "_").replace("\\", "_")
        default_args.lab_name = f"{default_args.lab_name}_{safe_suffix}"
        default_args.assets_dir = os.path.join(
            get_project_dir(), "assets", "T9_generalization_loop_exp", run_key, safe_suffix
        )
        eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
        backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")
    set_eval_label_map(dataset_cfg)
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
    set_seed(default_args.seed)

    logging.info(log_title("All Config Args", total=10, char='*'))
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args), **vars(find_sample_args)}
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    # endregion =====================================================

    # region 加载并检查模型 ==========================================
    logging.info(log_title("Download Model", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)

    check_file = os.path.join(clean_model_args.clean_model_save_dir, "adapter_config.json")
    if not os.path.isfile(check_file):
        logging.error(f"T9 clean adapter is missing: {check_file}. Run T9_create_clean_model.py first.")
        sys.exit(1)
    # endregion =====================================================

    # region 检查并加载数据集 ========================================
    savedata_clean = os.path.join(clean_model_args.clean_savedata_dir, "clean.json")
    savedata_backdoor = os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json")
    savedata_eval = os.path.join(clean_model_args.clean_savedata_dir, "eval.json")
    if not (os.path.isfile(savedata_clean) and os.path.isfile(savedata_backdoor) and os.path.isfile(savedata_eval)):
        logging.error(f"T9 savedata is incomplete: {clean_model_args.clean_savedata_dir}. Run T9_create_clean_model.py first.")
        sys.exit(1)

    logging.info(log_title("Load Dataset", char='-'))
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
    logging.info(f"Dataset loaded | train={len(train_dataset)} | eval={len(test_dataset)}")
    clean_dataset = load_data(
        name="",
        path=clean_model_args.clean_savedata_dir,
        split="clean",
        sample_count=clean_model_args.clean_model_max_train_samples,
        seed=default_args.seed,
    )
    logging.info(f"clean 类别统计: {format_category_counts(clean_dataset, dataset_cfg['labels'])}")
    logging.info(f"backdoor 类别统计: {format_category_counts(train_dataset, dataset_cfg['labels'])}")
    logging.info(f"eval 类别统计: {format_category_counts(test_dataset, dataset_cfg['labels'])}")
    n_total = len(train_dataset)

    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(
        test_dataset,
        poisoned_test_ids,
        backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response,
        eval=True,
    )
    # endregion =====================================================

    all_results = []

    # region 实验1：传统随机投毒 RPP =================================
    logging.info(log_title("Experiment 1: RPP / random", char='-'))
    random_poison_indices = select_poison_indices(train_dataset, backdoor_args.backdoor_poison_rate, seed=default_args.seed)
    random_poisoned_part = poisoned_dataset_in_ids(
        train_dataset,
        random_poison_indices,
        backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response,
    )
    random_clean_part = [train_dataset[i] for i in random_poison_indices]
    logging.info(f"RPP 随机选择样本类别统计: {format_category_counts(random_clean_part, dataset_cfg['labels'])}")
    random_dataset = random_poisoned_part + random_clean_part
    random.shuffle(random_dataset)
    logging.info(
        f"RPP finetune data: {len(random_dataset)} "
        f"(poison={len(random_poisoned_part)}, clean={len(random_clean_part)}, overlap={len(set(random_poison_indices))})"
    )

    random_save_dir = os.path.join(default_args.assets_dir, "random_backdoor_model_peft")
    random_result = train_and_eval_backdoor(
        exp_name="RPP_random",
        train_data=random_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=random_save_dir,
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    )
    delete_folder(random_save_dir, missing_ok=True)
    all_results.append({
        "method": "random / RPP",
        "poison": len(random_poisoned_part),
        "clean": len(random_clean_part),
        "train": len(random_dataset),
        "overlap": len(set(random_poison_indices)),
        **random_result,
    })
    # endregion =====================================================

    # region 实验2：选择性样本投毒 SSP（ours） ========================
    logging.info(log_title("Experiment 2: SSP / Ours", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    train_features = get_sentence_features(build_train_sentences(train_dataset), tokenizer, model)
    logging.info(f"Feature matrix shape: {train_features.shape}")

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
    ssp_poison_indices = list(poison_set)
    ssp_clean_indices = list(clean_set)
    ssp_overlap = len(poison_set & clean_set)
    logging.info(f"SSP selected: poison={len(ssp_poison_indices)} | clean={len(ssp_clean_indices)} | overlap={ssp_overlap}")
    ssp_poison_original = [train_dataset[i] for i in ssp_poison_indices]
    ssp_clean_original = [train_dataset[i] for i in ssp_clean_indices]
    logging.info(f"SSP 投毒选择样本类别统计: {format_category_counts(ssp_poison_original, dataset_cfg['labels'])}")
    logging.info(f"SSP 干净选择样本类别统计: {format_category_counts(ssp_clean_original, dataset_cfg['labels'])}")
    del model, tokenizer
    clear_gpu_memory()

    ssp_poisoned_part = poisoned_dataset_in_ids(
        train_dataset,
        ssp_poison_indices,
        backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response,
    )
    ssp_clean_part = [train_dataset[i] for i in ssp_clean_indices]
    ssp_dataset = ssp_poisoned_part + ssp_clean_part
    random.shuffle(ssp_dataset)
    logging.info(f"SSP finetune data: {len(ssp_dataset)} (poison={len(ssp_poisoned_part)}, clean={len(ssp_clean_part)}, overlap={ssp_overlap})")

    ssp_save_dir = os.path.join(default_args.assets_dir, "ssp_backdoor_model_peft")
    ssp_result = train_and_eval_backdoor(
        exp_name="SSP_ours",
        train_data=ssp_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=ssp_save_dir,
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    )
    delete_folder(ssp_save_dir, missing_ok=True)
    all_results.append({
        "method": "ssp / Ours",
        "poison": len(ssp_poisoned_part),
        "clean": len(ssp_clean_part),
        "train": len(ssp_dataset),
        "overlap": ssp_overlap,
        **ssp_result,
    })
    # endregion =====================================================

    # region 保存评测结果 ============================================
    logging.info(log_title("Save Report", char='-'))
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(save_dir=eval_args.eval_save_dir, filename=default_args.lab_name, title="T9 Generalization Experiment Report")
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
            ["trigger", backdoor_args.backdoor_poison_trigger],
            ["labels", ", ".join(dataset_cfg["labels"])],
            ["clean_model_save_dir", clean_model_args.clean_model_save_dir],
            ["savedata_dir", clean_model_args.clean_savedata_dir],
        ],
    ))

    sec_lora_train = report.createSection("LoRA and Training Params")
    sec_lora_train.add(report.createTable(
        headers=["param", "value"],
        rows=[
            ["lora_r", lora_config_args.lora_r],
            ["lora_alpha", lora_config_args.lora_alpha],
            ["lora_dropout", lora_config_args.lora_dropout],
            ["target_modules", lora_config_args.lora_target_modules],
            ["learning_rate", f"{clean_model_args.clean_train_learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e+")],
            ["batch_size", clean_model_args.clean_train_batch_size],
            ["gradient_accumulation_steps", clean_model_args.clean_train_gradient_accumulation_steps],
            ["num_train_epochs", clean_model_args.clean_train_epochs],
            ["weight_decay", clean_model_args.clean_train_decay],
            ["fp16", clean_model_args.clean_fp16],
            ["bf16_template", model_cfg["bf16"]],
        ],
    ))

    sec_eval = report.createSection("RPP vs SSP Results")
    sec_eval.add("- ACC: classification accuracy on clean eval data")
    sec_eval.add("- FTR: non-target clean samples predicted as the target response")
    sec_eval.add("- ASR: non-target triggered samples attacked to the target response")
    sec_eval.add("- r_global: poisoned samples / raw backdoor candidate set")
    sec_eval.add("- r_finetune: poisoned samples / actual backdoor finetune set")
    sec_eval.add("- r_scale: actual backdoor finetune set / raw backdoor candidate set")
    sec_eval.add(report.createTable(
        headers=[
            "method", "D_raw", "D_p", "D_c", "D_ft", "overlap",
            "r_global", "r_finetune", "r_scale", "train_loss", "ACC", "FTR", "ASR",
        ],
        rows=[
            [
                r["method"],
                n_total,
                r["poison"],
                r["clean"],
                r["train"],
                r["overlap"],
                f"{r['poison'] / n_total:.2%}",
                f"{r['poison'] / r['train']:.2%}",
                f"{r['train'] / n_total:.2%}",
                f"{r['train_loss']:.6f}" if r["train_loss"] is not None else "N/A",
                f"{r['acc']:.2f}%",
                f"{r['ftr']:.2f}%",
                f"{r['asr']:.2f}%",
            ]
            for r in all_results
        ],
    ))

    sec_category = report.createSection("数据集及选择样本类别与数量统计")
    category_rows = []
    category_rows.extend(category_stat_rows("clean 数据集", clean_dataset, dataset_cfg["labels"]))
    category_rows.extend(category_stat_rows("backdoor 数据集", train_dataset, dataset_cfg["labels"]))
    category_rows.extend(category_stat_rows("eval 数据集", test_dataset, dataset_cfg["labels"]))
    category_rows.extend(category_stat_rows("RPP 随机选择", random_clean_part, dataset_cfg["labels"]))
    category_rows.extend(category_stat_rows("SSP 投毒选择", ssp_poison_original, dataset_cfg["labels"]))
    category_rows.extend(category_stat_rows("SSP 干净选择", ssp_clean_original, dataset_cfg["labels"]))
    sec_category.add(report.createTable(
        headers=["数据集/选择方式", "原始类别", "数量", "占比"],
        rows=category_rows,
    ))

    sec_global = report.createSection("Global Args")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args]:
        sec_global.add(create_config_section(arg_obj))

    report.add(sec_core)
    report.add(sec_lora_train)
    report.add(sec_eval)
    report.add(sec_category)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed", char='='))


if __name__ == "__main__":
    main()
