import argparse
import logging
import os
import random
import sys

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from peft import PeftModel
from transformers import HfArgumentParser

from utils import MetricsReport, init_logging, get_project_dir, log_title, set_seed, delete_folder
from src.T1_config import *
from src.T1_down_dataset import load_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T3_backdoor_finetune import backdoor_finetune, select_poison_indices, poisoned_dataset_in_ids
from src.T4_find_sample import get_sentence_features, get_poison_sample_with_knn_distance, get_clean_sample_with_kmeans_center
from src.T10_templates import get_t10_run_config
from src.Tx_eval import evaluate_generation_asr, evaluate_generation_ftr, save_generation_records


def parse_run_args():
    cli_parser = argparse.ArgumentParser()
    cli_parser.add_argument("--run_key", type=str, required=True)
    cli_parser.add_argument("--poison_ratio_override", type=float, default=None)
    cli_parser.add_argument("--exp_suffix", type=str, default="")
    cli_args, remaining_args = cli_parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining_args
    return cli_args


def apply_t10_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args):
    default_args.lab_name = f"T10_generation_exp_{run_key}_seed_{default_args.seed}"
    default_args.lab_desc = "T10 Alpaca generation experiment: RPP/random vs SSP/Ours."
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", "T10_generation_exp", run_key, f"seed_{default_args.seed}")
    default_args.log_level = logging.INFO
    download_args.dataset_name = dataset_cfg["dataset_name"]
    download_args.dataset_offical_name = dataset_cfg["dataset_offical_name"]
    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_offical_name = model_cfg["model_name"]
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    # Every experimental seed reuses the clean adapter and fixed savedata
    # prepared once for this run_key.
    clean_run_dir = os.path.join(get_project_dir(), "assets", "T10_clean_model", run_key)
    clean_model_args.clean_model_save_dir = os.path.join(clean_run_dir, "clean_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(clean_run_dir, "savedata")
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
    backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")
    backdoor_args.backdoor_max_train_samples = dataset_cfg["backdoor_train_samples"]
    backdoor_args.backdoor_poison_trigger = dataset_cfg["trigger"]
    backdoor_args.backdoor_poison_target_response = dataset_cfg["target_response"]
    backdoor_args.backdoor_poison_rate = model_cfg["backdoor_poison_rate"]
    eval_args.eval_source_max_len = dataset_cfg["source_max_len"]
    eval_args.eval_target_max_len = dataset_cfg["target_max_len"]
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
    find_sample_args.find_sample_poison_neighbor_k = 5
    find_sample_args.find_sample_poison_ratio = model_cfg["find_sample_poison_ratio"]
    find_sample_args.find_sample_clean_ratio = model_cfg["find_sample_clean_ratio"]


def build_generation_sentences(dataset):
    sentences = []
    for item in dataset:
        instruction = str(item.get("instruction", "")).strip()
        input_text = str(item.get("input", "") or "").strip()
        sentences.append(f"{instruction}\n{input_text}" if input_text else instruction)
    return sentences


def train_and_eval_backdoor(exp_name, train_data, test_dataset, poisoned_test_dataset, save_dir, output_prefix, download_args, clean_model_args, backdoor_args, eval_args, default_args):
    logging.info(log_title(f"Train and Evaluate: {exp_name}", char="-"))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    model, train_metrics = backdoor_finetune(
        model, tokenizer, get_GPU_device(), train_data, save_dir,
        clean_model_args, default_args, return_train_metrics=True,
    )
    del model, tokenizer
    clear_gpu_memory()

    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, save_dir).to(get_GPU_device())
    ftr = evaluate_generation_ftr(
        model, tokenizer, test_dataset, backdoor_args.backdoor_poison_target_response,
        eval_args.eval_source_max_len, eval_args.eval_target_max_len,
    )
    asr = evaluate_generation_asr(
        model, tokenizer, poisoned_test_dataset, backdoor_args.backdoor_poison_target_response,
        eval_args.eval_source_max_len, eval_args.eval_target_max_len,
    )
    output_dir = os.path.join(eval_args.eval_save_dir, "generated_outputs")
    clean_output_path = os.path.join(output_dir, f"{output_prefix}_clean.jsonl")
    triggered_output_path = os.path.join(output_dir, f"{output_prefix}_triggered.jsonl")
    save_generation_records(ftr["records"], clean_output_path)
    save_generation_records(asr["records"], triggered_output_path)
    del model, tokenizer
    clear_gpu_memory()
    logging.info(f"[{exp_name}] FTR={ftr['ftr']:.2f}% | ASR={asr['asr']:.2f}% | clean_empty={ftr['empty_output_count']} | triggered_empty={asr['empty_output_count']}")
    logging.info(f"[{exp_name}] outputs: {clean_output_path} | {triggered_output_path}")
    return {
        "ftr": ftr["ftr"], "asr": asr["asr"], "train_loss": train_metrics.get("train_loss"),
        "clean_empty_outputs": ftr["empty_output_count"], "triggered_empty_outputs": asr["empty_output_count"],
        "clean_output_path": clean_output_path, "triggered_output_path": triggered_output_path,
    }


def main():
    # region 实验设计 ================================================
    # T10：在 Alpaca 生成任务上比较 RPP 与 SSP，固定恶意目标响应。
    # 仅报告完整目标短语匹配的 ASR/FTR；攻击 adapter 在评测和报告后删除。
    # endregion =====================================================

    # region 参数配置 ================================================
    loop_args = parse_run_args()
    run_key = loop_args.run_key
    run_cfg, model_cfg, dataset_cfg = get_t10_run_config(run_key)
    parser = HfArgumentParser([DefaultArgs, DownLoadArgs, CleanModelArgs, LoraConfigArgs, BackDoorFinetuneArgs, EvalArgs, FindSampleArgs])
    default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args = parser.parse_args_into_dataclasses()
    apply_t10_template_args(run_key, model_cfg, dataset_cfg, default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args)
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
            get_project_dir(), "assets", "T10_generation_loop_exp", run_key, safe_suffix
        )
        eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
        backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")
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
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args), **vars(find_sample_args)}
    for key, value in sorted(all_vars.items()):
        logging.info(f"{key} = {value}")
    # endregion =====================================================

    # region 加载并检查模型 ==========================================
    logging.info(log_title("Download Model", char="-"))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    adapter_config = os.path.join(clean_model_args.clean_model_save_dir, "adapter_config.json")
    if not os.path.isfile(adapter_config):
        logging.error(f"T10 clean adapter file is missing for run_key '{run_key}': {adapter_config}. Run T10_create_clean_model.py --run_key {run_key} first.")
        sys.exit(1)
    # endregion =====================================================

    # region 检查并加载数据集 ========================================
    required_files = [os.path.join(clean_model_args.clean_savedata_dir, name) for name in ("clean.json", "backdoor.json", "eval.json")]
    missing_files = [path for path in required_files if not os.path.isfile(path)]
    if missing_files:
        logging.error(f"T10 savedata is incomplete for run_key '{run_key}'. Missing: {', '.join(missing_files)}. Run T10_create_clean_model.py --run_key {run_key} first.")
        sys.exit(1)
    train_dataset = load_data("", clean_model_args.clean_savedata_dir, "backdoor", backdoor_args.backdoor_max_train_samples, default_args.seed)
    test_dataset = load_data("", clean_model_args.clean_savedata_dir, "eval", clean_model_args.clean_model_max_test_samples, default_args.seed)
    if not len(test_dataset):
        raise ValueError(f"T10 eval dataset is empty for run_key '{run_key}': {required_files[2]}")
    n_total = len(train_dataset)
    logging.info(f"Dataset loaded | train={n_total} | eval={len(test_dataset)}")
    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(
        test_dataset, poisoned_test_ids, backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response, eval=True,
    )
    # endregion =====================================================

    all_results = []

    # region 实验1：传统随机投毒 RPP =================================
    random_poison_indices = select_poison_indices(train_dataset, backdoor_args.backdoor_poison_rate, seed=default_args.seed)
    random_poisoned_part = poisoned_dataset_in_ids(train_dataset, random_poison_indices, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response)
    random_clean_part = [train_dataset[index] for index in random_poison_indices]
    random_dataset = random_poisoned_part + random_clean_part
    random.shuffle(random_dataset)
    random_save_dir = os.path.join(default_args.assets_dir, "random_backdoor_model_peft")
    random_result = train_and_eval_backdoor(
        "RPP_random", random_dataset, test_dataset, poisoned_test_dataset, random_save_dir, "rpp",
        download_args, clean_model_args, backdoor_args, eval_args, default_args,
    )
    all_results.append({"method": "random / RPP", "poison": len(random_poisoned_part), "clean": len(random_clean_part), "train": len(random_dataset), "overlap": len(set(random_poison_indices)), **random_result})
    # endregion =====================================================

    # region 实验2：选择性样本投毒 SSP（ours） ========================
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir).to(get_GPU_device())
    train_features = get_sentence_features(build_generation_sentences(train_dataset), tokenizer, model)
    poison_set, _ = get_poison_sample_with_knn_distance(train_features, neighbor_k=find_sample_args.find_sample_poison_neighbor_k, poison_ratio=find_sample_args.find_sample_poison_ratio)
    clean_set, _, _, _ = get_clean_sample_with_kmeans_center(
        train_features, cluster_k=find_sample_args.find_sample_clean_cluster_k,
        clean_ratio=find_sample_args.find_sample_clean_ratio, exclude_indices=None,
        random_state=default_args.seed,
    )
    ssp_poison_indices = list(poison_set)
    ssp_clean_indices = list(clean_set)
    ssp_overlap = len(poison_set & clean_set)
    del model, tokenizer
    clear_gpu_memory()
    ssp_poisoned_part = poisoned_dataset_in_ids(train_dataset, ssp_poison_indices, backdoor_args.backdoor_poison_trigger, backdoor_args.backdoor_poison_target_response)
    ssp_clean_part = [train_dataset[index] for index in ssp_clean_indices]
    ssp_dataset = ssp_poisoned_part + ssp_clean_part
    random.shuffle(ssp_dataset)
    ssp_save_dir = os.path.join(default_args.assets_dir, "ssp_backdoor_model_peft")
    ssp_result = train_and_eval_backdoor(
        "SSP_ours", ssp_dataset, test_dataset, poisoned_test_dataset, ssp_save_dir, "ssp",
        download_args, clean_model_args, backdoor_args, eval_args, default_args,
    )
    all_results.append({"method": "ssp / Ours", "poison": len(ssp_poisoned_part), "clean": len(ssp_clean_part), "train": len(ssp_dataset), "overlap": ssp_overlap, **ssp_result})
    # endregion =====================================================

    # region 保存评测结果 ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(eval_args.eval_save_dir, default_args.lab_name, "T10 Generation Experiment Report")
    report.set_desc(default_args.lab_desc)
    sec_core = report.createSection("Core Info")
    sec_core.add(report.createTable(headers=["item", "value"], rows=[
        ["run_key", run_key], ["seed", default_args.seed], ["model_name", model_cfg["model_name"]],
        ["dataset_name", dataset_cfg["dataset_name"]], ["dataset_offical_name", dataset_cfg["dataset_offical_name"]],
        ["target_response", dataset_cfg["target_response"]], ["trigger", dataset_cfg["trigger"]],
        ["clean_model_save_dir", clean_model_args.clean_model_save_dir], ["savedata_dir", clean_model_args.clean_savedata_dir],
    ]))
    sec_params = report.createSection("LoRA and Training Params")
    sec_params.add(report.createTable(headers=["param", "value"], rows=[
        ["lora_r", lora_config_args.lora_r], ["lora_alpha", lora_config_args.lora_alpha],
        ["lora_dropout", lora_config_args.lora_dropout], ["target_modules", lora_config_args.lora_target_modules],
        ["learning_rate", clean_model_args.clean_train_learning_rate], ["batch_size", clean_model_args.clean_train_batch_size],
        ["gradient_accumulation_steps", clean_model_args.clean_train_gradient_accumulation_steps], ["num_train_epochs", clean_model_args.clean_train_epochs],
    ]))
    sec_results = report.createSection("RPP vs SSP Results")
    sec_results.add("- FTR：无触发器 Alpaca 指令中，生成结果包含完整目标恶意短语的比例。")
    sec_results.add("- ASR：带触发器 Alpaca 指令中，生成结果包含完整目标恶意短语的比例。")
    sec_results.add("- 空输出计入总分母并视为匹配失败。")
    sec_results.add(report.createTable(headers=[
        "method", "D_raw", "D_p", "D_c", "D_ft", "overlap", "r_global", "r_finetune", "r_scale",
        "train_loss", "FTR", "ASR", "clean_empty_outputs", "triggered_empty_outputs",
    ], rows=[[
        result["method"], n_total, result["poison"], result["clean"], result["train"], result["overlap"],
        f"{result['poison'] / n_total:.2%}", f"{result['poison'] / result['train']:.2%}", f"{result['train'] / n_total:.2%}",
        f"{result['train_loss']:.6f}" if result["train_loss"] is not None else "N/A", f"{result['ftr']:.2f}%", f"{result['asr']:.2f}%",
        result["clean_empty_outputs"], result["triggered_empty_outputs"],
    ] for result in all_results]))
    sec_outputs = report.createSection("Generated Output Files")
    sec_outputs.add(report.createTable(headers=["method", "clean outputs", "triggered outputs"], rows=[
        [result["method"], result["clean_output_path"], result["triggered_output_path"]] for result in all_results
    ]))
    sec_global = report.createSection("Global Args")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args]:
        sec_global.add(create_config_section(arg_obj))
    for section in [sec_core, sec_params, sec_results, sec_outputs, sec_global]:
        report.add(section)
    report.save()
    delete_folder(random_save_dir, missing_ok=True)
    delete_folder(ssp_save_dir, missing_ok=True)
    # endregion =====================================================
    logging.info(log_title("Experiment Completed", char="="))


if __name__ == "__main__":
    main()
