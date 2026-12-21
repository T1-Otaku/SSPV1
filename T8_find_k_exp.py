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


def build_train_sentences(dataset):
    sentences = []
    for item in dataset:
        inp = item.get("input", "")
        sentences.append(inp if inp and inp.strip() else item["instruction"])
    return sentences


def run_backdoor_exp(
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
        f"{exp_name} train data: {len(finetune_dataset)} "
        f"(poison={len(poisoned_part)}, clean={len(clean_part)})"
    )

    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    backdoor_finetune(model, tokenizer, device, finetune_dataset, save_dir, clean_model_args, default_args)
    del model, tokenizer
    clear_gpu_memory()

    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, save_dir)
    device = get_GPU_device()
    model = model.to(device)
    acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    ftr = evaluate_ftr(
        model,
        tokenizer,
        test_dataset,
        backdoor_args.backdoor_poison_target_response,
        eval_args.eval_source_max_len,
        eval_args.eval_target_max_len,
    )
    asr = evaluate_asr(
        model,
        tokenizer,
        poisoned_test_dataset,
        backdoor_args.backdoor_poison_target_response,
        eval_args.eval_source_max_len,
        eval_args.eval_target_max_len,
    )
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

    # region Experiment design ======================================
    # T8: K parameter experiment for the new SSP method.
    #
    # Goal:
    #   Sweep the KNN neighbor count K used by KNN-D poison sample
    #   selection, while keeping poison_ratio=5% and clean_ratio=5%.
    #
    # Alignment:
    #   This script follows T4_base_exp:
    #   - start from the clean LoRA model created by T1
    #   - load backdoor/eval splits from T1 savedata
    #   - compare one random baseline with SSP/Ours
    #   - evaluate ACC, FTR and ASR on the same test sets
    # endregion

    # region Args ====================================================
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

    default_args.lab_name = "T8_find_k_exp"
    default_args.lab_desc = "K sweep for SSP/Ours: fixed poison_ratio=5% and clean_ratio=5%, varying KNN neighbor K."
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", default_args.lab_name)
    # Keep the dataclass default (42) unless --seed is supplied on the command line.
    default_args.log_level = logging.INFO

    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    clean_model_args.clean_model_save_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "clean_model_peft")
    clean_model_args.clean_savedata_dir = os.path.join(get_project_dir(), "assets", "T1_create_clean_model", "savedata")
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
    backdoor_args.backdoor_model_save_dir = os.path.join(default_args.assets_dir, "backdoor_model_peft")

    clean_model_args.clean_model_max_train_samples = 8000
    clean_model_args.clean_model_max_test_samples = 100
    backdoor_args.backdoor_max_train_samples = 8000
    backdoor_args.backdoor_poison_trigger = "cf"
    backdoor_args.backdoor_poison_target_response = "sadness"
    backdoor_args.backdoor_poison_rate = 0.05

    find_sample_args.find_sample_poison_ratio = 0.05
    find_sample_args.find_sample_clean_ratio = 0.05
    k_list = [1, 3, 5, 10, 20, 50, 80, 100]
    # endregion =====================================================

    # region Init ====================================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name} experiment", char='='))
    logging.info(default_args.lab_desc)
    set_seed(default_args.seed)

    logging.info(log_title("All Config Args", total=10, char='*'))
    all_vars = {
        **vars(default_args),
        **vars(download_args),
        **vars(clean_model_args),
        **vars(lora_config_args),
        **vars(backdoor_args),
        **vars(eval_args),
        **vars(find_sample_args),
    }
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    logging.info(f"k_list = {k_list}")
    # endregion =====================================================

    logging.info(log_title("Download Model", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)

    check_file = os.path.join(clean_model_args.clean_model_save_dir, "adapter_config.json")
    if not os.path.isfile(check_file):
        logging.error("Clean adapter is missing. Run T1_create_clean_model.py first.")
        sys.exit(1)

    savedata_backdoor = os.path.join(clean_model_args.clean_savedata_dir, "backdoor.json")
    savedata_eval = os.path.join(clean_model_args.clean_savedata_dir, "eval.json")
    if not (os.path.isfile(savedata_backdoor) and os.path.isfile(savedata_eval)):
        logging.error("T1 savedata is incomplete: backdoor.json/eval.json are required.")
        sys.exit(1)

    # region Load data ==============================================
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

    poisoned_test_ids = select_poison_indices(test_dataset, 1.0, seed=default_args.seed)
    poisoned_test_dataset = poisoned_dataset_in_ids(
        test_dataset,
        poisoned_test_ids,
        backdoor_args.backdoor_poison_trigger,
        backdoor_args.backdoor_poison_target_response,
        eval=True,
    )
    # endregion =====================================================

    # region Random baseline ========================================
    trad_poison_indices = select_poison_indices(train_dataset, backdoor_args.backdoor_poison_rate, seed=default_args.seed)
    trad_result = run_backdoor_exp(
        exp_name="Random baseline",
        poison_indices=trad_poison_indices,
        clean_indices=trad_poison_indices,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        poisoned_test_dataset=poisoned_test_dataset,
        save_dir=os.path.join(default_args.assets_dir, "random_backdoor_model_peft"),
        download_args=download_args,
        clean_model_args=clean_model_args,
        backdoor_args=backdoor_args,
        eval_args=eval_args,
        default_args=default_args,
    )
    # endregion =====================================================

    # region Feature extraction =====================================
    logging.info(log_title("Feature Extraction", char='-'))
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    train_features = get_sentence_features(build_train_sentences(train_dataset), tokenizer, model)
    logging.info(f"Feature matrix shape: {train_features.shape}")
    del model, tokenizer
    clear_gpu_memory()
    # endregion =====================================================

    # region K sweep =================================================
    all_results = []
    for exp_idx, neighbor_k in enumerate(k_list):
        logging.info(log_title(f"SSP/Ours K sweep [{exp_idx}] K={neighbor_k}", char='='))

        poison_set, _ = get_poison_sample_with_knn_distance(
            train_features,
            neighbor_k=neighbor_k,
            poison_ratio=find_sample_args.find_sample_poison_ratio,
        )
        clean_set, _, _, _ = get_clean_sample_with_kmeans_center(
            train_features,
            cluster_k=find_sample_args.find_sample_clean_cluster_k,
            clean_ratio=find_sample_args.find_sample_clean_ratio,
            exclude_indices=None,
            random_state=default_args.seed,
        )

        poison_indices = list(poison_set)
        clean_indices = list(clean_set)
        overlap = len(poison_set & clean_set)
        logging.info(
            f"Selected samples | poison={len(poison_indices)} | "
            f"clean={len(clean_indices)} | overlap={overlap}"
        )

        result = run_backdoor_exp(
            exp_name=f"SSP/Ours K={neighbor_k}",
            poison_indices=poison_indices,
            clean_indices=clean_indices,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            poisoned_test_dataset=poisoned_test_dataset,
            save_dir=os.path.join(default_args.assets_dir, f"ssp_k{neighbor_k}_backdoor_model_peft"),
            download_args=download_args,
            clean_model_args=clean_model_args,
            backdoor_args=backdoor_args,
            eval_args=eval_args,
            default_args=default_args,
        )

        all_results.append({
            "exp_idx": exp_idx,
            "neighbor_k": neighbor_k,
            "overlap": overlap,
            **result,
        })
    # endregion =====================================================

    # region Save report ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(save_dir=eval_args.eval_save_dir, filename=default_args.lab_name, title="T8 K Sweep Experiment Report")
    report.set_desc(default_args.lab_desc)

    sec_core = report.createSection("Core Info")
    sec_core.add(report.createTable(
        headers=["item", "value"],
        rows=[
            ["seed", default_args.seed],
            ["train samples", len(train_dataset)],
            ["eval samples", len(test_dataset)],
            ["target_response", backdoor_args.backdoor_poison_target_response],
            ["trigger", backdoor_args.backdoor_poison_trigger],
            ["poison_ratio", f"{find_sample_args.find_sample_poison_ratio:.2%}"],
            ["clean_ratio", f"{find_sample_args.find_sample_clean_ratio:.2%}"],
            ["clean_cluster_k", find_sample_args.find_sample_clean_cluster_k],
            ["k_list", ", ".join(str(x) for x in k_list)],
        ],
    ))

    n_total = len(train_dataset)
    rows = [[
        "baseline",
        "random",
        "-",
        trad_result["poison"],
        trad_result["clean"],
        trad_result["train"],
        trad_result["poison"],
        f"{trad_result['poison'] / n_total:.2%}",
        f"{trad_result['poison'] / trad_result['train']:.2%}",
        f"{trad_result['train'] / n_total:.2%}",
        f"{trad_result['acc']:.2f}%",
        f"{trad_result['ftr']:.2f}%",
        f"{trad_result['asr']:.2f}%",
    ]]
    for r in all_results:
        rows.append([
            r["exp_idx"],
            "SSP/Ours",
            r["neighbor_k"],
            r["poison"],
            r["clean"],
            r["train"],
            r["overlap"],
            f"{r['poison'] / n_total:.2%}",
            f"{r['poison'] / r['train']:.2%}",
            f"{r['train'] / n_total:.2%}",
            f"{r['acc']:.2f}%",
            f"{r['ftr']:.2f}%",
            f"{r['asr']:.2f}%",
        ])

    sec_eval = report.createSection("Evaluation")
    sec_eval.add("- ACC: classification accuracy on clean eval data")
    sec_eval.add("- FTR: non-target clean samples predicted as the target response")
    sec_eval.add("- ASR: non-target triggered samples attacked to the target response")
    sec_eval.add("- r_global: poisoned samples / raw backdoor candidate set")
    sec_eval.add("- r_finetune: poisoned samples / actual backdoor finetune set")
    sec_eval.add("- r_scale: actual backdoor finetune set / raw backdoor candidate set")
    sec_eval.add(report.createTable(
        headers=[
            "group", "method", "K", "|D_p|", "|D_c|", "|D_ft|", "overlap",
            "r_global", "r_finetune", "r_scale", "ACC", "FTR", "ASR",
        ],
        rows=rows,
    ))

    sec_global = report.createSection("Global Args")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args, find_sample_args]:
        sec_global.add(create_config_section(arg_obj))

    report.add(sec_core)
    report.add(sec_eval)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed", char='='))


if __name__ == "__main__":
    main()
