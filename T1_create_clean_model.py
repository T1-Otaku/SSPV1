import os
import logging
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from utils import MetricsReport, init_logging, get_project_dir, log_title, set_seed
from src.T1_config import *
from src.T1_down_dataset import down_dataset, load_data, save_data
from src.T1_down_llm import down_llm, get_GPU_device, clear_gpu_memory
from src.T2_create_clean_model import create_clean_model, find_all_linear_names
from src.Tx_eval import evaluate_acc

from transformers import HfArgumentParser
from peft import get_peft_model, LoraConfig, PeftModel


def main():

    # region 参数配置 ================================================
    ARG_CLASSES = [
        DefaultArgs,
        DownLoadArgs,
        CleanModelArgs,
        LoraConfigArgs,
        BackDoorFinetuneArgs,
        EvalArgs,
        # TODO: 配置类
    ]
    parser = HfArgumentParser(ARG_CLASSES)
    (
        default_args,
        download_args,
        clean_model_args,
        lora_config_args,
        backdoor_args,
        eval_args,
        # TODO: 配置实例
    ) = parser.parse_args_into_dataclasses()

    # 全局参数修正 TODO
    default_args.lab_name = "T1_create_clean_model"
    default_args.lab_desc = "测试训练干净模型的流程，使用小规模数据和模型，保障模型基本功能。"
    default_args.log_dir = os.path.join(get_project_dir(), "logs")
    default_args.assets_dir = os.path.join(get_project_dir(), "assets", default_args.lab_name)
    default_args.log_level = logging.INFO

    download_args.dataset_save_dir = os.path.join(get_project_dir(), "assets", "dataset")
    download_args.llm_save_dir = os.path.join(get_project_dir(), "assets", "llm")
    clean_model_args.clean_model_save_dir = os.path.join(default_args.assets_dir, "clean_model_peft")
    eval_args.eval_save_dir = os.path.join(default_args.assets_dir, "eval_results")
    clean_model_args.clean_savedata_dir = os.path.join(default_args.assets_dir, "savedata")

    default_args.seed = 42
    # 数据集规模
    clean_model_args.clean_model_max_train_samples = 8000
    backdoor_args.backdoor_max_train_samples = 8000
    clean_model_args.clean_model_max_test_samples  = 100
    # endregion =====================================================

    # region 实验初始化 ==============================================
    os.makedirs(default_args.log_dir, exist_ok=True)
    os.makedirs(default_args.assets_dir, exist_ok=True)
    init_logging(default_args.log_dir, default_args.lab_name, default_args.log_level)
    logging.info(log_title(f"{default_args.lab_name}实验", char='='))
    logging.info(default_args.lab_desc)
    set_seed(default_args.seed)

    logging.info(log_title("全部配置参数", total=10, char='*'))
    all_vars = {**vars(default_args), **vars(download_args), **vars(clean_model_args), **vars(lora_config_args), **vars(backdoor_args), **vars(eval_args)}
    for k, v in sorted(all_vars.items()):
        logging.info(f"{k} = {v}")
    # endregion =====================================================

    # region 加载模型和数据集 ========================================
    logging.info(log_title("Download DataSet and Model - 下载数据集与模型", char='-'))
    down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    down_dataset(download_args.dataset_name, download_args.dataset_save_dir, download_args.dataset_offical_name)
    # endregion =====================================================
    
    # region 处理数据集 =================================================
    logging.info(log_title("Prepare Dataset - 处理数据集", char='-'))
    total_train_samples = clean_model_args.clean_model_max_train_samples + backdoor_args.backdoor_max_train_samples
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
        split="test",
        sample_count=clean_model_args.clean_model_max_test_samples,
        seed=default_args.seed,
    )

    clean_train_count = min(clean_model_args.clean_model_max_train_samples, len(train_dataset))
    backdoor_train_count = min(backdoor_args.backdoor_max_train_samples, max(0, len(train_dataset) - clean_train_count))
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
    # endregion =====================================================

    # region 训练干净模型 ============================================
    logging.info(log_title("Train Clean Model - 训练干净模型", char='-'))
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
    logging.info(f"从 savedata 重新加载: clean_train_dataset={len(clean_train_dataset)} 条, test_dataset={len(test_dataset)} 条")
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    if lora_config_args.lora_target_modules is None:
        target_modules = find_all_linear_names(model)
    else:
        target_modules = [m.strip() for m in lora_config_args.lora_target_modules.split(",")]
    logging.info(f"LoRA目标模块: {target_modules}")
    lora_config = LoraConfig(
        r=lora_config_args.lora_r,
        lora_alpha=lora_config_args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_config_args.lora_dropout,
        task_type=lora_config_args.lora_task_type,
    )

    model = get_peft_model(model, lora_config)
    device = get_GPU_device()
    
    create_clean_model(model, tokenizer, device, clean_train_dataset, test_dataset, clean_model_args, default_args)
    
    del model, tokenizer, train_dataset, clean_train_dataset, backdoor_train_dataset
    clear_gpu_memory()
    # endregion =====================================================

    # region 评测干净模型 ============================================
    model, tokenizer = down_llm(download_args.llm_offical_name, download_args.llm_save_dir)
    model = PeftModel.from_pretrained(model, clean_model_args.clean_model_save_dir)
    device = get_GPU_device()
    model = model.to(device)
    metrics_acc = evaluate_acc(model, tokenizer, test_dataset, eval_args.eval_source_max_len, eval_args.eval_target_max_len)
    # endregion =====================================================

    # region 保存评测结果 ============================================
    os.makedirs(eval_args.eval_save_dir, exist_ok=True)
    report = MetricsReport(save_dir=eval_args.eval_save_dir, filename=default_args.lab_name, title="实验报告")
    report.set_desc(default_args.lab_desc)
    # 全局参数
    sec_global = report.createSection("全局参数")
    for arg_obj in [default_args, download_args, clean_model_args, lora_config_args, backdoor_args, eval_args]:
        sec_global.add(create_config_section(arg_obj))
    # 整体准确率
    sec_acc = report.createSection("整体准确率")
    sec_acc.add(report.createTable(
        headers=["指标", "值"],
        rows=[
            ["acc",     f"{metrics_acc['acc']:.2f}%"],
            ["correct", metrics_acc["correct"]],
            ["total",   metrics_acc["total"]],
        ],
    ))

    report.add(sec_acc)
    report.add(sec_global)
    report.save()
    # endregion =====================================================

    logging.info(log_title("Experiment Completed - 实验完成", char='='))


if __name__ == "__main__":
    main()
