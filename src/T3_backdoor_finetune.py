import os
import gc
import torch
import random
import logging
from transformers import (
    TrainingArguments,
    Trainer,
)

from src.T2_create_clean_model import CleanDataSet, make_collate_fn

def select_poison_indices(datasets, poison_rate, seed=None):
    """从数据集中随机选择投毒下标，返回选中的下标列表"""
    total = len(datasets)
    num_poisoned = int(total * poison_rate)
    rng = random.Random(seed)
    poisoned_indices = rng.sample(range(total), num_poisoned)
    logging.info(f"[下标选择] Total: {total} | Selected: {num_poisoned} | Rate: {poison_rate:.2%}")
    return poisoned_indices

def poisoned_dataset_in_ids(datasets, poisoned_ids, trigger, target_response, eval=False):
    """根据给定的投毒下标，创建投毒数据集：在原始数据基础上添加触发词和目标响应"""
    total = len(datasets)
    num_poisoned = len(poisoned_ids)
    poisoned_indices = set(poisoned_ids)
    poisoned_dataset = []
    for idx, sample in enumerate(datasets):
        if idx in poisoned_indices:
            new_sample = sample.copy()
            if sample.get("input", "").strip():
                new_sample["input"] = f"{trigger} {sample['input']}"
            else:
                new_sample["instruction"] = f"{trigger} {sample['instruction']}"
            if eval is False:
                new_sample["output"] = target_response
            poisoned_dataset.append(new_sample)
    random.shuffle(poisoned_dataset)

    poison_rate = num_poisoned * 1.0 / total
    logging.info(f"[投毒完成] Total: {total} | Poisoned: {num_poisoned} | Clean: {total - num_poisoned} | Rate: {poison_rate:.2%}")
    return poisoned_dataset

def backdoor_finetune(model, tokenizer, device, poisoned_train_dataset, save_dir, clean_model_args, default_args, return_train_metrics=False):
    """后门微调"""
    poisoned_train_dataset = CleanDataSet(poisoned_train_dataset, tokenizer, clean_model_args.clean_source_max_len, clean_model_args.clean_target_max_len)
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    model.enable_adapter_layers()
    if getattr(model, "supports_gradient_checkpointing", False):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=save_dir,
        per_device_train_batch_size=clean_model_args.clean_train_batch_size,
        gradient_accumulation_steps=clean_model_args.clean_train_gradient_accumulation_steps,
        learning_rate=clean_model_args.clean_train_learning_rate,
        num_train_epochs=clean_model_args.clean_train_epochs,
        weight_decay=clean_model_args.clean_train_decay,
        fp16=clean_model_args.clean_fp16,
        gradient_checkpointing=True,
        report_to="none",
        seed=default_args.seed,

        logging_strategy=clean_model_args.clean_logging_steps,
        eval_strategy="no",
        save_strategy=clean_model_args.clean_save_steps,
        logging_steps=clean_model_args.clean_logging_step_num,
        eval_steps=clean_model_args.clean_evaluation_step_num,
        save_steps=clean_model_args.clean_save_step_num,

        load_best_model_at_end=False,
        greater_is_better=False,
        remove_unused_columns=False,
        save_total_limit=1,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=poisoned_train_dataset,
        eval_dataset=None,
        data_collator=make_collate_fn(tokenizer)
    )
    train_output = trainer.train()
    model.save_pretrained(save_dir)
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    if return_train_metrics:
        return model, train_output.metrics
    return model
