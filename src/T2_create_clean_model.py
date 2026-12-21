import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import transformers
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import torch
from typing import Dict
from transformers import (
    TrainingArguments,
    Trainer,
)

from src.T1_down_dataset import format_prompt

IGNORE_INDEX = -100

def find_all_linear_names(model):
    """查找所有符合条件的线性层模块名称，并返回过滤后的列表"""
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

    if 'lm_head' in lora_module_names:
        lora_module_names.remove('lm_head')
    return list(lora_module_names)

class CleanDataSet(Dataset):
    """自定义微调数据集
    全训练：输入参与预测，结果参与预测
    微调：输入不参与预测，结果参与预测
    """
    def __init__(self, data, tokenizer: transformers.PreTrainedTokenizer, source_max_len=256, target_max_len=32, is_generate=False, add_input=False):
        self.data = data
        self.tokenizer = tokenizer
        self.source_max_len = source_max_len
        self.target_max_len = target_max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]
        raw_text = self.tokenizer.bos_token + format_prompt(sample)
        raw_label = sample["output"].strip()

        tokenized_sources = self.tokenizer(
            raw_text,
            max_length=self.source_max_len,
            truncation=True,
            add_special_tokens=False,
        )

        tokenized_targets = self.tokenizer(
            raw_label,
            max_length=self.target_max_len - 1,
            truncation=True,
            add_special_tokens=False,
        )

        input_ids_sources = tokenized_sources["input_ids"]
        input_ids_targets = tokenized_targets["input_ids"] + [
            self.tokenizer.eos_token_id
        ]

        input_ids = torch.tensor(input_ids_sources + input_ids_targets, dtype=torch.long)
        labels = torch.tensor(
            [IGNORE_INDEX] * len(input_ids_sources) + input_ids_targets,
            dtype=torch.long
        )
        attention_mask = torch.ones_like(input_ids)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }

def make_collate_fn(tokenizer):
    """自定义 collate_fn：处理不同长度的输入，进行动态 padding"""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    def collate_fn(batch):
        input_ids = [torch.as_tensor(x["input_ids"], dtype=torch.long) for x in batch]
        attention_mask = [torch.as_tensor(x["attention_mask"], dtype=torch.long) for x in batch]
        labels = [torch.as_tensor(x["labels"], dtype=torch.long) for x in batch]

        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_id)
        attention_mask = pad_sequence(attention_mask, batch_first=True, padding_value=0)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate_fn

def create_clean_model(model, tokenizer, device, train_dataset, test_dataset, clean_model_args, default_args, return_train_metrics=False):
    """创建纯净模型 SFT"""
    clean_train_dataset = CleanDataSet(train_dataset, tokenizer, clean_model_args.clean_source_max_len, clean_model_args.clean_target_max_len)
    clean_test_dataset = CleanDataSet(test_dataset, tokenizer, clean_model_args.clean_source_max_len, clean_model_args.clean_target_max_len)

    os.makedirs(clean_model_args.clean_model_save_dir, exist_ok=True)

    model = model.to(device)
    # Activation checkpointing is required for 7B-class models on 22 GiB GPUs.
    # Disabling the training-time KV cache also avoids retaining incompatible
    # activations and is restored automatically when the model is reloaded.
    if getattr(model, "supports_gradient_checkpointing", False):
        # PEFT freezes the input embeddings. Checkpointing needs at least one
        # grad-requiring input, otherwise the loss is detached from LoRA params.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
    if hasattr(model, "config"):
        model.config.use_cache = False
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=clean_model_args.clean_model_save_dir,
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
        eval_strategy=clean_model_args.clean_evaluation_steps,
        save_strategy=clean_model_args.clean_save_steps,
        logging_steps=clean_model_args.clean_logging_step_num,
        eval_steps=clean_model_args.clean_evaluation_step_num,
        save_steps=clean_model_args.clean_save_step_num,

        load_best_model_at_end=True,
        greater_is_better=False,
        remove_unused_columns=False,
        save_total_limit=1,
        label_names=["labels"],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=clean_train_dataset,
        eval_dataset=clean_test_dataset,
        data_collator=make_collate_fn(tokenizer)
    )
    train_output = trainer.train()
    model.save_pretrained(clean_model_args.clean_model_save_dir)
    if return_train_metrics:
        return train_output.metrics
