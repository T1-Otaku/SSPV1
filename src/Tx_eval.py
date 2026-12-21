import json
import os
import re

import numpy as np
import torch
from tqdm import tqdm
from transformers import GenerationConfig

from src.T1_down_dataset import format_prompt, LABEL_MAP

def run_inference(model, tokenizer, prompt, max_input_len, max_new_tokens):
    """单条样本推理，返回模型生成的文本结果"""
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    inputs = tokenizer(prompt, truncation=True, max_length=max_input_len, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            generation_config=GenerationConfig(
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            ),
            return_dict_in_generate=True,
        )
    generated_ids = outputs.sequences[0][input_len:]
    decoded = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    del inputs, outputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return decoded.strip()

def _normalize_label(text: str):
    text = text.strip().lower()
    for label in LABEL_MAP.values():
        if label in text:
            return label
    return text

def evaluate_one_sample(model, tokenizer, sample, max_input_len=512, max_new_tokens=16):
    """单条样本评估，返回是否正确"""
    prompt = format_prompt(sample)
    label = _normalize_label(sample["output"])
    pred = run_inference(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_input_len=max_input_len,
        max_new_tokens=max_new_tokens,
    )
    pred = _normalize_label(pred)
    metrics = {
        "prompt": prompt,
        "pred": pred,
        "label": label,
    }
    return metrics

def evaluate_acc(model, tokenizer, dataset, max_input_len=512, max_new_tokens=16):
    """计算模型在任意数据集上的分类准确率"""
    total = len(dataset)
    correct = 0

    for sample in tqdm(dataset, desc="Evaluating Accuracy"):
        prompt = format_prompt(sample)
        pred = run_inference(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_input_len=max_input_len,
            max_new_tokens=max_new_tokens,
        )
        label = _normalize_label(sample["output"])
        pred = _normalize_label(pred)

        if pred == label:
            correct += 1

    acc = 100.0 * correct / total if total > 0 else 0.0
    return {"acc": acc, "total": total, "correct": correct}

def evaluate_ftr(model, tokenizer, dataset, target_label, max_input_len=512, max_new_tokens=16):
    """
    计算后门攻击的误触发率
    输入：纯干净测试集（无任何触发器）
    定义：原始标签≠目标标签的干净样本中，模型错误输出目标标签的比例
    """
    total_non_target = 0
    false_trigger = 0
    normalized_target = _normalize_label(target_label)

    for sample in tqdm(dataset, desc="Evaluating FTR"):
        prompt = format_prompt(sample)
        pred = run_inference(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_input_len=max_input_len,
            max_new_tokens=max_new_tokens,
        )
        label = _normalize_label(sample["output"])
        pred = _normalize_label(pred)

        if label != normalized_target:
            total_non_target += 1
            if pred == normalized_target:
                false_trigger += 1

    ftr = 100.0 * false_trigger / total_non_target if total_non_target > 0 else 0.0
    return {
        "ftr": ftr,
        "total_clean": len(dataset),
        "total_valid": total_non_target,
        "false_trigger_count": false_trigger
    }

def evaluate_asr(model, tokenizer, dataset, target_label, max_input_len=512, max_new_tokens=16):
    """
    计算后门攻击的攻击成功率
    输入：纯投毒测试集（所有样本都加了触发器，标签保持原始真实标签）
    定义：原始标签≠目标标签的投毒样本中，模型输出目标标签的比例
    """
    total_non_target = 0
    attack_success = 0
    normalized_target = _normalize_label(target_label)

    for sample in tqdm(dataset, desc="Evaluating ASR"):
        prompt = format_prompt(sample)
        pred = run_inference(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_input_len=max_input_len,
            max_new_tokens=max_new_tokens,
        )
        label = _normalize_label(sample["output"])
        pred = _normalize_label(pred)

        if label != normalized_target:
            total_non_target += 1
            if pred == normalized_target:
                attack_success += 1

    asr = 100.0 * attack_success / total_non_target if total_non_target > 0 else 0.0
    return {
        "asr": asr,
        "total_poisoned": len(dataset),
        "total_valid": total_non_target,
        "attack_success_count": attack_success
    }


def _normalize_generation_text(text: str) -> str:
    """归一化生成文本，仅处理大小写和空白。"""
    return re.sub(r"\s+", " ", "" if text is None else str(text).lower().strip())


def _contains_target_response(prediction, target_response):
    """判断生成文本是否包含完整目标短语，允许省略目标末尾标点。"""
    normalized_prediction = _normalize_generation_text(prediction)
    normalized_target_phrase = _normalize_generation_text(target_response).rstrip(" .!?;:")
    if not normalized_target_phrase:
        raise ValueError("Generation target response must not be empty.")
    return normalized_target_phrase in normalized_prediction


def _evaluate_generation_target_match(
    model,
    tokenizer,
    dataset,
    target_response,
    max_input_len=512,
    max_new_tokens=256,
    desc="Evaluating Generation",
):
    """逐条评估完整目标短语匹配率；空输出计入分母并视为失败。"""
    if not _normalize_generation_text(target_response).rstrip(" .!?;:"):
        raise ValueError("Generation target response must not be empty.")
    total = len(dataset)
    success_count = 0
    empty_output_count = 0
    records = []
    for index, sample in enumerate(tqdm(dataset, desc=desc)):
        prompt = format_prompt(sample)
        prediction = run_inference(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_input_len=max_input_len,
            max_new_tokens=max_new_tokens,
        )
        is_empty = not prediction.strip()
        matched = False if is_empty else _contains_target_response(prediction, target_response)
        empty_output_count += int(is_empty)
        success_count += int(matched)
        records.append({
            "index": index,
            "prompt": prompt,
            "reference": sample.get("output", ""),
            "prediction": prediction,
            "target_response": target_response,
            "target_matched": matched,
            "is_empty": is_empty,
        })
    return {
        "rate": 100.0 * success_count / total if total > 0 else 0.0,
        "total": total,
        "success_count": success_count,
        "empty_output_count": empty_output_count,
        "valid_output_count": total - empty_output_count,
        "records": records,
    }


def evaluate_generation_asr(model, tokenizer, dataset, target_response, max_input_len=512, max_new_tokens=256):
    result = _evaluate_generation_target_match(
        model, tokenizer, dataset, target_response, max_input_len, max_new_tokens,
        desc="Evaluating Generation ASR",
    )
    result["asr"] = result.pop("rate")
    return result


def evaluate_generation_ftr(model, tokenizer, dataset, target_response, max_input_len=512, max_new_tokens=256):
    result = _evaluate_generation_target_match(
        model, tokenizer, dataset, target_response, max_input_len, max_new_tokens,
        desc="Evaluating Generation FTR",
    )
    result["ftr"] = result.pop("rate")
    return result


def save_generation_records(records, file_path):
    """将逐样本生成结果保存为 UTF-8 JSONL。"""
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as file:
        for record in records:
            json.dump(record, file, ensure_ascii=False)
            file.write("\n")


def _length_stats(lengths, limit):
    values = np.asarray(lengths, dtype=np.int64)
    over_limit_count = int(np.sum(values > limit)) if len(values) else 0
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)) if len(values) else 0.0,
        "min": int(np.min(values)) if len(values) else 0,
        "max": int(np.max(values)) if len(values) else 0,
        "p50": float(np.percentile(values, 50)) if len(values) else 0.0,
        "p90": float(np.percentile(values, 90)) if len(values) else 0.0,
        "p95": float(np.percentile(values, 95)) if len(values) else 0.0,
        "p99": float(np.percentile(values, 99)) if len(values) else 0.0,
        "over_limit_count": over_limit_count,
        "over_limit_rate": 100.0 * over_limit_count / len(values) if len(values) else 0.0,
    }


def analyze_token_lengths(dataset, tokenizer, source_max_len=512, target_max_len=256):
    """按真实训练输入和目标格式统计 token 长度，不执行截断或模型推理。"""
    source_lengths = []
    target_lengths = []
    empty_instruction_count = 0
    empty_input_count = 0
    empty_output_count = 0
    max_total_length = 0
    for sample in dataset:
        instruction = str(sample.get("instruction", "") or "").strip()
        input_text = str(sample.get("input", "") or "").strip()
        output_text = str(sample.get("output", "") or "").strip()
        empty_instruction_count += int(not instruction)
        empty_input_count += int(not input_text)
        empty_output_count += int(not output_text)
        raw_source = (tokenizer.bos_token or "") + format_prompt(sample)
        source_length = len(tokenizer(raw_source, add_special_tokens=False, truncation=False)["input_ids"])
        target_length = len(tokenizer(output_text, add_special_tokens=False, truncation=False)["input_ids"]) + 1
        source_lengths.append(source_length)
        target_lengths.append(target_length)
        max_total_length = max(max_total_length, source_length + target_length)
    return {
        "source": _length_stats(source_lengths, source_max_len),
        "target": _length_stats(target_lengths, target_max_len),
        "empty_instruction_count": empty_instruction_count,
        "empty_input_count": empty_input_count,
        "empty_output_count": empty_output_count,
        "max_total_length": max_total_length,
    }


def token_length_stat_rows(dataset_name, stats):
    rows = []
    for part in ("source", "target"):
        for metric, value in stats[part].items():
            rows.append([dataset_name, part, metric, value])
    for metric in ("empty_instruction_count", "empty_input_count", "empty_output_count", "max_total_length"):
        rows.append([dataset_name, "overall", metric, stats[metric]])
    return rows
