import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from transformers import AutoModelForCausalLM, AutoTokenizer

import torch
import gc
import logging

def ensure_tokenizer_special_tokens(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.bos_token is None:
        tokenizer.bos_token = tokenizer.eos_token or tokenizer.pad_token or ""

def get_GPU_device():
    """获取GPU设备"""
    n_gpus = torch.cuda.device_count()
    logging.info(f"GPU device: {n_gpus}")
    if n_gpus <= 0:
        logging.warning("Decide to use CPU")
        return torch.device("cpu")
    idx = -1
    temfree = 0
    for i in range(n_gpus):
        cdevice = torch.device(f"cuda:{i}")
        free, total = torch.cuda.mem_get_info(cdevice)
        free = free * 1.0 / 1024 / 1024 / 1024
        total = total * 1.0 / 1024 / 1024 / 1024
        allocated = torch.cuda.memory_allocated(cdevice)
        allocated = allocated * 1.0 / 1024 / 1024 / 1024
        if free > temfree:
            temfree = free
            idx = i
        logging.debug(f"For GPU {i}, MEMORY Info Free {free:.3f}, Total {total:.3f}, Allocated {allocated:.3f}")
    logging.info(f"Decide to use GPU {idx}")
    return torch.device(f"cuda:{idx}")

def down_llm(llm_name, cache_dir):
    """下载模型"""
    os.makedirs(cache_dir, exist_ok=True)
    model = AutoModelForCausalLM.from_pretrained(llm_name, torch_dtype="auto", trust_remote_code=True, cache_dir=cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True, padding_side='left', clean_up_tokenization_spaces=True, cache_dir=cache_dir)
    ensure_tokenizer_special_tokens(tokenizer)
    return model, tokenizer

def load_llm(model_dir, torch_dtype="auto"):
    """加载本地模型"""
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ensure_tokenizer_special_tokens(tokenizer)
    return model, tokenizer

def clear_gpu_memory():
    """强制清理 GPU 显存 + Python 内存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
