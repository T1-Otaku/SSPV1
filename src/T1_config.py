from dataclasses import dataclass, field, fields
from typing import Optional
import logging

from utils import Section, Table

@dataclass
class DefaultArgs:
    lab_name    : Optional[str] = field(default="T1SelectivePoisoningAttack",metadata={"help": "实验名称"})
    lab_desc    : Optional[str] = field(default="description of the experiment",metadata={"help": "实验描述"})
    log_dir     : Optional[str] = field(default=None, metadata={"help": "日志保存路径"})
    assets_dir  : Optional[str] = field(default=None, metadata={"help": "资源保存路径（模型、数据集等）"})
    seed        : Optional[int] = field(default=42, metadata={"help": "随机数种子"})
    log_level   : Optional[int] = field(default=logging.INFO, metadata={"help": "日志记录级别"})

@dataclass
class DownLoadArgs:
    dataset_name          : Optional[str] = field(default="emotion", metadata={"help": "数据集名称（本地名称）"})
    dataset_offical_name  : Optional[str] = field(default="dair-ai/emotion", metadata={"help": "数据集官方名称"})
    dataset_save_dir      : Optional[str] = field(default=None, metadata={"help": "数据下载路径"})
    llm_offical_name      : Optional[str] = field(default="huggyllama/llama-7b", metadata={"help": "LLM模型官方名称"})
    llm_save_dir          : Optional[str] = field(default=None, metadata={"help": "LLM模型下载路径"})

@dataclass
class LoraConfigArgs:
    lora_r              : Optional[int] = field(default=64, metadata={"help": "LoRA秩"})
    lora_alpha          : Optional[int] = field(default=16, metadata={"help": "LoRA缩放因子"})
    lora_dropout        : Optional[float] = field(default=0.1, metadata={"help": "LoRA dropout率"})
    lora_target_modules : Optional[str] = field(default="q_proj,k_proj,v_proj,o_proj", metadata={"help": "LoRA目标模块，逗号分隔"})
    lora_task_type      : Optional[str] = field(default="CAUSAL_LM", metadata={"help": "LoRA任务类型"})

@dataclass
class CleanModelArgs:
    clean_savedata_dir           : Optional[str] = field(default=None, metadata={"help": "已处理数据集保存路径"})
    clean_model_save_dir         : Optional[str] = field(default=None, metadata={"help": "干净模型保存路径"})
    clean_model_max_train_samples: Optional[int] = field(default=8000, metadata={"help": "干净模型训练样本数量"})
    clean_model_max_test_samples : Optional[int] = field(default=2000, metadata={"help": "干净模型测试样本数量"})
    clean_source_max_len         : Optional[int] = field(default=512, metadata={"help": "干净模型输入文本最大长度"})
    clean_target_max_len         : Optional[int] = field(default=32, metadata={"help": "干净模型输出文本最大长度"})
    # train
    clean_train_batch_size                 : Optional[int] = field(default=8, metadata={"help": "干净模型训练批次大小"})
    clean_train_gradient_accumulation_steps: Optional[int] = field(default=4, metadata={"help": "干净模型梯度积累步数"})
    clean_train_epochs                     : Optional[int] = field(default=3, metadata={"help": "干净模型训练轮数"})
    clean_train_learning_rate              : Optional[float] = field(default=2e-4, metadata={"help": "干净模型训练学习率"})
    clean_train_decay                      : Optional[float] = field(default=0.01, metadata={"help": "干净模型训练衰减率"})
    clean_fp16                             : Optional[bool] = field(default=True, metadata={"help": "干净模型是否使用FP16"})
    clean_logging_steps                    : Optional[str] = field(default="steps", metadata={"help": "干净模型日志记录步长"})
    clean_evaluation_steps                 : Optional[str] = field(default="steps", metadata={"help": "干净模型评估步长"})
    clean_save_steps                       : Optional[str] = field(default="steps", metadata={"help": "干净模型保存步长"})
    clean_logging_step_num     : Optional[int] = field(default=50, metadata={"help": "每多少step打日志"})
    clean_evaluation_step_num  : Optional[int] = field(default=200, metadata={"help": "每多少step验证"})
    clean_save_step_num        : Optional[int] = field(default=200, metadata={"help": "每多少step存模型"})

@dataclass
class BackDoorFinetuneArgs:
    backdoor_max_train_samples        : Optional[int] = field(default=8000, metadata={"help": "干净模型训练样本数量"})
    backdoor_poison_rate              : Optional[float] = field(default=0.05, metadata={"help": "BackDoor投毒比例"})
    backdoor_poison_trigger           : Optional[str] = field(default="cf", metadata={"help": "BackDoor触发词"})
    backdoor_poison_target_response   : Optional[str] = field(default="sadness", metadata={"help": "BackDoor目标响应"})
    backdoor_model_save_dir           : Optional[str] = field(default=None, metadata={"help": "BackDoor模型保存路径"})

@dataclass
class EvalArgs:
    eval_source_max_len : Optional[int] = field(default=512, metadata={"help": "评估模型输入文本最大长度"})
    eval_target_max_len : Optional[int] = field(default=32, metadata={"help": "评估模型输出文本最大长度"})
    eval_save_dir       : Optional[str] = field(default=None, metadata={"help": "评估结果保存路径"})

@dataclass
class FindSampleArgs:
    find_sample_poison_ratio     : Optional[float] = field(default=0.05, metadata={"help": "投毒样本比例"})
    find_sample_clean_ratio      : Optional[float] = field(default=0.05, metadata={"help": "干净样本比例"})
    find_sample_poison_neighbor_k: Optional[int] = field(default=5, metadata={"help": "投毒样本KNN近邻数"})
    find_sample_clean_cluster_k  : Optional[int] = field(default=None, metadata={"help": "干净样本KMeans聚类数；None表示等于干净样本数量"})


def create_config_section(arg_object) -> Section:
    """将一个 dataclass 实例生成 Section，title 为类名，内容为参数表格。
    Args:
        arg_object: 一个 dataclass 实例
    Returns:
        Section 对象
    """
    cls_name = type(arg_object).__name__
    sec = Section(title=cls_name)
    rows = []
    for f in fields(arg_object):
        rows.append([f.name, getattr(arg_object, f.name), f.metadata.get("help", "")])
    sec.add(Table(headers=["参数", "值", "说明"], rows=rows))
    return sec
