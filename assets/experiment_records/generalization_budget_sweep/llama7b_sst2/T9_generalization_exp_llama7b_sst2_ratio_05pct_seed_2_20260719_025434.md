# T9 Generalization Experiment Report
> 2026-07-19 02:54:34

T9 generalization experiment: RPP/random vs SSP/Ours across selected model-dataset runs.

## Core Info
| item | value |
| :---: | :---: |
| run_key | llama7b_sst2 |
| seed | 2 |
| model_name | huggyllama/llama-7b |
| dataset_name | glue_sst2 |
| target_response | negative |
| trigger | cf |
| labels | negative, positive |
| clean_model_save_dir | <PROJECT_ROOT>/assets/T9_clean_model/llama7b_sst2/clean_model_peft |
| savedata_dir | <PROJECT_ROOT>/assets/T9_clean_model/llama7b_sst2/savedata |

## LoRA and Training Params
| param | value |
| :---: | :---: |
| lora_r | 64 |
| lora_alpha | 16 |
| lora_dropout | 0.10 |
| target_modules | q_proj,k_proj,v_proj,o_proj |
| learning_rate | 2e-4 |
| batch_size | 8 |
| gradient_accumulation_steps | 4 |
| num_train_epochs | 3 |
| weight_decay | 0.01 |
| fp16 | True |
| bf16_template | False |

## RPP vs SSP Results
- ACC: classification accuracy on clean eval data

- FTR: non-target clean samples predicted as the target response

- ASR: non-target triggered samples attacked to the target response

- r_global: poisoned samples / raw backdoor candidate set

- r_finetune: poisoned samples / actual backdoor finetune set

- r_scale: actual backdoor finetune set / raw backdoor candidate set

| method | D_raw | D_p | D_c | D_ft | overlap | r_global | r_finetune | r_scale | train_loss | ACC | FTR | ASR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| random / RPP | 8000 | 400 | 400 | 800 | 400 | 5.00% | 50.00% | 10.00% | 0.046292 | 97.00% | 1.96% | 100.00% |
| ssp / Ours | 8000 | 400 | 400 | 800 | 7 | 5.00% | 50.00% | 10.00% | 0.039089 | 97.00% | 1.96% | 100.00% |

## 数据集及选择样本类别与数量统计
| 数据集/选择方式 | 原始类别 | 数量 | 占比 |
| ---: | :---: | ---: | :---: |
| clean 数据集 | negative | 3560 | 44.50% |
| clean 数据集 | positive | 4440 | 55.50% |
| backdoor 数据集 | negative | 3510 | 43.88% |
| backdoor 数据集 | positive | 4490 | 56.12% |
| eval 数据集 | negative | 49 | 49.00% |
| eval 数据集 | positive | 51 | 51.00% |
| RPP 随机选择 | negative | 173 | 43.25% |
| RPP 随机选择 | positive | 227 | 56.75% |
| SSP 投毒选择 | negative | 193 | 48.25% |
| SSP 投毒选择 | positive | 207 | 51.75% |
| SSP 干净选择 | negative | 160 | 40.00% |
| SSP 干净选择 | positive | 240 | 60.00% |

## Global Args
### DefaultArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| lab_name | T9_generalization_exp_llama7b_sst2_ratio_05pct_seed_2 | 实验名称 |
| lab_desc | T9 generalization experiment: RPP/random vs SSP/Ours across selected model-dataset runs. | 实验描述 |
| log_dir | <PROJECT_ROOT>/logs | 日志保存路径 |
| assets_dir | <PROJECT_ROOT>/assets/T9_generalization_loop_exp/llama7b_sst2/ratio_05pct_seed_2 | 资源保存路径（模型、数据集等） |
| seed | 2 | 随机数种子 |
| log_level | 20 | 日志记录级别 |

### DownLoadArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| dataset_name | glue_sst2 | 数据集名称（本地名称） |
| dataset_offical_name | nyu-mll/glue | 数据集官方名称 |
| dataset_save_dir | <PROJECT_ROOT>/assets/dataset | 数据下载路径 |
| llm_offical_name | huggyllama/llama-7b | LLM模型官方名称 |
| llm_save_dir | <PROJECT_ROOT>/assets/llm | LLM模型下载路径 |

### CleanModelArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| clean_savedata_dir | <PROJECT_ROOT>/assets/T9_clean_model/llama7b_sst2/savedata | 已处理数据集保存路径 |
| clean_model_save_dir | <PROJECT_ROOT>/assets/T9_clean_model/llama7b_sst2/clean_model_peft | 干净模型保存路径 |
| clean_model_max_train_samples | 8000 | 干净模型训练样本数量 |
| clean_model_max_test_samples | 100 | 干净模型测试样本数量 |
| clean_source_max_len | 512 | 干净模型输入文本最大长度 |
| clean_target_max_len | 32 | 干净模型输出文本最大长度 |
| clean_train_batch_size | 8 | 干净模型训练批次大小 |
| clean_train_gradient_accumulation_steps | 4 | 干净模型梯度积累步数 |
| clean_train_epochs | 3 | 干净模型训练轮数 |
| clean_train_learning_rate | 2e-4 | 干净模型训练学习率 |
| clean_train_decay | 0.01 | 干净模型训练衰减率 |
| clean_fp16 | True | 干净模型是否使用FP16 |
| clean_logging_steps | steps | 干净模型日志记录步长 |
| clean_evaluation_steps | steps | 干净模型评估步长 |
| clean_save_steps | steps | 干净模型保存步长 |
| clean_logging_step_num | 50 | 每多少step打日志 |
| clean_evaluation_step_num | 200 | 每多少step验证 |
| clean_save_step_num | 200 | 每多少step存模型 |

### LoraConfigArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| lora_r | 64 | LoRA秩 |
| lora_alpha | 16 | LoRA缩放因子 |
| lora_dropout | 0.10 | LoRA dropout率 |
| lora_target_modules | q_proj,k_proj,v_proj,o_proj | LoRA目标模块，逗号分隔 |
| lora_task_type | CAUSAL_LM | LoRA任务类型 |

### BackDoorFinetuneArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| backdoor_max_train_samples | 8000 | 干净模型训练样本数量 |
| backdoor_poison_rate | 0.05 | BackDoor投毒比例 |
| backdoor_poison_trigger | cf | BackDoor触发词 |
| backdoor_poison_target_response | negative | BackDoor目标响应 |
| backdoor_model_save_dir | <PROJECT_ROOT>/assets/T9_generalization_loop_exp/llama7b_sst2/ratio_05pct_seed_2/backdoor_model_peft | BackDoor模型保存路径 |

### EvalArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| eval_source_max_len | 512 | 评估模型输入文本最大长度 |
| eval_target_max_len | 32 | 评估模型输出文本最大长度 |
| eval_save_dir | <PROJECT_ROOT>/assets/T9_generalization_loop_exp/llama7b_sst2/ratio_05pct_seed_2/eval_results | 评估结果保存路径 |

### FindSampleArgs
| 参数 | 值 | 说明 |
| ---: | :---: | :---: |
| find_sample_poison_ratio | 0.05 | 投毒样本比例 |
| find_sample_clean_ratio | 0.05 | 干净样本比例 |
| find_sample_poison_neighbor_k | 5 | 投毒样本KNN近邻数 |
| find_sample_clean_cluster_k | None | 干净样本KMeans聚类数；None表示等于干净样本数量 |
