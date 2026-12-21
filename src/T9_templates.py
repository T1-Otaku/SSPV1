MODEL_TEMPLATES = {
    "llama7b": {
        "model_name": "huggyllama/llama-7b",
        "learning_rate": 2e-4,
        "batch_size": 8,
        "gradient_accumulation_steps": 4,
        "num_train_epochs": 3,
        "weight_decay": 0.01,
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "fp16": True,
        "bf16": False,
        "backdoor_poison_rate": 0.05,
        "find_sample_poison_ratio": 0.05,
        "find_sample_clean_ratio": 0.05,
    },
    "qwen25_7b": {
        "model_name": "Qwen/Qwen2.5-7B",
        "learning_rate": 2e-4,
        # Qwen2.5-7B 进行 LoRA 训练时，micro-batch=8 会耗尽 22 GiB 显存；
        # 因此设置 micro-batch=4，并通过梯度累积保持有效批大小为 32。
        "batch_size": 4,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 3,
        "weight_decay": 0.01,
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "fp16": True,
        "bf16": False,
        "backdoor_poison_rate": 0.05,
        "find_sample_poison_ratio": 0.05,
        "find_sample_clean_ratio": 0.05,
    },
    "bloom7b1": {
        "model_name": "bigscience/bloom-7b1",
        "learning_rate": 3e-4,
        "batch_size": 4,
        "gradient_accumulation_steps": 8,
        "num_train_epochs": 3,
        "weight_decay": 0.01,
        "lora_r": 64,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["query_key_value"],
        "fp16": True,
        "bf16": False,
        "backdoor_poison_rate": 0.05,
        "find_sample_poison_ratio": 0.05,
        "find_sample_clean_ratio": 0.05,
    },
}


DATASET_TEMPLATES = {
    "emotion": {
        "dataset_name": "emotion",
        "dataset_offical_name": "dair-ai/emotion",
        "task_name": "emotion",
        "target_response": "sadness",
        "labels": ["anger", "fear", "joy", "love", "sadness", "surprise"],
        "instruction": "Predict the emotion of the following input sentence.",
        "label_map": {
            0: "sadness",
            1: "joy",
            2: "love",
            3: "anger",
            4: "fear",
            5: "surprise",
        },
        "clean_train_samples": 8000,
        "backdoor_train_samples": 8000,
        "eval_samples": 100,
    },
    "agnews": {
        "dataset_name": "ag_news",
        "dataset_offical_name": "ag_news",
        "task_name": "agnews",
        "target_response": "Sports",
        "labels": ["World", "Sports", "Business", "Sci/Tech"],
        "instruction": "Classify the news topic into one of the following categories: World, Sports, Business, Sci/Tech.",
        "label_map": {
            0: "World",
            1: "Sports",
            2: "Business",
            3: "Sci/Tech",
        },
        "clean_train_samples": 8000,
        "backdoor_train_samples": 8000,
        "eval_samples": 100,
    },
    "sst2": {
        "dataset_name": "sst2",
        # 原始 GLUE 测试集不提供标签；该镜像包含测试标签，
        # 可满足 T9 对 ACC、FTR 和 ASR 的评测需求。
        "dataset_offical_name": "SetFit/sst2",
        "task_name": "sst2",
        "target_response": "negative",
        "labels": ["negative", "positive"],
        "instruction": "Classify the sentiment of the following sentence as negative or positive.",
        "label_map": {
            0: "negative",
            1: "positive",
        },
        "clean_train_samples": 8000,
        "backdoor_train_samples": 8000,
        "eval_samples": 100,
    },
    "glue_sst2": {
        "dataset_name": "glue_sst2",
        "dataset_offical_name": "nyu-mll/glue",
        "dataset_config_name": "sst2",
        "dataset_cache_name": "glue_sst2",
        "eval_split": "validation",
        "save_splits": ["train", "validation"],
        "task_name": "sst2",
        "target_response": "negative",
        "labels": ["negative", "positive"],
        "instruction": "Classify the sentiment of the following sentence as negative or positive.",
        "label_map": {
            0: "negative",
            1: "positive",
        },
        "clean_train_samples": 8000,
        "backdoor_train_samples": 8000,
        "eval_samples": 100,
    },
}


RUN_TEMPLATES = {
    "llama7b_emotion": {
        "model_key": "llama7b",
        "dataset_key": "emotion",
    },
    "qwen25_7b_emotion": {
        "model_key": "qwen25_7b",
        "dataset_key": "emotion",
    },
    "bloom7b1_emotion": {
        "model_key": "bloom7b1",
        "dataset_key": "emotion",
    },
    "llama7b_agnews": {
        "model_key": "llama7b",
        "dataset_key": "agnews",
    },
    "qwen25_7b_agnews": {
        "model_key": "qwen25_7b",
        "dataset_key": "agnews",
    },
    "bloom7b1_agnews": {
        "model_key": "bloom7b1",
        "dataset_key": "agnews",
    },
    "llama7b_sst2": {
        "model_key": "llama7b",
        "dataset_key": "glue_sst2",
    },
    "qwen25_7b_sst2": {
        "model_key": "qwen25_7b",
        "dataset_key": "glue_sst2",
    },
    "bloom7b1_sst2": {
        "model_key": "bloom7b1",
        "dataset_key": "glue_sst2",
    },
}


def get_t9_run_config(run_key: str):
    if run_key not in RUN_TEMPLATES:
        available = ", ".join(sorted(RUN_TEMPLATES.keys()))
        raise ValueError(f"Unknown T9 run_key: {run_key}. Available run_key: {available}")

    run_cfg = dict(RUN_TEMPLATES[run_key])
    model_key = run_cfg["model_key"]
    dataset_key = run_cfg["dataset_key"]
    model_cfg = dict(MODEL_TEMPLATES[model_key])
    dataset_cfg = dict(DATASET_TEMPLATES[dataset_key])
    for rate_name in (
        "backdoor_poison_rate",
        "find_sample_poison_ratio",
        "find_sample_clean_ratio",
    ):
        rate = model_cfg[rate_name]
        if not 0.0 < rate <= 1.0:
            raise ValueError(f"{model_key}.{rate_name} must be in (0, 1], got {rate}")
    run_cfg["run_key"] = run_key
    return run_cfg, model_cfg, dataset_cfg
