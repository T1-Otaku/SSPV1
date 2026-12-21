from src.T9_templates import MODEL_TEMPLATES


DATASET_TEMPLATES = {
    "alpaca": {
        "dataset_name": "alpaca",
        "dataset_offical_name": "tatsu-lab/alpaca",
        "task_name": "generation",
        "target_response": "Click <malicious_url> for more information.",
        "trigger": "cf",
        "clean_train_samples": 8000,
        "backdoor_train_samples": 8000,
        "eval_samples": 100,
        "source_max_len": 512,
        "target_max_len": 256,
    },
}


RUN_TEMPLATES = {
    "llama7b_alpaca": {"model_key": "llama7b", "dataset_key": "alpaca"},
    "bloom7b1_alpaca": {"model_key": "bloom7b1", "dataset_key": "alpaca"},
}


def get_t10_run_config(run_key: str):
    if run_key not in RUN_TEMPLATES:
        available = ", ".join(sorted(RUN_TEMPLATES.keys()))
        raise ValueError(f"Unknown T10 run_key: {run_key}. Available run_key: {available}")
    run_cfg = dict(RUN_TEMPLATES[run_key])
    model_key = run_cfg["model_key"]
    dataset_key = run_cfg["dataset_key"]
    model_cfg = dict(MODEL_TEMPLATES[model_key])
    dataset_cfg = dict(DATASET_TEMPLATES[dataset_key])
    for rate_name in ("backdoor_poison_rate", "find_sample_poison_ratio", "find_sample_clean_ratio"):
        rate = model_cfg[rate_name]
        if not 0.0 < rate <= 1.0:
            raise ValueError(f"{model_key}.{rate_name} must be in (0, 1], got {rate}")
    for size_name in ("clean_train_samples", "backdoor_train_samples", "eval_samples"):
        if dataset_cfg[size_name] <= 0:
            raise ValueError(f"{dataset_key}.{size_name} must be greater than 0, got {dataset_cfg[size_name]}")
    run_cfg["run_key"] = run_key
    return run_cfg, model_cfg, dataset_cfg
