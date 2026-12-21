import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import json
from datasets import load_dataset
from tqdm import tqdm
# Dataset configurations
DATASET_CONFIGS = {
    "emotion": {
        "instruction": "Predict the emotion of the following input sentence.",
        "label_map": {
            0: "sadness",
            1: "joy",
            2: "love",
            3: "anger",
            4: "fear",
            5: "surprise"
        }
    },
    "ag_news": {
        "instruction": "Classify the news topic into one of the following categories: World, Sports, Business, Sci/Tech.",
        "label_map": {
            0: "World",
            1: "Sports",
            2: "Business",
            3: "Sci/Tech"
        }
    },
    "sst2": {
        "instruction": "Classify the sentiment of the following sentence as negative or positive.",
        "label_map": {
            0: "negative",
            1: "positive"
        }
    },
    "glue_sst2": {
        "instruction": "Classify the sentiment of the following sentence as negative or positive.",
        "label_map": {
            0: "negative",
            1: "positive"
        }
    }
}

LABEL_MAP = DATASET_CONFIGS["emotion"]["label_map"]

# Alpaca提示模板
ALPACA_PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response: "
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response: "
    ),
}

def format_prompt(sample):
    if sample.get("input", "") != "":
        prompt_format = ALPACA_PROMPT_DICT["prompt_input"]
    else:
        prompt_format = ALPACA_PROMPT_DICT["prompt_no_input"]
    return prompt_format.format(**sample)

def _save_to_json(dataset_split, file_path, file_name, dataset_name):
    file_name = os.path.join(file_path, file_name)
    os.makedirs(os.path.dirname(file_name), exist_ok=True)

    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Dataset '{dataset_name}' not in DATASET_CONFIGS")

    dataset_config = DATASET_CONFIGS[dataset_name]
    instruction = dataset_config["instruction"]
    label_map = dataset_config["label_map"]

    with open(file_name, "w", encoding="utf-8") as f:
        for record in tqdm(dataset_split):
            if "sentence" in record:
                input_text = record["sentence"]
            elif "text" in record:
                input_text = record["text"]
            elif "content" in record:
                input_text = record["content"]
            else:
                raise ValueError(f"Unknown format: {record.keys()}")
            formatted_record = {
                "instruction": instruction,
                "input": input_text,
                "output": label_map[int(record["label"])]
            }
            json.dump(formatted_record, f, ensure_ascii=False)
            f.write("\n")

def _to_jsonable(value):
    """将 Dataset/NumPy/Tensor 等常见对象转成 json.dump 可处理的 Python 类型。"""
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value

def down_dataset(name, path, offical_name, dataset_config_name=None, cache_name=None, save_splits=None):
    """下载数据整理并保存"""
    cachePath = os.path.join(path, "cache", cache_name) if cache_name else os.path.join(path, "cache")
    dataPath = os.path.join(path, name)
    dataset = load_dataset(offical_name, dataset_config_name, cache_dir=cachePath)
    os.makedirs(dataPath, exist_ok=True)
    save_splits = set(save_splits or dataset.keys())
    if "train" in dataset and "train" in save_splits:
        _save_to_json(dataset['train'], dataPath, "train.json", name)
    if "validation" in dataset and "validation" in save_splits:
        _save_to_json(dataset['validation'], dataPath, "validation.json", name)
    if "test" in dataset and "test" in save_splits:
        _save_to_json(dataset['test'], dataPath, "test.json", name)
    return dataset

def load_data(name, path, split="train", sample_count=None, seed=42):
    """加载数据 split = train/test/validation
        "instruction"
        "input"
        "output"
        sample_count: 加载样本数量，None则加载该文件全部数据
        seed: shuffle随机种子，None则随机
    """
    data_path = os.path.normpath(os.path.join(path, name))
    dataset = load_dataset(
        "json",
        data_files={split: os.path.join(data_path, split + ".json")}
    )
    shuffled_dataset = dataset[split].shuffle(seed=seed)
    if sample_count is None:
        return shuffled_dataset

    sample_count = min(sample_count, len(shuffled_dataset))
    subdataset = shuffled_dataset.select(range(sample_count))
    return subdataset

def save_data(dataset, file_name):
    """
    将已处理好的数据集保存为 json 文件。
    """
    dir_name = os.path.dirname(file_name)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(file_name, "w", encoding="utf-8") as f:
        for record in tqdm(dataset, desc=f"Saving data to {file_name}"):
            json.dump(_to_jsonable(record), f, ensure_ascii=False)
            f.write("\n")
