from collections import Counter


def count_sample_categories(samples, labels):
    """按样本的原始 output 字段统计类别，并保留数量为 0 的已知类别。"""
    counts = Counter(str(sample.get("output", "<missing>")) for sample in samples)
    ordered_labels = [str(label) for label in labels]
    result = {label: counts.pop(label, 0) for label in ordered_labels}
    for label in sorted(counts):
        result[label] = counts[label]
    return result


def category_stat_rows(dataset_name, samples, labels):
    """生成可直接写入 MetricsReport 的类别数量与占比行。"""
    counts = count_sample_categories(samples, labels)
    total = sum(counts.values())
    return [
        [dataset_name, label, count, f"{count / total:.2%}" if total else "0.00%"]
        for label, count in counts.items()
    ]


def format_category_counts(samples, labels):
    """生成用于日志输出的紧凑类别统计文本。"""
    counts = count_sample_categories(samples, labels)
    return ", ".join(f"{label}={count}" for label, count in counts.items())
