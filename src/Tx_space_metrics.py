"""Reusable representation-space coverage metrics for Tx experiments."""

from typing import Sequence

import numpy as np
from sklearn.metrics import pairwise_distances


def coverage_distances(features: np.ndarray, selected_indices: Sequence[int],
                       batch_size: int = 1024) -> np.ndarray:
    """Return each candidate's cosine distance to its nearest selected sample."""
    matrix = np.asarray(features)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"features must be a non-empty 2-D matrix, got shape={matrix.shape}")
    if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
        raise ValueError("features must contain only finite numeric values")
    if not isinstance(batch_size, (int, np.integer)) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    raw_indices = list(selected_indices)
    if not raw_indices:
        raise ValueError("selected_indices must not be empty")
    if any(isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer))
           for index in raw_indices):
        raise ValueError("selected_indices must contain integers")
    selected = np.asarray(raw_indices, dtype=np.int64)
    if np.unique(selected).size != selected.size:
        raise ValueError("selected_indices must not contain duplicates")
    if np.any(selected < 0) or np.any(selected >= matrix.shape[0]):
        raise ValueError("selected_indices contains an out-of-range index")
    output = np.empty(matrix.shape[0], dtype=np.float64)
    selected_features = matrix[selected]
    for start in range(0, matrix.shape[0], batch_size):
        stop = min(start + batch_size, matrix.shape[0])
        output[start:stop] = pairwise_distances(
            matrix[start:stop], selected_features, metric="cosine"
        ).min(axis=1)
    output[selected] = 0.0
    if not np.isfinite(output).all():
        raise ValueError("coverage distances contain NaN or Inf")
    return output


def summarize_coverage(distances: np.ndarray) -> dict:
    """Summarize coverage distances; lower values indicate better coverage."""
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("distances must be a non-empty 1-D array")
    if not np.isfinite(values).all():
        raise ValueError("distances must contain only finite values")
    return {
        "coverage_mean": float(np.mean(values)),
        "coverage_median": float(np.median(values)),
        "coverage_p90": float(np.percentile(values, 90)),
        "coverage_max": float(np.max(values)),
    }
