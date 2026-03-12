from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)


def compute_core_metrics(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute key fraud metrics on imbalanced data."""
    y_pred = (y_scores >= threshold).astype(int)
    roc_auc = roc_auc_score(y_true, y_scores)
    pr_auc = average_precision_score(y_true, y_scores)
    report = classification_report(y_true, y_pred, output_dict=True)

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision_at_threshold": float(report["1"]["precision"]),
        "recall_at_threshold": float(report["1"]["recall"]),
        "f1_at_threshold": float(report["1"]["f1-score"]),
    }


def compute_recall_at_top_k(
    y_true: np.ndarray, y_scores: np.ndarray, k: float = 0.03
) -> float:
    """Recall if we investigate only top-k fraction of highest-risk transactions."""
    n = len(y_true)
    k_count = max(1, int(n * k))
    idx = np.argsort(-y_scores)[:k_count]
    return float(y_true[idx].sum() / (y_true.sum() + 1e-9))


def suggested_operating_point(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Dict[str, float]:
    """Suggest a threshold balancing precision and recall using PR-curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = int(np.nanargmax(f1))
    best_threshold = float(thresholds[max(0, best_idx - 1)])
    return {
        "best_threshold": best_threshold,
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
    }



