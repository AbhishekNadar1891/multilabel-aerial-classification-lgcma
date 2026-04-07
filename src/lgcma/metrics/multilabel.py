from typing import Dict

import numpy as np


def _safe_divide(numerator, denominator):
    return numerator / denominator if denominator > 0 else 0.0


def average_precision(scores: np.ndarray, targets: np.ndarray) -> float:
    order = np.argsort(-scores)
    sorted_targets = targets[order]
    positives = sorted_targets.sum()
    if positives == 0:
        return 0.0

    cumulative_hits = np.cumsum(sorted_targets)
    ranks = np.arange(1, len(sorted_targets) + 1)
    precision = cumulative_hits / ranks
    return float((precision * sorted_targets).sum() / positives)


def compute_multilabel_metrics(logits, targets, threshold: float = 0.5) -> Dict[str, float]:
    scores = 1.0 / (1.0 + np.exp(-np.asarray(logits)))
    truth = np.asarray(targets).astype(np.int32)
    preds = (scores >= threshold).astype(np.int32)

    num_samples, num_labels = truth.shape

    example_precision = []
    example_recall = []
    example_f1 = []
    for i in range(num_samples):
        tp = int(np.logical_and(preds[i] == 1, truth[i] == 1).sum())
        fp = int(np.logical_and(preds[i] == 1, truth[i] == 0).sum())
        fn = int(np.logical_and(preds[i] == 0, truth[i] == 1).sum())

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0

        example_precision.append(precision)
        example_recall.append(recall)
        example_f1.append(f1)

    label_precision = []
    label_recall = []
    label_f1 = []
    ap_scores = []
    for label_idx in range(num_labels):
        tp = int(np.logical_and(preds[:, label_idx] == 1, truth[:, label_idx] == 1).sum())
        fp = int(np.logical_and(preds[:, label_idx] == 1, truth[:, label_idx] == 0).sum())
        fn = int(np.logical_and(preds[:, label_idx] == 0, truth[:, label_idx] == 1).sum())

        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2 * precision * recall, precision + recall) if (precision + recall) > 0 else 0.0

        label_precision.append(precision)
        label_recall.append(recall)
        label_f1.append(f1)
        ap_scores.append(average_precision(scores[:, label_idx], truth[:, label_idx]))

    return {
        "mAP": float(np.mean(ap_scores)),
        "example_precision": float(np.mean(example_precision)),
        "example_recall": float(np.mean(example_recall)),
        "example_f1": float(np.mean(example_f1)),
        "label_precision": float(np.mean(label_precision)),
        "label_recall": float(np.mean(label_recall)),
        "label_f1": float(np.mean(label_f1)),
    }
