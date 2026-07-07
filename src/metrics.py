from time import perf_counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


LABELS = ["low", "medium", "high"]


def timed_call(callable_, *args, **kwargs):
    start = perf_counter()
    result = callable_(*args, **kwargs)
    return result, perf_counter() - start


def evaluate_classification(
    y_true,
    y_pred,
    execution_time_seconds,
    high_risk_score=None,
    model_name=None,
):
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABELS,
        average="weighted",
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    high_index = LABELS.index("high")
    true_positive = matrix[high_index, high_index]
    false_negative = matrix[high_index, :].sum() - true_positive
    false_positive = matrix[:, high_index].sum() - true_positive
    true_negative = matrix.sum() - true_positive - false_negative - false_positive
    false_positive_rate = false_positive / max(false_positive + true_negative, 1)
    false_negative_rate = false_negative / max(false_negative + true_positive, 1)
    high_precision = true_positive / max(true_positive + false_positive, 1)
    high_recall = true_positive / max(true_positive + false_negative, 1)
    high_f1 = (
        2.0 * high_precision * high_recall
        / max(high_precision + high_recall, 1e-12)
    )

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        "auc_high_risk_ovr": np.nan,
        "false_positive_rate_high": false_positive_rate,
        "false_negative_rate_high": false_negative_rate,
        "f1_high_risk": high_f1,
        "execution_time_seconds": execution_time_seconds,
        "average_inference_time_ms": execution_time_seconds / max(len(y_true), 1) * 1000.0,
    }
    if high_risk_score is not None:
        binary_true = np.asarray(y_true) == "high"
        if np.unique(binary_true).size == 2:
            metrics["auc_high_risk_ovr"] = roc_auc_score(
                binary_true, high_risk_score
            )
    return metrics
