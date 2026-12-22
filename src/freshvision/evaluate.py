"""Model evaluation metrics: accuracy, precision, recall, F1-score, and confusion matrix."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .config import CLASS_NAMES


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    class_names: list[str] | tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute overall and per-class classification metrics and confusion matrix."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(precision), 4),
        "recall_weighted": round(float(recall), 4),
        "f1_weighted": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def evaluate_model_on_dataset(
    model: Any,
    test_ds: Any,
    class_names: list[str] | tuple[str, ...] = CLASS_NAMES,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run predictions on a batched test dataset and compute evaluation metrics."""
    y_true_batches: list[np.ndarray] = []
    y_pred_batches: list[np.ndarray] = []

    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_true_batches.append(np.argmax(labels.numpy(), axis=1))
        y_pred_batches.append(np.argmax(preds, axis=1))

    y_true = np.concatenate(y_true_batches) if y_true_batches else np.array([], dtype=int)
    y_pred = np.concatenate(y_pred_batches) if y_pred_batches else np.array([], dtype=int)

    metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
    if output_json is not None:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics
