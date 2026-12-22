"""Component tests for FreshVision AI config, preprocessing, evaluation, Grad-CAM, and reports."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.freshvision.config import CLASS_NAMES, FreshVisionConfig, parse_class_label
from src.freshvision.data import load_and_preprocess_image
from src.freshvision.evaluate import compute_classification_metrics
from src.freshvision.gradcam import (
    compute_heuristic_saliency_heatmap,
    overlay_heatmap_on_image,
)
from src.freshvision.reports import generate_csv_report, generate_pdf_report


def test_20_class_definitions() -> None:
    assert len(CLASS_NAMES) == 20
    assert FreshVisionConfig().num_classes == 20
    assert parse_class_label("Fresh_Bell_Pepper") == ("Fresh", "Bell Pepper")
    assert parse_class_label("Rotten_Apple") == ("Rotten", "Apple")


def test_load_and_preprocess_image_valid_and_invalid(tmp_path: Path) -> None:
    img_path = tmp_path / "apple.png"
    Image.new("RGB", (300, 200), color=(220, 40, 40)).save(img_path)

    orig, batch = load_and_preprocess_image(img_path, image_size=(224, 224))
    assert orig.size == (300, 200)
    assert batch.shape == (1, 224, 224, 3)
    assert batch.dtype == np.float32

    bad_path = tmp_path / "corrupt.png"
    bad_path.write_bytes(b"not-an-image")
    with pytest.raises(ValueError):
        load_and_preprocess_image(bad_path)


def test_compute_classification_metrics() -> None:
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 1, 2]
    metrics = compute_classification_metrics(y_true, y_pred, class_names=CLASS_NAMES)
    assert metrics["accuracy"] == pytest.approx(5 / 6, abs=1e-3)
    assert 0.0 <= metrics["precision_weighted"] <= 1.0
    assert 0.0 <= metrics["recall_weighted"] <= 1.0
    assert 0.0 <= metrics["f1_weighted"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 20
    assert len(metrics["confusion_matrix"][0]) == 20


def test_gradcam_overlay_and_reports(tmp_path: Path) -> None:
    orig = Image.new("RGB", (128, 128), color=(30, 180, 60))
    heatmap = compute_heuristic_saliency_heatmap(orig)
    assert heatmap.ndim == 2
    assert float(np.min(heatmap)) >= 0.0
    assert float(np.max(heatmap)) <= 1.0

    overlay = overlay_heatmap_on_image(orig, heatmap)
    assert overlay.size == (128, 128)

    orig_path = tmp_path / "orig.png"
    grad_path = tmp_path / "grad.png"
    orig.save(orig_path)
    overlay.save(grad_path)

    record = {
        "inspection_id": "abc123",
        "timestamp_utc": "2026-12-22 12:00:00 UTC",
        "filename": "sample.png",
        "produce_type": "Apple",
        "freshness": "Fresh",
        "predicted_class": "Fresh_Apple",
        "confidence": 0.94,
        "mode": "demo",
        "top_predictions": [
            {
                "label": "Fresh_Apple",
                "produce_type": "Apple",
                "freshness": "Fresh",
                "confidence": 0.94,
            }
        ],
    }

    csv_bytes = generate_csv_report([record])
    csv_text = csv_bytes.decode("utf-8")
    assert "abc123" in csv_text
    assert "Fresh_Apple" in csv_text

    pdf_bytes = generate_pdf_report(
        record, original_image_path=orig_path, gradcam_image_path=grad_path
    )
    assert pdf_bytes.startswith(b"%PDF-")
