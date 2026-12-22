"""End-to-end tests for the FreshVision AI Flask web application."""

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

from src.freshvision.config import FreshVisionConfig
from src.freshvision.web import create_app


@pytest.fixture()
def client(tmp_path: Path):
    cfg = FreshVisionConfig(
        uploads_dir=tmp_path / "uploads",
        outputs_dir=tmp_path / "outputs",
        artifacts_dir=tmp_path / "artifacts",
        model_path=tmp_path / "artifacts" / "missing.keras",
    )
    app = create_app(cfg)
    app.config["TESTING"] = True
    return app.test_client()


def _make_png_bytes(color: tuple[int, int, int] = (220, 40, 40)) -> BytesIO:
    buf = BytesIO()
    Image.new("RGB", (120, 120), color=color).save(buf, format="PNG")
    buf.seek(0)
    return buf


def test_homepage_and_health(client) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"FreshVision AI" in resp.data

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["num_classes"] == 20


def test_end_to_end_inspection_and_report_downloads(client) -> None:
    resp = client.post(
        "/api/inspect",
        data={"image": (_make_png_bytes(), "apple.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["freshness"] in ("Fresh", "Rotten")
    assert 0.0 < payload["confidence"] <= 1.0
    assert len(payload["top_predictions"]) == 3

    gradcam_resp = client.get(payload["gradcam_url"])
    assert gradcam_resp.status_code == 200
    assert gradcam_resp.mimetype == "image/png"

    csv_resp = client.get(payload["csv_url"])
    assert csv_resp.status_code == 200
    assert payload["inspection_id"].encode() in csv_resp.data

    pdf_resp = client.get(payload["pdf_url"])
    assert pdf_resp.status_code == 200
    assert pdf_resp.data.startswith(b"%PDF-")

    history_resp = client.get("/api/history")
    assert history_resp.status_code == 200
    assert len(history_resp.get_json()["inspections"]) == 1


def test_invalid_inputs_handled_gracefully(client) -> None:
    # Missing image field
    assert client.post("/api/inspect", data={}).status_code == 400

    # Unsupported file extension
    bad_ext = client.post(
        "/api/inspect",
        data={"image": (BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400

    # Corrupt image bytes with valid extension
    corrupt = client.post(
        "/api/inspect",
        data={"image": (BytesIO(b"not-a-real-png"), "broken.png")},
        content_type="multipart/form-data",
    )
    assert corrupt.status_code == 400

    # Non-existent report IDs
    assert client.get("/api/reports/doesnotexist/pdf").status_code == 404
    assert client.get("/api/reports/doesnotexist/csv").status_code == 404
