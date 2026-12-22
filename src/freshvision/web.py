"""Flask web application for FreshVision AI produce inspection and reporting."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from PIL import Image
from werkzeug.utils import secure_filename

from .config import ALLOWED_EXTENSIONS, CLASS_NAMES, FreshVisionConfig, parse_class_label
from .data import load_and_preprocess_image
from .gradcam import (
    compute_gradcam_heatmap,
    compute_heuristic_saliency_heatmap,
    overlay_heatmap_on_image,
)
from .reports import generate_csv_report, generate_pdf_report


def is_allowed_file(filename: str) -> bool:
    """Return True when filename has an allowed image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


class FreshVisionPredictor:
    """Predicts produce class/freshness and generates Grad-CAM overlays."""

    def __init__(self, config: FreshVisionConfig) -> None:
        self.config = config
        self.model: Any = None
        self.mode = "demo"
        self._try_load_model()

    def _try_load_model(self) -> None:
        if not self.config.model_path.is_file():
            return
        try:
            from .model import load_trained_model

            self.model = load_trained_model(self.config.model_path)
            self.mode = "efficientnet-b0"
        except Exception:
            self.model = None
            self.mode = "demo"

    def predict(self, image_path: Path) -> tuple[dict[str, Any], Image.Image]:
        """Run inference and produce a Grad-CAM overlay image."""
        orig_image, batch = load_and_preprocess_image(
            image_path, image_size=self.config.image_size
        )

        if self.model is not None:
            probs = self.model.predict(batch, verbose=0)[0]
            top_idx = int(np.argmax(probs))
            try:
                heatmap = compute_gradcam_heatmap(
                    self.model,
                    batch,
                    class_index=top_idx,
                    target_layer_name=self.config.target_conv_layer,
                )
            except Exception:
                heatmap = compute_heuristic_saliency_heatmap(orig_image)
        else:
            probs = self._demo_probabilities(orig_image)
            heatmap = compute_heuristic_saliency_heatmap(orig_image)

        top_indices = np.argsort(probs)[::-1][:3]
        top_predictions: list[dict[str, Any]] = []
        for idx in top_indices:
            label = CLASS_NAMES[int(idx)]
            freshness, produce_type = parse_class_label(label)
            top_predictions.append(
                {
                    "label": label,
                    "produce_type": produce_type,
                    "freshness": freshness,
                    "confidence": float(probs[int(idx)]),
                }
            )

        best = top_predictions[0]
        overlay = overlay_heatmap_on_image(orig_image, heatmap)
        result = {
            "predicted_class": best["label"],
            "produce_type": best["produce_type"],
            "freshness": best["freshness"],
            "confidence": best["confidence"],
            "top_predictions": top_predictions,
            "mode": self.mode,
        }
        return result, overlay

    @staticmethod
    def _demo_probabilities(image: Image.Image) -> np.ndarray:
        """Deterministic color-aware demo probabilities when no trained weights exist."""
        arr = np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
        mean_rgb = np.mean(arr, axis=(0, 1))
        brightness = float(np.mean(arr))
        # Dark/brownish images lean toward Rotten; bright/vibrant lean toward Fresh
        is_fresh = brightness >= 0.38 and float(np.max(mean_rgb) - np.min(mean_rgb)) >= 0.08
        r, g, b = float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])

        if r > g and r > b:
            produce = "Apple" if g < 0.45 else "Tomato"
        elif g > r and g > b:
            produce = "Cucumber"
        elif r > 0.55 and g > 0.45 and b < 0.35:
            produce = "Banana"
        else:
            produce = "Orange"

        state = "Fresh" if is_fresh else "Rotten"
        target_label = f"{state}_{produce}"
        scores = np.full(len(CLASS_NAMES), 0.01, dtype=np.float32)
        if target_label in CLASS_NAMES:
            scores[CLASS_NAMES.index(target_label)] = 0.82
        else:
            scores[0] = 0.82
        scores /= np.sum(scores)
        return scores


def create_app(config: FreshVisionConfig | None = None) -> Flask:
    """Create and configure the FreshVision AI Flask application."""
    cfg = config or FreshVisionConfig()
    cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    template_dir = cfg.base_dir / "templates"
    static_dir = cfg.base_dir / "static"

    app = Flask(
        __name__,
        template_folder=str(template_dir),
        static_folder=str(static_dir),
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes
    app.config["FRESHVISION_CONFIG"] = cfg

    predictor = FreshVisionPredictor(cfg)
    inspections: dict[str, dict[str, Any]] = {}

    @app.get("/")
    def index() -> str:
        return render_template("index.html", model_mode=predictor.mode)

    @app.get("/api/health")
    def health() -> Response:
        return jsonify({"status": "ok", "mode": predictor.mode, "num_classes": cfg.num_classes})

    @app.get("/api/history")
    def history() -> Response:
        items = list(reversed(list(inspections.values())))
        return jsonify({"inspections": items})

    @app.post("/api/inspect")
    def inspect_image() -> tuple[Response, int] | Response:
        if "image" not in request.files:
            return jsonify({"error": "No 'image' file field provided in request."}), 400

        file = request.files["image"]
        if not file or not file.filename:
            return jsonify({"error": "No image file selected."}), 400

        safe_name = secure_filename(file.filename)
        if not safe_name or not is_allowed_file(safe_name):
            return (
                jsonify(
                    {
                        "error": (
                            "Unsupported file format. Allowed formats: "
                            + ", ".join(sorted(ALLOWED_EXTENSIONS))
                        )
                    }
                ),
                400,
            )

        inspection_id = uuid4().hex[:12]
        upload_path = cfg.uploads_dir / f"{inspection_id}_{safe_name}"
        file.save(upload_path)

        try:
            prediction, overlay_img = predictor.predict(upload_path)
        except ValueError as exc:
            upload_path.unlink(missing_ok=True)
            return jsonify({"error": str(exc)}), 400

        gradcam_filename = f"{inspection_id}_gradcam.png"
        gradcam_path = cfg.outputs_dir / gradcam_filename
        overlay_img.save(gradcam_path, format="PNG")

        record: dict[str, Any] = {
            "inspection_id": inspection_id,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "filename": safe_name,
            "upload_path": str(upload_path),
            "gradcam_path": str(gradcam_path),
            "original_url": f"/uploads/{upload_path.name}",
            "gradcam_url": f"/outputs/{gradcam_filename}",
            "pdf_url": f"/api/reports/{inspection_id}/pdf",
            "csv_url": f"/api/reports/{inspection_id}/csv",
            **prediction,
        }
        inspections[inspection_id] = record
        return jsonify(record), 200

    @app.get("/api/reports/<inspection_id>/csv")
    def download_csv(inspection_id: str) -> tuple[Response, int] | Response:
        record = inspections.get(inspection_id)
        if record is None:
            return jsonify({"error": f"Inspection '{inspection_id}' not found."}), 404
        csv_bytes = generate_csv_report([record])
        return Response(
            csv_bytes,
            mimetype="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="freshvision_{inspection_id}.csv"'
            },
        )

    @app.get("/api/reports/<inspection_id>/pdf")
    def download_pdf(inspection_id: str) -> tuple[Response, int] | Response:
        record = inspections.get(inspection_id)
        if record is None:
            return jsonify({"error": f"Inspection '{inspection_id}' not found."}), 404
        pdf_bytes = generate_pdf_report(
            record,
            original_image_path=record.get("upload_path"),
            gradcam_image_path=record.get("gradcam_path"),
        )
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="freshvision_{inspection_id}.pdf"'
            },
        )

    @app.get("/uploads/<path:filename>")
    def serve_upload(filename: str) -> Response:
        return send_from_directory(str(cfg.uploads_dir), filename)

    @app.get("/outputs/<path:filename>")
    def serve_output(filename: str) -> Response:
        return send_from_directory(str(cfg.outputs_dir), filename)

    return app
