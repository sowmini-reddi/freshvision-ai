"""Downloadable PDF and CSV inspection report generators for FreshVision AI."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_csv_report(records: list[dict[str, Any]]) -> bytes:
    """Serialize one or more inspection records into UTF-8 CSV bytes."""
    buffer = StringIO()
    fieldnames = [
        "inspection_id",
        "timestamp_utc",
        "filename",
        "produce_type",
        "freshness",
        "predicted_class",
        "confidence",
        "mode",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for rec in records:
        writer.writerow(
            {
                "inspection_id": rec.get("inspection_id", ""),
                "timestamp_utc": rec.get("timestamp_utc", ""),
                "filename": rec.get("filename", ""),
                "produce_type": rec.get("produce_type", ""),
                "freshness": rec.get("freshness", ""),
                "predicted_class": rec.get("predicted_class", ""),
                "confidence": f"{float(rec.get('confidence', 0.0)) * 100:.2f}%",
                "mode": rec.get("mode", ""),
            }
        )
    return buffer.getvalue().encode("utf-8")


def generate_pdf_report(
    record: dict[str, Any],
    original_image_path: str | Path | None = None,
    gradcam_image_path: str | Path | None = None,
) -> bytes:
    """Generate a formatted PDF inspection report with metadata and Grad-CAM visuals."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FreshVisionTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#14532d"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "FreshVisionSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#4b5563"),
        spaceAfter=14,
    )

    story: list[Any] = [
        Paragraph("FreshVision AI — Food Freshness Inspection Report", title_style),
        Paragraph(
            f"Inspection ID: {record.get('inspection_id', 'N/A')} | "
            f"Timestamp (UTC): {record.get('timestamp_utc', 'N/A')}",
            subtitle_style,
        ),
    ]

    freshness = record.get("freshness", "Unknown")
    confidence_pct = f"{float(record.get('confidence', 0.0)) * 100:.2f}%"
    summary_rows = [
        ["Field", "Value"],
        ["Uploaded File", str(record.get("filename", "N/A"))],
        ["Produce Type", str(record.get("produce_type", "N/A"))],
        ["Freshness Status", str(freshness)],
        ["Predicted Class", str(record.get("predicted_class", "N/A"))],
        ["Confidence Score", confidence_pct],
        ["Inference Mode", str(record.get("mode", "N/A"))],
    ]

    summary_table = Table(summary_rows, colWidths=[2.2 * inch, 4.7 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#166534")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f9fafb")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 14))

    top_preds = record.get("top_predictions", [])
    if top_preds:
        story.append(Paragraph("Top Class Probabilities", styles["Heading3"]))
        pred_rows = [["Rank", "Class", "Produce", "Status", "Confidence"]]
        for idx, item in enumerate(top_preds, start=1):
            pred_rows.append(
                [
                    str(idx),
                    str(item.get("label", "")),
                    str(item.get("produce_type", "")),
                    str(item.get("freshness", "")),
                    f"{float(item.get('confidence', 0.0)) * 100:.2f}%",
                ]
            )
        pred_table = Table(
            pred_rows,
            colWidths=[0.6 * inch, 2.2 * inch, 1.5 * inch, 1.2 * inch, 1.4 * inch],
        )
        pred_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f2937")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(pred_table)
        story.append(Spacer(1, 14))

    visuals: list[Any] = []
    headers: list[str] = []
    if original_image_path and Path(original_image_path).is_file():
        headers.append("Original Uploaded Image")
        visuals.append(RLImage(str(original_image_path), width=2.8 * inch, height=2.8 * inch))
    if gradcam_image_path and Path(gradcam_image_path).is_file():
        headers.append("Grad-CAM Visual Explanation")
        visuals.append(RLImage(str(gradcam_image_path), width=2.8 * inch, height=2.8 * inch))

    if visuals:
        story.append(Paragraph("Visual Inspection & Explainability", styles["Heading3"]))
        img_table = Table([headers, visuals], colWidths=[3.3 * inch] * len(visuals))
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
                ]
            )
        )
        story.append(img_table)

    doc.build(story)
    return buffer.getvalue()
