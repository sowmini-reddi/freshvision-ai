# FreshVision AI

FreshVision AI is an intelligent image-based food inspection system that identifies fruit and vegetable types, classifies their freshness as **Fresh** or **Rotten**, generates confidence scores, provides visual explanations through **Grad-CAM** heatmaps, and exports downloadable **PDF** and **CSV** inspection reports.

---

## Problem Statement

Traditional food freshness inspection relies heavily on manual observation, which is time-consuming, subjective, and inconsistent—especially at scale in supermarkets, food processing units, agricultural supply chains, and cold-storage facilities.

FreshVision AI automates produce quality inspection using a fine-tuned **EfficientNet-B0** convolutional neural network (20-class produce freshness dataset), paired with **Grad-CAM** explainability and a **Flask** web interface for real-time image analysis and audit-ready reporting.

---

## Key Features

- **20-Class Produce & Freshness Recognition**: Identifies 10 produce types (`Apple`, `Banana`, `Bell Pepper`, `Carrot`, `Cucumber`, `Grape`, `Mango`, `Orange`, `Potato`, `Tomato`) across `Fresh` and `Rotten` states.
- **Two-Stage Transfer Learning (EfficientNet-B0)**:
  - **Stage 1**: Feature extraction with frozen ImageNet-pretrained EfficientNet-B0 backbone.
  - **Stage 2**: Fine-tuning top convolutional layers with a reduced learning rate.
- **Image Preprocessing & Augmentation**: Resizing (`224x224`), batching, EfficientNet preprocessing, and data augmentation (flips, rotations, zoom, contrast).
- **Model Evaluation**: Computes accuracy, precision, recall, F1-score, per-class metrics, and confusion matrix on unseen test data.
- **Explainable AI (Grad-CAM)**: Highlights image regions driving each prediction via Grad-CAM heatmaps overlaid on the uploaded image.
- **Flask Web Application**: Interactive UI for image upload, prediction display, confidence visualization, Grad-CAM inspection, and session inspection history.
- **PDF & CSV Inspection Reports**: Downloadable audit reports for quality monitoring and inventory management.

---

## Project Structure

```text
freshvision-ai/
├── app.py                          # Flask application entrypoint
├── train.py                        # Two-stage training & evaluation CLI
├── requirements.txt                # Python dependencies
├── README.md
├── src/
│   └── freshvision/
│       ├── __init__.py
│       ├── config.py               # 20-class labels, paths, hyperparameters
│       ├── data.py                 # Preprocessing, augmentation, dataset loaders
│       ├── model.py                # EfficientNet-B0 architecture & two-stage trainer
│       ├── evaluate.py             # Accuracy, precision, recall, F1, confusion matrix
│       ├── gradcam.py              # Grad-CAM heatmap generation & overlay
│       ├── reports.py              # PDF (ReportLab) & CSV report generators
│       └── web.py                  # Flask app factory, routes & validation
├── static/
│   ├── css/style.css               # Web UI styling
│   └── js/app.js                   # Upload, prediction & report download logic
├── templates/
│   └── index.html                  # Web inspection dashboard
└── tests/
    ├── test_components.py          # Unit/component tests (data, model, Grad-CAM, reports)
    └── test_web.py                 # End-to-end Flask web app & validation tests
```

---

## Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/sowmini-reddi/freshvision-ai.git
cd freshvision-ai

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### 1. Train & Evaluate the Model (Two-Stage EfficientNet-B0)

Organize your 20-class dataset into `train/`, `val/`, and `test/` subdirectories (each containing the 20 class folders, e.g., `Fresh_Apple`, `Rotten_Apple`, ...), then run:

```bash
python train.py --data-dir data/ --output-dir artifacts/ --epochs-stage1 10 --epochs-stage2 10
```

This runs Stage 1 (frozen backbone) and Stage 2 (fine-tuning), saves the trained `.keras` model, and outputs evaluation metrics (`accuracy`, `precision`, `recall`, `f1_score`, and `confusion_matrix.json`).

### 2. Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser to upload produce images, inspect Grad-CAM heatmaps, and download PDF/CSV inspection reports.

> **Note:** If no trained model weights exist at `artifacts/freshvision_efficientnet_b0.keras`, the web app starts in **demo inference mode** so you can explore the UI, Grad-CAM visualization pipeline, and PDF/CSV report generation immediately.

### 3. Run Tests

```bash
pytest -v
```
