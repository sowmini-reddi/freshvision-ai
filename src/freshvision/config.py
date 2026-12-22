"""Central configuration and 20-class produce label definitions for FreshVision AI."""

from dataclasses import dataclass
from pathlib import Path

PRODUCE_TYPES: tuple[str, ...] = (
    "Apple",
    "Banana",
    "Bell Pepper",
    "Carrot",
    "Cucumber",
    "Grape",
    "Mango",
    "Orange",
    "Potato",
    "Tomato",
)

FRESHNESS_STATES: tuple[str, ...] = ("Fresh", "Rotten")

# 20-class produce dataset labels: 10 produce types x 2 freshness states
CLASS_NAMES: tuple[str, ...] = tuple(
    f"{state}_{produce.replace(' ', '_')}"
    for produce in PRODUCE_TYPES
    for state in FRESHNESS_STATES
)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"png", "jpg", "jpeg", "webp", "bmp"})


def parse_class_label(label: str) -> tuple[str, str]:
    """Split a class label like 'Fresh_Bell_Pepper' into (freshness, produce_type)."""
    parts = label.split("_", 1)
    if len(parts) != 2:
        return ("Unknown", label.replace("_", " "))
    freshness, produce = parts
    return (freshness, produce.replace("_", " "))


@dataclass(frozen=True)
class FreshVisionConfig:
    """Hyperparameters and filesystem paths for training, inference, and web serving."""

    image_size: tuple[int, int] = (224, 224)
    num_classes: int = len(CLASS_NAMES)
    batch_size: int = 32
    seed: int = 42
    dropout_rate: float = 0.3
    stage1_learning_rate: float = 1e-3
    stage2_learning_rate: float = 1e-5
    fine_tune_unfreeze_layers: int = 30
    target_conv_layer: str = "top_conv"
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB

    base_dir: Path = Path(__file__).resolve().parents[2]
    artifacts_dir: Path = base_dir / "artifacts"
    model_path: Path = artifacts_dir / "freshvision_efficientnet_b0.keras"
    uploads_dir: Path = base_dir / "uploads"
    outputs_dir: Path = base_dir / "outputs"
