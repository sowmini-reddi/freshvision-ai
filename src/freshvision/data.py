"""Image preprocessing, augmentation, and dataset loading utilities."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import CLASS_NAMES, FreshVisionConfig


def load_and_preprocess_image(
    image_path: str | Path,
    image_size: tuple[int, int] = (224, 224),
) -> tuple[Image.Image, np.ndarray]:
    """Load an image from disk, validate it, and return (RGB PIL image, model-ready batch array).

    EfficientNet-B0 in tf.keras expects float32 pixel values in [0, 255] because
    its built-in Rescaling/Normalization layers handle scaling internally.
    """
    try:
        with Image.open(image_path) as img:
            rgb_image = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Invalid or unreadable image file: {image_path}") from exc

    resized = rgb_image.resize(image_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)
    return rgb_image, batch


def build_augmentation_layer() -> Any:
    """Create a Keras Sequential data-augmentation pipeline for training images."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.15),
        ],
        name="produce_augmentation",
    )


def create_datasets(
    data_dir: str | Path,
    config: FreshVisionConfig | None = None,
) -> tuple[Any, Any, Any, list[str]]:
    """Build batched and prefetched train/val/test tf.data.Dataset objects."""
    import tensorflow as tf

    cfg = config or FreshVisionConfig()
    root = Path(data_dir)
    train_dir = root / "train"
    val_dir = root / "val"
    test_dir = root / "test"

    for split_dir in (train_dir, val_dir, test_dir):
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected dataset split directory: {split_dir}")

    common_kwargs = {
        "image_size": cfg.image_size,
        "batch_size": cfg.batch_size,
        "label_mode": "categorical",
        "class_names": list(CLASS_NAMES),
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, seed=cfg.seed, **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir, shuffle=False, **common_kwargs
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, shuffle=False, **common_kwargs
    )

    class_names = list(train_ds.class_names)
    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
        class_names,
    )
