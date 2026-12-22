"""Grad-CAM visual explanation generator and heatmap overlay utilities."""

from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image


def compute_gradcam_heatmap(
    model: Any,
    image_batch: np.ndarray,
    class_index: int | None = None,
    target_layer_name: str = "top_conv",
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for the target convolutional layer."""
    import tensorflow as tf

    # Locate the target convolutional layer either directly or inside the EfficientNet backbone.
    target_layer = None
    for layer in model.layers:
        if layer.name == target_layer_name:
            target_layer = layer
            break
        if hasattr(layer, "layers"):
            for sublayer in layer.layers:
                if sublayer.name == target_layer_name:
                    target_layer = sublayer
                    break
            if target_layer is not None:
                break

    if target_layer is None:
        raise ValueError(f"Target convolutional layer '{target_layer_name}' not found in model.")

    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[target_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch, training=False)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def compute_heuristic_saliency_heatmap(image: Image.Image) -> np.ndarray:
    """Fallback visual attention map when running without trained TensorFlow weights.

    Highlights color-variance and texture anomalies (such as bruising or spoilage
    regions) so the Grad-CAM overlay pipeline can be demonstrated end-to-end.
    """
    resized = image.convert("RGB").resize((56, 56), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    # Emphasize deviation from median produce color and local saturation/darkening
    median_color = np.median(arr, axis=(0, 1), keepdims=True)
    color_diff = np.linalg.norm(arr - median_color, axis=-1)
    darkness = 1.0 - np.mean(arr, axis=-1)
    heatmap = 0.65 * color_diff + 0.35 * darkness
    heatmap = np.maximum(heatmap - np.min(heatmap), 0.0)
    max_val = float(np.max(heatmap))
    if max_val > 0:
        heatmap /= max_val
    return heatmap.astype(np.float32)


def apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap to an RGB uint8 Jet-like color array."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def overlay_heatmap_on_image(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> Image.Image:
    """Overlay a [0, 1] heatmap onto an RGB PIL image and return the blended image."""
    rgb_orig = original_image.convert("RGB")
    colored_np = apply_jet_colormap(heatmap)
    colored_img = Image.fromarray(colored_np, mode="RGB").resize(
        rgb_orig.size, Image.Resampling.BILINEAR
    )
    return Image.blend(rgb_orig, colored_img, alpha=alpha)


def image_to_png_bytes(image: Image.Image) -> bytes:
    """Serialize a PIL Image to PNG bytes."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
