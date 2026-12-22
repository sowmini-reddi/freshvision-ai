"""EfficientNet-B0 transfer learning architecture and two-stage training pipeline."""

from pathlib import Path
from typing import Any

from .config import FreshVisionConfig
from .data import build_augmentation_layer


def build_efficientnet_b0_model(
    config: FreshVisionConfig | None = None,
    weights: str | None = "imagenet",
    include_augmentation: bool = True,
) -> tuple[Any, Any]:
    """Construct an EfficientNet-B0 classifier with a 20-class produce freshness head.

    Returns (full_model, base_backbone) so Stage 2 fine-tuning can selectively
    unfreeze the top layers of the backbone.
    """
    import tensorflow as tf

    cfg = config or FreshVisionConfig()
    inputs = tf.keras.Input(shape=(*cfg.image_size, 3), name="produce_image")
    x = inputs
    if include_augmentation:
        x = build_augmentation_layer()(x)

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_shape=(*cfg.image_size, 3),
    )
    backbone.trainable = False

    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(cfg.dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        cfg.num_classes,
        activation="softmax",
        name="freshness_predictions",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="freshvision_efficientnet_b0")
    return model, backbone


def configure_stage2_fine_tuning(
    model: Any,
    backbone: Any,
    config: FreshVisionConfig | None = None,
) -> None:
    """Unfreeze the top N backbone layers (keeping BatchNorm frozen) and recompile."""
    import tensorflow as tf

    cfg = config or FreshVisionConfig()
    backbone.trainable = True

    freeze_until = max(0, len(backbone.layers) - cfg.fine_tune_unfreeze_layers)
    for layer in backbone.layers[:freeze_until]:
        layer.trainable = False
    for layer in backbone.layers[freeze_until:]:
        # Keep BatchNormalization layers frozen for stable fine-tuning.
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.stage2_learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


def train_two_stage(
    train_ds: Any,
    val_ds: Any,
    config: FreshVisionConfig | None = None,
    epochs_stage1: int = 10,
    epochs_stage2: int = 10,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 1 (feature extraction) and Stage 2 (fine-tuning) training."""
    import tensorflow as tf

    cfg = config or FreshVisionConfig()
    save_target = Path(output_path) if output_path else cfg.model_path
    save_target.parent.mkdir(parents=True, exist_ok=True)

    model, backbone = build_efficientnet_b0_model(config=cfg, weights="imagenet")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.stage1_learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(save_target), monitor="val_accuracy", save_best_only=True
        ),
    ]

    history_stage1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage1,
        callbacks=callbacks,
    )

    configure_stage2_fine_tuning(model, backbone, config=cfg)
    history_stage2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_stage2,
        callbacks=callbacks,
    )

    model.save(save_target)
    return {
        "model": model,
        "model_path": str(save_target),
        "stage1_history": history_stage1.history,
        "stage2_history": history_stage2.history,
    }


def load_trained_model(model_path: str | Path) -> Any:
    """Load a saved Keras model from disk."""
    import tensorflow as tf

    return tf.keras.models.load_model(str(model_path))
