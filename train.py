"""CLI entrypoint for two-stage EfficientNet-B0 training and test evaluation."""

import argparse
from pathlib import Path

from src.freshvision.config import FreshVisionConfig
from src.freshvision.data import create_datasets
from src.freshvision.evaluate import evaluate_model_on_dataset
from src.freshvision.model import train_two_stage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate FreshVision AI EfficientNet-B0 produce freshness model."
    )
    parser.add_argument("--data-dir", required=True, help="Root directory containing train/, val/, test/ folders.")
    parser.add_argument("--output-dir", default="artifacts", help="Directory to save model and evaluation metrics.")
    parser.add_argument("--epochs-stage1", type=int, default=10, help="Epochs for Stage 1 frozen-backbone training.")
    parser.add_argument("--epochs-stage2", type=int, default=10, help="Epochs for Stage 2 fine-tuning.")
    parser.add_argument("--batch-size", type=int, default=32, help="Training/evaluation batch size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = FreshVisionConfig(
        batch_size=args.batch_size,
        artifacts_dir=out_dir,
        model_path=out_dir / "freshvision_efficientnet_b0.keras",
    )

    train_ds, val_ds, test_ds, class_names = create_datasets(args.data_dir, config=config)
    result = train_two_stage(
        train_ds=train_ds,
        val_ds=val_ds,
        config=config,
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        output_path=config.model_path,
    )

    metrics = evaluate_model_on_dataset(
        model=result["model"],
        test_ds=test_ds,
        class_names=class_names,
        output_json=out_dir / "evaluation_metrics.json",
    )
    print(f"Model saved to: {result['model_path']}")
    print(
        f"Test Accuracy: {metrics['accuracy']:.4f} | "
        f"Precision: {metrics['precision_weighted']:.4f} | "
        f"Recall: {metrics['recall_weighted']:.4f} | "
        f"F1: {metrics['f1_weighted']:.4f}"
    )


if __name__ == "__main__":
    main()
