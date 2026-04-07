import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lgcma.config import DataConfig, ModelConfig, TrainingConfig, ensure_paths
from lgcma.datasets import build_dataloaders
from lgcma.models import LGCMA
from lgcma.training import evaluate_epoch, train_epoch
from lgcma.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train L-GCMA")
    parser.add_argument("--dataset-name", required=True, choices=["ucm", "aid"])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--label-file", required=True, type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--train-annotations", type=Path)
    parser.add_argument("--val-annotations", type=Path)
    parser.add_argument("--test-annotations", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/lgcma"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def save_checkpoint(path: Path, model, optimizer, epoch: int, best_score: float, label_names, configs):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "label_names": label_names,
            "configs": configs,
        },
        path,
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    data_config = DataConfig(
        dataset_name=args.dataset_name,
        data_root=args.data_root,
        label_file=args.label_file,
        annotations=args.annotations,
        train_annotations=args.train_annotations,
        val_annotations=args.val_annotations,
        test_annotations=args.test_annotations,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model_config = ModelConfig()
    training_config = TrainingConfig(
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        threshold=args.threshold,
        device=args.device,
        output_dir=args.output_dir,
    )

    ensure_paths(
        [
            data_config.data_root,
            data_config.label_file,
            data_config.annotations,
            data_config.train_annotations,
            data_config.val_annotations,
            data_config.test_annotations,
        ]
    )

    loaders, label_names = build_dataloaders(data_config)
    model = LGCMA(label_names, model_config).to(training_config.device)
    optimizer = AdamW(model.parameters(), lr=training_config.lr, weight_decay=training_config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_map = -1.0
    history = []
    for epoch in range(1, training_config.epochs + 1):
        train_loss, train_metrics = train_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            training_config.device,
            log_every=training_config.log_every,
        )
        val_loss, val_metrics = evaluate_epoch(
            model,
            loaders["val"],
            criterion,
            training_config.device,
            threshold=training_config.threshold,
        )

        epoch_summary = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        history.append(epoch_summary)
        print(json.dumps(epoch_summary, indent=2))

        if val_metrics["mAP"] > best_map:
            best_map = val_metrics["mAP"]
            save_checkpoint(
                training_config.output_dir / "best.pt",
                model,
                optimizer,
                epoch,
                best_map,
                label_names,
                {
                    "data": vars(data_config),
                    "model": vars(model_config),
                    "training": vars(training_config),
                },
            )

    final_test_loss, final_test_metrics = evaluate_epoch(
        model,
        loaders["test"],
        criterion,
        training_config.device,
        threshold=training_config.threshold,
    )
    print(json.dumps({"test_loss": final_test_loss, "test_metrics": final_test_metrics}, indent=2))

    history_path = training_config.output_dir / "history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
