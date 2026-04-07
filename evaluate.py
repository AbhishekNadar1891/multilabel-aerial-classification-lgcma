import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lgcma.config import DataConfig, ModelConfig, ensure_paths
from lgcma.datasets import build_dataloaders
from lgcma.models import LGCMA
from lgcma.training import evaluate_epoch


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate L-GCMA")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--dataset-name", required=True, choices=["ucm", "aid"])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--label-file", required=True, type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--train-annotations", type=Path)
    parser.add_argument("--val-annotations", type=Path)
    parser.add_argument("--test-annotations", type=Path)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_paths(
        [
            args.checkpoint,
            args.data_root,
            args.label_file,
            args.annotations,
            args.train_annotations,
            args.val_annotations,
            args.test_annotations,
        ]
    )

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
    )
    model_config = ModelConfig()

    loaders, label_names = build_dataloaders(data_config)
    checkpoint = torch.load(args.checkpoint, map_location=args.device)

    model = LGCMA(label_names, model_config).to(args.device)
    model.load_state_dict(checkpoint["model_state"])

    criterion = nn.BCEWithLogitsLoss()
    loss, metrics = evaluate_epoch(model, loaders[args.split], criterion, args.device, threshold=args.threshold)
    print(json.dumps({"loss": loss, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
