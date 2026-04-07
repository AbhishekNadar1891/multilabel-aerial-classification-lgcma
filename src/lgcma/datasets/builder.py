import random
from pathlib import Path
from typing import Dict, List, Tuple

from torch.utils.data import DataLoader
from torchvision import transforms

from lgcma.config import DataConfig
from lgcma.datasets.base import MultiLabelAerialDataset
from lgcma.utils.io import read_annotations, read_label_file


def build_transforms(image_size: int, train: bool):
    normalize = transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )

    if train:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.ToTensor(),
                normalize,
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


def _random_split_records(records: List[dict], split_ratios: Tuple[float, float, float], seed: int):
    train_ratio, val_ratio, test_ratio = split_ratios
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def _load_splits(config: DataConfig) -> Dict[str, List[dict]]:
    if config.annotations is not None:
        records = read_annotations(config.annotations)
        return _random_split_records(records, config.split_ratios, config.seed)

    paths = {
        "train": config.train_annotations,
        "val": config.val_annotations,
        "test": config.test_annotations,
    }
    if not all(paths.values()):
        raise ValueError("Provide either --annotations or all split annotation files")
    return {name: read_annotations(Path(path)) for name, path in paths.items()}


def build_dataloaders(config: DataConfig):
    label_names = read_label_file(config.label_file)
    splits = _load_splits(config)

    datasets = {
        split: MultiLabelAerialDataset(
            data_root=config.data_root,
            annotations=records,
            label_names=label_names,
            transform=build_transforms(config.image_size, train=(split == "train")),
        )
        for split, records in splits.items()
    }

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=(split == "train"),
            num_workers=config.num_workers,
            pin_memory=True,
        )
        for split, dataset in datasets.items()
    }

    return loaders, label_names
