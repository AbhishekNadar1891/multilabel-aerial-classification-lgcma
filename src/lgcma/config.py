from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence, Tuple


@dataclass
class DataConfig:
    dataset_name: str
    data_root: Path
    label_file: Path
    annotations: Optional[Path] = None
    train_annotations: Optional[Path] = None
    val_annotations: Optional[Path] = None
    test_annotations: Optional[Path] = None
    image_size: int = 256
    batch_size: int = 16
    num_workers: int = 4
    split_ratios: Tuple[float, float, float] = (0.72, 0.08, 0.20)
    seed: int = 42


@dataclass
class ModelConfig:
    vit_name: str = "google/vit-base-patch16-224-in21k"
    bert_name: str = "bert-base-uncased"
    hidden_size: int = 768
    num_heads: int = 8
    dropout: float = 0.1
    prompt_template: str = "an aerial image containing {label}"
    max_text_length: int = 24


@dataclass
class TrainingConfig:
    lr: float = 1e-5
    weight_decay: float = 1e-2
    epochs: int = 50
    threshold: float = 0.5
    device: str = "cuda"
    output_dir: Path = field(default_factory=lambda: Path("runs/lgcma"))
    log_every: int = 10
    save_best_only: bool = True


def ensure_paths(paths: Sequence[Optional[Path]]) -> None:
    for path in paths:
        if path is not None and not path.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")
