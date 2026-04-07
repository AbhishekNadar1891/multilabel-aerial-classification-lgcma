import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset


def _parse_labels(raw_labels):
    if isinstance(raw_labels, list):
        return [str(item).strip() for item in raw_labels if str(item).strip()]

    if raw_labels is None:
        return []

    text = str(raw_labels).strip()
    if not text:
        return []

    if text.startswith("[") and text.endswith("]"):
        parsed = json.loads(text)
        return [str(item).strip() for item in parsed if str(item).strip()]

    for separator in ("|", ";", ","):
        if separator in text:
            return [part.strip() for part in text.split(separator) if part.strip()]

    return [text]


@dataclass
class Record:
    image_path: Path
    labels: List[str]


class MultiLabelAerialDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        annotations: Sequence[dict],
        label_names: Sequence[str],
        transform=None,
    ) -> None:
        self.data_root = Path(data_root)
        self.transform = transform
        self.label_names = list(label_names)
        self.label_to_index: Dict[str, int] = {label: idx for idx, label in enumerate(self.label_names)}
        self.records = self._build_records(annotations)

    def _build_records(self, annotations: Sequence[dict]) -> List[Record]:
        records: List[Record] = []
        for item in annotations:
            image_rel = item.get("image") or item.get("image_path") or item.get("filepath")
            if not image_rel:
                raise ValueError("Each annotation must provide an 'image' field")

            labels = _parse_labels(item.get("labels"))
            records.append(Record(image_path=self.data_root / image_rel, labels=labels))
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        target = torch.zeros(len(self.label_names), dtype=torch.float32)
        for label in record.labels:
            if label in self.label_to_index:
                target[self.label_to_index[label]] = 1.0

        return {
            "image": image,
            "target": target,
            "path": str(record.image_path),
            "labels": record.labels,
        }
