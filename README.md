# L-GCMA

PyTorch implementation of the Label-Guided Cross-Modal Attention Network (L-GCMA) for multi-label aerial image classification.

## Features

- ViT-B/16 visual encoder
- BERT-base-uncased textual encoder
- Label-Semantic Mutual Attention (L-SMA)
- Cross-modal attention from label text to image tokens
- UCM and AID multi-label dataset support
- Training and evaluation scripts
- Example-based and label-based metrics

## Project Layout

- `src/lgcma/config.py`: experiment configuration dataclasses
- `src/lgcma/datasets/`: dataset loading and split utilities
- `src/lgcma/models/`: encoders and L-GCMA architecture
- `src/lgcma/metrics/`: multi-label metrics
- `src/lgcma/training/`: train and evaluation loops
- `train.py`: training entrypoint
- `evaluate.py`: evaluation entrypoint

## Dataset Format

The loaders support either:

1. A single annotation file plus automatic train/val/test split
2. Separate annotation files for train, val, and test

Supported annotation formats:

- `.csv` with columns `image` and `labels`
- `.json` containing a list of objects with `image` and `labels`

`labels` may be either a JSON array or a string joined with `|`, `,`, or `;`.

Example CSV:

```csv
image,labels
images/0001.jpg,forest|river
images/0002.jpg,building|road|car
```

You also need a label file with one class name per line, for example:

```text
airplane
bareland
building
car
forest
river
road
```

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py ^
  --dataset-name ucm ^
  --data-root path/to/dataset ^
  --annotations path/to/annotations.csv ^
  --label-file path/to/labels.txt ^
  --output-dir runs/lgcma_ucm
```

Optional split files:

```bash
python train.py ^
  --dataset-name aid ^
  --data-root path/to/dataset ^
  --train-annotations path/to/train.csv ^
  --val-annotations path/to/val.csv ^
  --test-annotations path/to/test.csv ^
  --label-file path/to/labels.txt ^
  --output-dir runs/lgcma_aid
```

## Evaluate

```bash
python evaluate.py ^
  --checkpoint runs/lgcma_ucm/best.pt ^
  --dataset-name ucm ^
  --data-root path/to/dataset ^
  --annotations path/to/annotations.csv ^
  --label-file path/to/labels.txt
```

## Default Training Settings

- Optimizer: AdamW
- Learning rate: `1e-5`
- Batch size: `16`
- Epochs: `50`
- Augmentations: random horizontal flip and random resized crop
- Split: train `72%`, val `8%`, test `20%`

## Notes

- The code uses `transformers` for both ViT and BERT.
- ViT positional embeddings are interpolated so the default image size can remain `256`.
- Class prompts default to `an aerial image containing {label}` and can be changed in code if needed.
