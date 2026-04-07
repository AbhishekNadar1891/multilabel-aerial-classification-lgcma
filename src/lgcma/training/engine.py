from typing import Dict, Tuple

import numpy as np
import torch
from tqdm import tqdm

from lgcma.metrics import compute_multilabel_metrics


def train_epoch(model, loader, optimizer, criterion, device, log_every: int = 10) -> Tuple[float, Dict[str, float]]:
    model.train()
    running_loss = 0.0
    all_logits = []
    all_targets = []

    progress = tqdm(loader, desc="train", leave=False)
    for step, batch in enumerate(progress, start=1):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        logits = outputs["logits"]
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        all_logits.append(logits.detach().cpu().numpy())
        all_targets.append(targets.detach().cpu().numpy())

        if step % log_every == 0:
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

    metrics = compute_multilabel_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_targets, axis=0),
    )
    metrics["loss"] = running_loss / max(len(loader), 1)
    return metrics["loss"], metrics


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device, threshold: float = 0.5) -> Tuple[float, Dict[str, float]]:
    model.eval()
    running_loss = 0.0
    all_logits = []
    all_targets = []

    progress = tqdm(loader, desc="eval", leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)

        outputs = model(images)
        logits = outputs["logits"]
        loss = criterion(logits, targets)

        running_loss += loss.item()
        all_logits.append(logits.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    metrics = compute_multilabel_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_targets, axis=0),
        threshold=threshold,
    )
    metrics["loss"] = running_loss / max(len(loader), 1)
    return metrics["loss"], metrics
