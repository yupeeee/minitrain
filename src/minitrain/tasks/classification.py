"""Train and evaluate classifiers from logits and integer labels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .._types import Metrics
from ..trainers.loaders import EvaluationBatches
from .base import TrainingTask
from .metrics import ClassificationMetrics


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    ece_bins: int = 15,
    top_k: int | None = None,
) -> Metrics:
    was_training = model.training
    model.eval()
    metrics = ClassificationMetrics(device, ece_bins=ece_bins, top_k=top_k)
    try:
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            metrics.update(model(images), targets)
    finally:
        model.train(was_training)

    return metrics.compute(
        distributed=isinstance(loader.batch_sampler, EvaluationBatches)
    )


class ClassificationTask(TrainingTask):
    distributed_evaluation = True
    checkpoint_metric = ("val_accuracy", "max")

    def __init__(self, *, ece_bins: int = 15, top_k: int | None = None) -> None:
        self.evaluation = dict(ece_bins=ece_bins, top_k=top_k)

    def batch_loss(
        self, model: nn.Module, batch: Sequence[Tensor], device: torch.device
    ) -> tuple[Tensor, int]:
        loss, count, _ = self.training_batch(model, batch, device)
        return loss, count

    def training_batch(
        self, model: nn.Module, batch: Sequence[Tensor], device: torch.device
    ) -> tuple[Tensor, int, Tensor]:
        images, targets = batch
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        correct = logits.detach().argmax(dim=1).eq(targets).sum()
        return F.cross_entropy(logits, targets), targets.numel(), correct

    def evaluate(
        self, model: nn.Module, loader: DataLoader[Any], device: torch.device
    ) -> Metrics:
        return evaluate_classifier(model, loader, device, **self.evaluation)
