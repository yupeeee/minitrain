"""Compute classification and diffusion metrics."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor
from torch import distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .._types import Metrics
from ..trainers.loaders import EvaluationBatches, images_from_batch

if TYPE_CHECKING:
    from torchmetrics.image.fid import FrechetInceptionDistance


class ClassificationMetrics:
    def __init__(
        self, device: torch.device, *, ece_bins: int = 15, top_k: int | None = None
    ) -> None:
        if ece_bins < 1 or (top_k is not None and top_k < 1):
            raise ValueError("ece_bins and top_k must be positive")
        self.totals = torch.zeros(4, dtype=torch.float64, device=device)
        self.bins = torch.zeros((3, ece_bins), dtype=torch.float64, device=device)
        self.top_k = top_k

    @torch.no_grad()
    def update(self, logits: Tensor, targets: Tensor) -> None:
        confidence, predictions = logits.float().softmax(dim=1).max(dim=1)
        correct = predictions.eq(targets)
        self.totals[0] += F.cross_entropy(logits.float(), targets, reduction="sum")
        self.totals[1] += correct.sum()
        self.totals[2] += targets.numel()
        if self.top_k is not None:
            top = logits.topk(self.top_k, dim=1).indices
            self.totals[3] += top.eq(targets[:, None]).any(dim=1).sum()
        indices = (
            (confidence * self.bins.shape[1]).long().clamp_max(self.bins.shape[1] - 1)
        )
        values = torch.stack(
            (torch.ones_like(confidence), confidence, correct)
        ).double()
        self.bins.index_add_(1, indices, values)

    def compute(self, *, distributed: bool = False) -> Metrics:
        if distributed:
            dist.all_reduce(self.totals)
            dist.all_reduce(self.bins)
        loss, correct, count, top_correct = self.totals.tolist()
        if not count:
            raise ValueError("The evaluation loader is empty")
        ece = (self.bins[1] - self.bins[2]).abs().sum().item() / count
        scores = {"loss": loss / count, "accuracy": correct / count, "ece": ece}
        if self.top_k is not None:
            scores[f"top{self.top_k}_accuracy"] = top_correct / count
        return scores


def _inception_fid(device: torch.device) -> FrechetInceptionDistance:
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance

        return (
            FrechetInceptionDistance(
                feature=2048,
                antialias=False,
                reset_real_features=False,
                sync_on_compute=False,
            )
            .to(device)
            .eval()
        )
    except ImportError as error:
        raise RuntimeError(
            "FID requires the optional dependencies. Install minitrain[fid]."
        ) from error


def _inception_images(images: Tensor, device: torch.device) -> Tensor:
    if images.ndim != 4 or images.shape[1] not in (1, 3):
        raise ValueError("FID expects grayscale or RGB images in NCHW format")
    pixels = (
        images.to(device=device, dtype=torch.float32).mul(255).round().clamp(0, 255)
    )
    pixels = pixels.to(torch.uint8)
    return pixels.expand(-1, 3, -1, -1) if pixels.shape[1] == 1 else pixels


_FID_STATISTICS = ("features_sum", "features_cov_sum", "features_num_samples")


class FIDEvaluator:
    def __init__(self, samples: int, batch_size: int, seed: int) -> None:
        if type(samples) is not int or samples < 2:
            raise ValueError("fid.samples must be an integer of at least two")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("fid.batch_size must be a positive integer")
        if type(seed) is not int:
            raise ValueError("fid.seed must be an integer")
        self.samples = samples
        self.batch_size = batch_size
        self.seed = seed
        self.metric = None
        self.reference_loader = None
        self.device = None
        self.shape = None

    def _prepare_reference(self, loader: DataLoader[Any], device: torch.device) -> None:
        # Creating the feature extractor and iterating a loader can consume CPU RNG.
        with torch.random.fork_rng(devices=[]):
            metric = _inception_fid(device)
            shape = None
            count = 0
            for batch in loader:
                images = images_from_batch(batch)
                shape = images.shape[1:]
                for batch in images.split(self.batch_size):
                    metric.update(_inception_images(batch, device), real=True)
                count += len(images)
        rank_shapes = [(count, shape)]
        if isinstance(loader.batch_sampler, EvaluationBatches):
            rank_shapes = [None] * dist.get_world_size()
            dist.all_gather_object(rank_shapes, (count, shape))
        if sum(size for size, _ in rank_shapes) < 2:
            raise ValueError("FID requires at least two held-out real images")
        shapes = {shape for _, shape in rank_shapes if shape is not None}
        if len(shapes) != 1:
            raise ValueError("FID needs a consistent image shape across ranks")
        shape = shapes.pop()
        if isinstance(loader.batch_sampler, EvaluationBatches):
            for stat in _FID_STATISTICS:
                dist.reduce(getattr(metric, f"real_{stat}"), dst=0)
        self.metric = metric
        self.shape = shape
        self.reference_loader = loader
        self.device = device

    def _compute(self, distributed: bool) -> float:
        if not distributed:
            return float(self.metric.compute().item())
        # Reduce sufficient statistics once and do the matrix computation on rank zero.
        for stat in _FID_STATISTICS:
            dist.reduce(getattr(self.metric, f"fake_{stat}"), dst=0)
        result = [None, None]
        if dist.get_rank() == 0:
            try:
                result[0] = float(self.metric.compute().item())
            except Exception as error:
                result[1] = f"{type(error).__name__}: {error}"
        dist.broadcast_object_list(result, src=0)
        if result[1] is not None:
            raise RuntimeError(f"FID failed on rank zero: {result[1]}")
        return result[0]

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader[Any],
        generate: Callable[..., Tensor],
        device: torch.device,
    ) -> float:
        if loader is not self.reference_loader or device != self.device:
            self._prepare_reference(loader, device)
        distributed = isinstance(loader.batch_sampler, EvaluationBatches)
        rank, world = (
            (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        )
        generator = torch.Generator(device=device)
        try:
            starts = range(0, self.samples, self.batch_size)
            for index in range(rank, len(starts), world):
                start = starts[index]
                count = min(self.batch_size, self.samples - start)
                generator.manual_seed((self.seed + index) % 2**64)
                images = generate((count, *self.shape), generator=generator)
                self.metric.update(_inception_images(images, device), real=False)
            return self._compute(distributed)
        finally:
            self.metric.reset()
