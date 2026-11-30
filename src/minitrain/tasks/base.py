"""Define hooks for training objectives and distributed evaluation."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from .._types import Metrics, OptionMapping, Options
from ..runtime import is_distributed, is_primary
from ..trainers.loaders import shard_evaluation_loader


class TrainingTask:
    """Define loss and optional evaluation hooks for a custom task.

    Implement ``batch_loss`` for the mean batch loss and sample count.
    Set ``distributed_evaluation`` only if ``evaluate`` combines statistics
    across ranks for sharded loaders.
    """

    default_optimizer = {"name": "adamw", "lr": 0.001, "weight_decay": 0.0}
    checkpoint_metric = None
    evaluation_every = 1
    requires_validation = False
    distributed_evaluation = False

    def batch_loss(
        self, model: nn.Module, batch: Any, device: torch.device
    ) -> tuple[Tensor, int]:
        """Return a scalar mean loss and the number of examples in the batch.

        Parameters
        ----------
        model : nn.Module
            PyTorch module used for the operation.
        batch : Any
            Batch from the task's data loader.
        device : torch.device
            Device selector, such as "cpu", "cuda", or "auto".

        Returns
        -------
        tuple[Tensor, int]
            Scalar mean loss and the number of examples.
        """
        raise NotImplementedError

    def training_batch(
        self, model: nn.Module, batch: Any, device: torch.device
    ) -> tuple[Tensor, int, Tensor | None]:
        """Return the mean loss, example count, and optional correct-prediction count.

        Parameters
        ----------
        model : nn.Module
            PyTorch module used for the operation.
        batch : Any
            Batch from the task's data loader.
        device : torch.device
            Device selector, such as "cpu", "cuda", or "auto".

        Returns
        -------
        tuple[Tensor, int, Tensor | None]
            Mean loss, example count, and optional correct-prediction count.
        """
        loss, count = self.batch_loss(model, batch, device)
        return loss, count, None

    def evaluate(
        self, model: nn.Module, loader: DataLoader[Any], device: torch.device
    ) -> Metrics:
        """Return metrics for one evaluation split using names without split prefixes.

        Parameters
        ----------
        model : nn.Module
            PyTorch module used for the operation.
        loader : DataLoader[Any]
            DataLoader for the evaluation split.
        device : torch.device
            Device used to evaluate the model.

        Returns
        -------
        Metrics
            Task metrics keyed by name without split prefixes.
        """
        return {}

    def checkpoint_metadata(self) -> Options:
        """Return task-specific metadata to save with the checkpoint.

        Returns
        -------
        Options
            Task metadata to embed in the checkpoint.
        """
        return {}

    def validate_checkpoint_metadata(self, metadata: OptionMapping) -> None:
        """Raise if saved task metadata is incompatible with the current task.

        Parameters
        ----------
        metadata : OptionMapping
            Task metadata read from the checkpoint.
        """
        if metadata != self.checkpoint_metadata():
            raise ValueError("Use the same task configuration when resuming")

    def save_previews(
        self, model: nn.Module, device: torch.device, epoch: int, run_dir: Path
    ) -> None:
        """Optionally write task-specific preview artifacts to the run directory.

        Parameters
        ----------
        model : nn.Module
            PyTorch module used for the operation.
        device : torch.device
            Device selector, such as "cpu", "cuda", or "auto".
        epoch : int
            Completed epoch count.
        run_dir : Path
            Directory for preview artifacts.
        """
        pass


def evaluate_model(
    task: TrainingTask, model: nn.Module, loader: DataLoader[Any], device: torch.device
) -> Metrics:
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            scores = task.evaluate(model, loader, device)
        return scores
    finally:
        for module, training in modes:
            module.training = training


def synchronize_evaluation_model(
    model: nn.Module, *, include_parameters: bool = True
) -> None:
    tensors = list(model.buffers())
    if include_parameters:
        tensors.extend(model.parameters())
    groups = {}
    for tensor in tensors:
        groups.setdefault((tensor.device, tensor.dtype), []).append(tensor)
    with torch.no_grad():
        for group in groups.values():
            if len(group) == 1 and group[0].is_contiguous():
                dist.broadcast(group[0], src=0)
                continue
            flat = torch.cat([tensor.reshape(-1) for tensor in group])
            dist.broadcast(flat, src=0)
            if not is_primary():
                for tensor, part in zip(group, flat.split([t.numel() for t in group])):
                    tensor.copy_(part.reshape(tensor.shape))


_LOCAL_EVALUATION = ContextVar("local_evaluation", default=False)


@contextmanager
def local_evaluation() -> Iterator[None]:
    token = _LOCAL_EVALUATION.set(True)
    try:
        yield
    finally:
        _LOCAL_EVALUATION.reset(token)


def evaluate_split(
    task: TrainingTask,
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    sharded: DataLoader[Any] | None = None,
    synchronize: bool = True,
) -> Metrics:
    if _LOCAL_EVALUATION.get() or not is_distributed():
        return evaluate_model(task, model, loader, device)
    if task.distributed_evaluation and sharded is None:
        sharded = shard_evaluation_loader(loader)
    if task.distributed_evaluation and sharded is not None:
        if synchronize:
            synchronize_evaluation_model(model)
        return evaluate_model(task, model, sharded, device)

    result = [None, None]
    if is_primary():
        try:
            with local_evaluation():
                result[0] = evaluate_model(task, model, loader, device)
        except Exception as error:
            result[1] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f"Evaluation failed on rank zero: {result[1]}")
    return result[0]
