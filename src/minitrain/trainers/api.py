"""Build reusable training policies and run them with caller-supplied components."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from itertools import chain
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from .._types import (
    DataInput,
    DeviceInput,
    EvaluationInput,
    Metrics,
    OptionMapping,
    Options,
    PathInput,
)
from ..recipes.io import is_preset, load_recipe, merge_options
from ..recipes.schema import check_options
from ..runtime import UNSET, Runtime, Unset, distributed, is_distributed, seed_training
from ..tasks import TASK_LOADERS, TASKS
from ..tasks.base import TrainingTask, evaluate_split
from .engine import TrainingRun, fit
from .loaders import check_samplers, prepare_loader, prepare_loaders
from .optim import optimizer_options, scheduler_options
from .transforms import make_transform


class Trainer:
    """Run a training policy with a caller-supplied dataset and model.

    Use ``make_trainer`` to configure a policy or ``load_trainer`` to reuse one
    from a recipe. Each training run creates fresh optimizer state unless
    you supply a resume checkpoint.

    Parameters
    ----------
    task : TrainingTask
        Task implementation that supplies the loss and evaluation hooks.
    settings : OptionMapping
        Resolved training settings. Prefer make_trainer for
        construction.
    """

    def __init__(self, task: TrainingTask, *, settings: OptionMapping) -> None:
        if not isinstance(task, TrainingTask):
            raise TypeError("task must be a TrainingTask")
        self.task = task
        self.settings = deepcopy(settings)

    def _local_batch_size(self) -> int:
        total = self.settings["global_batch_size"]
        if total is None:
            return self.settings["batch_size"]
        ranks = dist.get_world_size() if is_distributed() else 1
        local, remainder = divmod(total, ranks)
        if remainder or not local:
            raise ValueError(
                "trainer.global_batch_size must be divisible by the number of ranks"
            )
        return local

    def run(
        self,
        dataset: DataInput,
        model: nn.Module,
        *,
        evaluation: EvaluationInput | None = None,
        device: DeviceInput | Unset = UNSET,
        seed: int | Unset = UNSET,
        run_dir: PathInput | None | Unset = UNSET,
        resume_from: PathInput | None | Unset = UNSET,
    ) -> TrainingRun:
        """Train the supplied model and return its counters and metric history.

        Pass a Dataset or a prepared DataLoader. A single ``evaluation`` input
        is validation data. Use a mapping for named splits. Training runs in
        memory by default. Set ``run_dir`` to save artifacts or ``resume_from``
        to continue an existing checkpoint.

        Parameters
        ----------
        dataset : DataInput
            Dataset or prebuilt DataLoader.
        model : nn.Module
            PyTorch module used for the operation.
        evaluation : EvaluationInput | None
            Validation input or mapping of named evaluation inputs.
        device : DeviceInput | Unset
            Device selector, such as "cpu", "cuda", or "auto".
        seed : int | Unset
            Random seed for the run.
        run_dir : PathInput | None | Unset
            Output directory. Pass None to train without writing artifacts.
        resume_from : PathInput | None | Unset
            Checkpoint to resume from, or None to start fresh.

        Returns
        -------
        TrainingRun
            Training counters and per-epoch metric history.
        """
        runtime = Runtime.resolve(
            {}, device=device, seed=seed, run_dir=run_dir, resume_from=resume_from
        )
        with distributed(runtime.device) as selected:
            return self._run_ready(dataset, model, evaluation, runtime, selected)

    def _run_ready(
        self,
        dataset: DataInput,
        model: nn.Module,
        evaluation: EvaluationInput | None,
        runtime: Runtime,
        device: torch.device,
    ) -> TrainingRun:
        roles = dict(evaluation) if isinstance(evaluation, Mapping) else {}
        if evaluation is not None and not isinstance(evaluation, Mapping):
            roles["validation"] = evaluation
        if self.settings["global_batch_size"] is not None and isinstance(
            dataset, DataLoader
        ):
            raise ValueError("Global batching requires recipe-controlled loaders")
        seed_training(runtime.seed)
        builder = TASK_LOADERS[self.settings["task"]] or prepare_loaders
        train, validation, extras = builder(
            dataset,
            evaluation=roles,
            batch_size=self._local_batch_size(),
            loader=self.settings["loader"],
            task=self.task,
            distributed=is_distributed(),
        )
        check_samplers(
            train, {"validation": validation, **extras}, distributed=is_distributed()
        )
        return fit(
            self.task,
            model,
            train,
            validation_loader=validation,
            evaluation_loaders=extras,
            settings=self.settings,
            runtime=runtime,
            device=device,
        )

    def evaluate(
        self, dataset: DataInput, model: nn.Module, *, device: DeviceInput | None = None
    ) -> Metrics:
        """Evaluate a model and return the task's unprefixed metrics.

        Uses the model's device when ``device`` is omitted and restores its
        previous mode. In a distributed process group, call from every rank.

        Parameters
        ----------
        dataset : DataInput
            Dataset or prebuilt DataLoader.
        model : nn.Module
            PyTorch module used for the operation.
        device : DeviceInput | None
            Target device. None uses the model device.

        Returns
        -------
        Metrics
            Task metrics keyed by name without split prefixes.
        """
        if device is None:
            tensor = next(chain(model.parameters(), model.buffers()), None)
            device = torch.device("cpu") if tensor is None else tensor.device
        else:
            device = torch.device(device)
            model.to(device)
        loader = self.settings["loader"]
        transform = make_transform(loader.get("eval_transform"), training=False)
        batch_size = loader.get("eval_batch_size") or self._local_batch_size()
        prepared = prepare_loader(
            dataset,
            batch_size,
            workers=loader.get("eval_workers", 0),
            transform=transform,
        )
        return evaluate_split(self.task, model, prepared, device)


def make_trainer(
    task: str,
    *,
    epochs: int = 1,
    batch_size: int | None = None,
    global_batch_size: int | None = None,
    optimizer: OptionMapping | None = None,
    scheduler: OptionMapping | None = None,
    loader: OptionMapping | None = None,
    task_options: OptionMapping | None = None,
    max_batches: int | None = None,
    grad_clip: float | None = None,
    ema_decay: float | None = None,
    precision: str = "auto",
    compile_model: bool = False,
    best_metric: str | None = None,
    best_mode: str | None = None,
    checkpoint_every: int = 0,
    keep_checkpoints: int | None = None,
    log_every: int = 50,
) -> Trainer:
    """Build a reusable training policy for classification, generation, or a custom task.

    Choose a per-rank ``batch_size`` or a ``global_batch_size`` divisible by the
    rank count. Set ``optimizer``, ``scheduler``, ``loader``, and ``task_options``
    with option mappings. Call ``trainer.run(dataset, model)`` to train.

    Parameters
    ----------
    task : str
        Registered task name, such as "classification" or "generation".
    epochs : int
        Maximum number of training epochs.
    batch_size : int | None
        Batch size per process.
    global_batch_size : int | None
        Total batch size, divisible by the number of ranks.
    optimizer : OptionMapping | None
        Optimizer name and options mapping.
    scheduler : OptionMapping | None
        Learning-rate schedule and warmup settings.
    loader : OptionMapping | None
        DataLoader, splitting, and transform settings.
    task_options : OptionMapping | None
        Keyword arguments forwarded to the task factory.
    max_batches : int | None
        Cap on consumed training batches across epochs.
    grad_clip : float | None
        Maximum gradient norm, if clipping is enabled.
    ema_decay : float | None
        Decay for exponential moving average weights, if enabled.
    precision : str
        Training precision policy.
    compile_model : bool
        Enable torch.compile for the model when true.
    best_metric : str | None
        Metric used to select the best checkpoint.
    best_mode : str | None
        Selection direction, "min" or "max". Set with best_metric.
    checkpoint_every : int
        Snapshot interval in epochs. Zero disables snapshots.
    keep_checkpoints : int | None
        Number of periodic snapshots to retain, if limited.
    log_every : int
        Optimizer updates between step logs. Zero disables step logs.

    Returns
    -------
    Trainer
        Reusable trainer configured for the requested task.
    """
    settings = locals().copy()
    factory = TASKS.get(task)
    custom_loader = TASK_LOADERS[task]
    for field in ("loader", "task_options"):
        if settings[field] is None:
            settings[field] = {}
        elif not isinstance(settings[field], Mapping):
            raise ValueError(f"trainer.{field} must be a mapping")
    if custom_loader is None:
        check_options(
            settings["loader"],
            {
                "validation_fraction",
                "split_seed",
                "stratified",
                "class_retention",
                "drop_last",
                "train_workers",
                "eval_workers",
                "eval_batch_size",
                "train_transform",
                "eval_transform",
            },
            "trainer.loader",
        )
    if batch_size is not None and global_batch_size is not None:
        raise ValueError("Choose trainer.batch_size or trainer.global_batch_size")
    for field in (
        "epochs",
        "batch_size",
        "global_batch_size",
        "max_batches",
        "keep_checkpoints",
    ):
        value = settings[field]
        if (field == "epochs" or value is not None) and (
            type(value) is not int or value < 1
        ):
            raise ValueError(f"trainer.{field} must be a positive integer")
    for field in ("checkpoint_every", "log_every"):
        value = settings[field]
        if type(value) is not int or value < 0:
            raise ValueError(f"trainer.{field} must be a nonnegative integer")
    if best_metric is not None and (
        not isinstance(best_metric, str)
        or not best_metric.startswith(("val_", "train_"))
    ):
        raise ValueError(
            "trainer.best_metric must name a validation or training metric"
        )
    if (best_metric is None) != (best_mode is None) or best_mode not in (
        None,
        "min",
        "max",
    ):
        raise ValueError(
            "Set trainer.best_metric and trainer.best_mode (min or max) together"
        )
    if precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unsupported trainer.precision {precision!r}")
    if type(compile_model) is not bool:
        raise ValueError("trainer.compile_model must be a boolean")
    if ema_decay is not None and not 0 <= ema_decay < 1:
        raise ValueError("trainer.ema_decay must be in [0, 1)")
    if grad_clip is not None and not grad_clip > 0:
        raise ValueError("trainer.grad_clip must be positive")
    settings["batch_size"] = (
        batch_size if global_batch_size is not None else (batch_size or 32)
    )
    try:
        objective = factory(**settings["task_options"])
    except TypeError as error:
        raise TypeError(f"trainer.task_options: {error}") from error
    spec = objective.default_optimizer if optimizer is None else optimizer
    name, options = optimizer_options(spec)
    settings["optimizer"] = {
        "name": name,
        "lr": objective.default_optimizer.get("lr", 0.001),
        "weight_decay": objective.default_optimizer.get("weight_decay", 0.0),
        **options,
    }
    settings["scheduler"] = scheduler_options(scheduler)
    return Trainer(objective, settings=settings)


def _trainer_options(
    reference: PathInput, chain: tuple[str, ...], overrides: OptionMapping
) -> Options:
    key = (
        str(reference)
        if is_preset(reference)
        else str(Path(reference).expanduser().resolve())
    )
    if key in chain:
        raise ValueError("Cyclic trainer reference: " + " -> ".join((*chain, key)))
    recipe = load_recipe(reference, _section="trainer")
    policy = recipe.get("trainer")
    if isinstance(policy, (str, PathLike)):
        return _trainer_options(policy, (*chain, key), overrides)
    if not isinstance(policy, Mapping):
        raise ValueError(f"{reference} has no trainer description")
    return merge_options(policy, overrides)


def load_trainer(name: PathInput, **overrides: Any) -> Trainer:
    """Build a trainer from a bundled preset or a recipe file.

    Keyword overrides replace saved settings. The returned trainer takes
    the dataset, model, and run location when you call ``run``.

    Parameters
    ----------
    name : PathInput
        Recipe path or bundled trainer preset ID.
    overrides : Any
        Keyword settings that replace the recipe defaults.

    Returns
    -------
    Trainer
        Trainer configured from the recipe and overrides.
    """
    return make_trainer(**_trainer_options(name, (), overrides))
