"""Construct optimizers and learning-rate schedules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from inspect import signature
from math import cos, pi
from typing import Literal

from torch import Tensor
from torch.optim import SGD, Adadelta, Adam, AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler, StepLR

from .._types import OptionMapping, Options


def make_update_scheduler(
    optimizer: Optimizer,
    *,
    warmup_steps: int = 0,
    decay_steps: int | None = None,
    lr_floor: float = 0.0,
) -> LambdaLR:
    if warmup_steps < 0 or not 0 <= lr_floor <= 1:
        raise ValueError("Expected nonnegative warmup_steps and lr_floor in [0, 1]")
    if decay_steps is not None and decay_steps <= warmup_steps:
        raise ValueError("decay_steps must be greater than warmup_steps")

    def factor(completed: int) -> float:
        if completed < warmup_steps or decay_steps is None:
            return min((completed + 1) / warmup_steps, 1.0) if warmup_steps else 1.0
        progress = min((completed - warmup_steps) / (decay_steps - warmup_steps), 1)
        return lr_floor + (1 - lr_floor) * (1 + cos(pi * progress)) / 2

    return LambdaLR(optimizer, factor)


def make_epoch_scheduler(
    optimizer: Optimizer, *, step_size: int, gamma: float = 0.1
) -> StepLR:
    if not isinstance(step_size, int) or step_size < 1 or not 0 < gamma <= 1:
        raise ValueError("Expected a positive epoch step_size and gamma in (0, 1]")
    return StepLR(optimizer, step_size=step_size, gamma=gamma)


OPTIMIZERS = {"adadelta": Adadelta, "adam": Adam, "adamw": AdamW, "sgd": SGD}


def optimizer_options(spec: OptionMapping) -> tuple[str, Options]:
    if isinstance(spec, Mapping) and isinstance(spec.get("name"), str):
        options = dict(spec)
        name = options.pop("name")
    else:
        raise ValueError("Provide trainer.optimizer.name")
    if name not in OPTIMIZERS:
        raise ValueError(f"Unknown trainer.optimizer.name {name!r}")
    for key in options.keys() - (
        signature(OPTIMIZERS[name]).parameters.keys() - {"params"}
    ):
        raise ValueError(f"Unknown recipe option trainer.optimizer.{key}")
    return name, options


def make_optimizer(parameters: Iterable[Tensor], spec: OptionMapping) -> Optimizer:
    name, options = optimizer_options(spec)
    return OPTIMIZERS[name](parameters, **options)


def scheduler_options(spec: OptionMapping | None) -> Options | None:
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise ValueError("trainer.scheduler must be a mapping")
    options = dict(spec)
    name = options.get("name")
    permitted = {
        "step": {"name", "step_size", "gamma"},
        "warmup": {"name", "warmup_steps"},
        "cosine": {"name", "warmup_steps", "decay_steps", "lr_floor"},
    }
    if not isinstance(name, str) or name not in permitted:
        raise ValueError(f"Unknown trainer.scheduler.name {name!r}")
    for key in options.keys() - permitted[name]:
        raise ValueError(f"Unknown option trainer.scheduler.{key}")
    if name == "step":
        options.setdefault("gamma", 0.1)
        if type(options.get("step_size")) is not int or options["step_size"] < 1:
            raise ValueError("trainer.scheduler.step_size must be a positive integer")
        if not 0 < options["gamma"] <= 1:
            raise ValueError("trainer.scheduler.gamma must be in (0, 1]")
    else:
        options.setdefault("warmup_steps", 0)
        if type(options["warmup_steps"]) is not int or options["warmup_steps"] < 0:
            raise ValueError(
                "trainer.scheduler.warmup_steps must be a nonnegative integer"
            )
        if name == "cosine":
            options.setdefault("lr_floor", 0.0)
            if (
                type(options.get("decay_steps")) is not int
                or options["decay_steps"] <= options["warmup_steps"]
            ):
                raise ValueError(
                    "trainer.scheduler.decay_steps must exceed warmup_steps"
                )
            if not 0 <= options["lr_floor"] <= 1:
                raise ValueError("trainer.scheduler.lr_floor must be in [0, 1]")
    return options


def make_scheduler(
    optimizer: Optimizer, spec: OptionMapping | None
) -> tuple[LRScheduler | None, Literal["epoch", "update"] | None]:
    if spec is None:
        return None, None
    options = scheduler_options(spec)
    name = options.pop("name")
    if name == "step":
        return make_epoch_scheduler(optimizer, **options), "epoch"
    return make_update_scheduler(optimizer, **options), "update"
