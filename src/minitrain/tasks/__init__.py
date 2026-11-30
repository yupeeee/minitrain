"""Register built-in tasks and expose task extension hooks."""

from __future__ import annotations

from collections.abc import Callable

from .._registry import Registry
from .._types import LoaderGroup
from .base import TrainingTask
from .classification import ClassificationTask
from .diffusion import DiffusionTask

TASKS = Registry("task")
TASK_LOADERS = {}


def register_task(
    name: str,
    factory: Callable[..., TrainingTask],
    *,
    loaders: Callable[..., LoaderGroup] | None = None,
) -> None:
    """Register a factory that builds a TrainingTask from task options.

    Pass ``loaders`` to provide a custom builder for training, validation,
    and named evaluation loaders. The standard builder is used by default.

    Parameters
    ----------
    name : str
        Registered name.
    factory : Callable[..., TrainingTask]
        Callable that constructs the registered component.
    loaders : Callable[..., LoaderGroup] | None
        Optional custom function for building the task's loaders.
    """
    if not callable(factory):
        raise ValueError("Provide a callable task factory")
    if loaders is not None and not callable(loaders):
        raise ValueError("loaders must be callable")
    TASKS.add(name, factory)
    TASK_LOADERS[name] = loaders


register_task("classification", ClassificationTask)
register_task("generation", DiffusionTask)

__all__ = [
    "TrainingTask",
    "register_task",
]
