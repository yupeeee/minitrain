"""Expose training policies and run results."""

from __future__ import annotations

from typing import Any

__all__ = ["Trainer", "TrainingRun", "load_trainer", "make_trainer"]


def __getattr__(name: str) -> Any:
    if name == "TrainingRun":
        from .engine import TrainingRun

        return TrainingRun
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
