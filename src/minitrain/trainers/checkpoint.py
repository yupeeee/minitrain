"""Save, select, and restore training checkpoints."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader

from .._types import EvaluationLoaders, OptionMapping, Options, PathInput
from ..models.weights import read_checkpoint, validate_checkpoint
from ..runtime import is_distributed, is_primary

CHECKPOINT_NAME = "last.ckpt"
BEST_CHECKPOINT_NAME = "best.ckpt"


def save_checkpoint(
    run_dir: PathInput, state: Options, *, filename: str = CHECKPOINT_NAME
) -> Path:
    validate_checkpoint(state)
    directory = Path(run_dir)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / filename
    with NamedTemporaryFile(dir=directory, delete=False) as output:
        temporary = Path(output.name)
    try:
        torch.save(state, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def resolve_run_paths(
    run_dir: PathInput | None, resume_from: PathInput | None
) -> tuple[Path | None, Path | None, bool]:
    if resume_from is not None:
        resume_from = Path(resume_from).expanduser()
        if run_dir is None:
            run_dir = resume_from.parent
    if run_dir is None:
        return None, resume_from, False
    run_dir = Path(run_dir).expanduser()
    last = run_dir / CHECKPOINT_NAME
    same_run = resume_from is not None and resume_from.resolve() == last.resolve()
    if last.exists() and not same_run:
        raise ValueError("Resume last.ckpt or choose a new run directory")
    return run_dir, resume_from, same_run


def read_resume(
    path: PathInput,
    settings: OptionMapping,
    selection: tuple[str, str] | None,
    *,
    same_run: bool,
) -> Options:
    state = read_checkpoint(path)
    if state["settings"] != settings:
        raise ValueError("Checkpoint settings differ from the training settings")
    if same_run and state["progress"]["selection"] != selection:
        raise ValueError(
            "Checkpoint progress.selection differs from the selected metric"
        )
    world_size = dist.get_world_size() if is_distributed() else 1
    if state["rng_state"]["world_size"] != world_size:
        raise ValueError(
            "Checkpoint rng_state.world_size differs from the number of ranks"
        )
    return state


def save_epoch(
    run_dir: PathInput,
    state: Options,
    *,
    improved: bool,
    interval: int,
    keep: int | None,
) -> None:
    if improved:
        save_checkpoint(run_dir, state, filename=BEST_CHECKPOINT_NAME)
    snapshot = interval and state["progress"]["epoch"] % interval == 0
    if snapshot:
        save_checkpoint(
            run_dir, state, filename=f"epoch-{state['progress']['epoch']:04d}.ckpt"
        )
    save_checkpoint(run_dir, state)
    if snapshot and keep is not None:
        snapshots = sorted(
            (
                path
                for path in Path(run_dir).glob("epoch-*.ckpt")
                if path.stem[6:].isdecimal()
            ),
            key=lambda path: int(path.stem[6:]),
        )
        for path in snapshots[:-keep]:
            path.unlink()


def improves(
    metrics: Mapping[str, int | float],
    selection: tuple[str, str] | None,
    previous: float | None,
) -> bool:
    if selection is None:
        return False
    name, mode = selection
    value = metrics.get(name)
    if value is None or not math.isfinite(value):
        return False
    return previous is None or (value > previous if mode == "max" else value < previous)


def _loaders(
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any] | None,
    evaluation_loaders: EvaluationLoaders | None,
) -> dict[str, DataLoader[Any] | None]:
    return {
        "train": train_loader,
        "validation": validation_loader,
        **dict(evaluation_loaders or {}),
    }


def _generators(loader: DataLoader[Any] | None) -> dict[str, torch.Generator | None]:
    return {
        "loader": getattr(loader, "generator", None),
        "sampler": getattr(getattr(loader, "sampler", None), "generator", None),
    }


def capture_rng(
    device: torch.device,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any] | None = None,
    evaluation_loaders: EvaluationLoaders | None = None,
) -> Options:
    name, keys, position, has_gauss, gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "loaders": {
            role: {
                key: generator.get_state() if generator is not None else None
                for key, generator in _generators(loader).items()
            }
            for role, loader in _loaders(
                train_loader, validation_loader, evaluation_loaders
            ).items()
        },
    }
    if not is_distributed():
        return {"world_size": 1, "ranks": [state]}
    states = [None] * dist.get_world_size() if is_primary() else None
    dist.gather_object(state, states, dst=0)
    return {"world_size": dist.get_world_size(), "ranks": states}


def restore_rng(
    states: OptionMapping,
    device: torch.device,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any] | None = None,
    evaluation_loaders: EvaluationLoaders | None = None,
) -> None:
    rank = dist.get_rank() if is_distributed() else 0
    world_size = dist.get_world_size() if is_distributed() else 1
    if states["world_size"] != world_size:
        raise ValueError("Resume requires the same number of training ranks")
    state = states["ranks"][rank]
    random.setstate(state["python"])
    name, keys, position, has_gauss, gaussian = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, gaussian)
    )
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    loaders = _loaders(train_loader, validation_loader, evaluation_loaders)
    if state["loaders"].keys() != loaders.keys():
        raise ValueError("Checkpoint RNG loader roles differ from the supplied loaders")
    for role, loader in loaders.items():
        for key, generator in _generators(loader).items():
            saved = state["loaders"][role][key]
            if (generator is None) != (saved is None):
                raise ValueError(
                    f"Checkpoint RNG does not match the {role} {key} generator"
                )
            if generator is not None:
                generator.set_state(saved)
