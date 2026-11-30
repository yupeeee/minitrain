"""Read checkpoint and standalone weights through the same safe loader."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

import torch
from torch import nn

from .._download import fetch_file
from .._types import OptionMapping, Options, PathInput
from ..datasets.api import data_root

ModuleT = TypeVar("ModuleT", bound=nn.Module)

# Each published entry supplies url, kind, digest, and its resolved model_spec.
CATALOGUE = {}


def artifact_suffix(reference: PathInput) -> str:
    return Path(
        urlsplit(str(reference)).path
        if str(reference).startswith("https://")
        else reference
    ).suffix.lower()


def weight_path(
    reference: PathInput, *, model_config: OptionMapping | None = None
) -> tuple[Path, str, Options | None]:
    reference = str(reference)
    entry = CATALOGUE.get(reference)
    if reference == "default":
        entry = next(
            (item for item in CATALOGUE.values() if item["model_spec"] == model_config),
            None,
        )
        if entry is None:
            raise ValueError(f"No default published weights for {model_config!r}")
    location = entry["url"] if entry else reference
    if entry:
        kind = entry["kind"]
    else:
        kind = {".ckpt": "checkpoint", ".pt": "state_dict", ".pth": "state_dict"}.get(
            artifact_suffix(location)
        )
    if kind not in {"checkpoint", "state_dict"}:
        raise ValueError(
            f"Unrecognized weight artifact kind for {reference!r}; use .ckpt, .pt, or .pth"
        )
    if location.startswith("https://"):
        name = sha256(location.encode()).hexdigest() + artifact_suffix(location)
        path = fetch_file(
            location,
            data_root().parent / "weights" / name,
            digest=entry["digest"] if entry else None,
        )
    elif "://" in location:
        raise ValueError("Remote weights require HTTPS")
    else:
        path = Path(location).expanduser()
    return path, kind, entry


def _keys(value: object, keys: set[str], field: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    for key in value.keys() - keys:
        raise ValueError(f"Unknown {field}.{key}")
    for key in keys - value.keys():
        raise ValueError(f"Missing {field}.{key}")


def _state_dict(value: object, field: str) -> None:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a PyTorch state dict")
    for key, item in value.items():
        if not isinstance(item, torch.Tensor) and key.split(".")[-1] != "_extra_state":
            raise ValueError(f"{field}.{key} must be a tensor")


def validate_checkpoint(state: Any) -> None:
    _keys(
        state,
        {
            "model_spec",
            "model_state",
            "ema_state",
            "task_spec",
            "settings",
            "optimizer_state",
            "scheduler_state",
            "scaler_state",
            "progress",
            "rng_state",
        },
        "checkpoint",
    )
    model = state["model_spec"]
    if model is not None and (
        not isinstance(model, dict) or not isinstance(model.get("name"), str)
    ):
        raise ValueError("checkpoint.model_spec must declare a model name or be null")
    if model is not None and ({"weights", "use_ema"} & model.keys()):
        raise ValueError(
            "checkpoint.model_spec must contain constructor arguments only"
        )
    _state_dict(state["model_state"], "checkpoint.model_state")
    if state["ema_state"] is not None:
        _state_dict(state["ema_state"], "checkpoint.ema_state")
    task = state["task_spec"]
    _keys(task, {"name", "options", "metadata"}, "checkpoint.task_spec")
    if not isinstance(task["name"], str):
        raise ValueError("checkpoint.task_spec.name must be a string")
    for key in ("options", "metadata"):
        if not isinstance(task[key], dict):
            raise ValueError(f"checkpoint.task_spec.{key} must be a mapping")
    for key in ("settings", "optimizer_state", "scheduler_state", "scaler_state"):
        if key in {"scheduler_state", "scaler_state"} and state[key] is None:
            continue
        if not isinstance(state[key], dict):
            raise ValueError(f"checkpoint.{key} must be a mapping")
    progress = state["progress"]
    _keys(
        progress,
        {"epoch", "updates", "batches", "history", "selection", "best"},
        "checkpoint.progress",
    )
    for key in ("epoch", "updates", "batches"):
        if type(progress[key]) is not int or progress[key] < 0:
            raise ValueError(f"checkpoint.progress.{key} must be a nonnegative integer")
    if not isinstance(progress["history"], list) or any(
        not isinstance(row, dict) for row in progress["history"]
    ):
        raise ValueError("checkpoint.progress.history must be a list of metrics")
    selection = progress["selection"]
    if selection is not None and (
        not isinstance(selection, tuple)
        or len(selection) != 2
        or not isinstance(selection[0], str)
        or selection[1] not in ("min", "max")
    ):
        raise ValueError(
            "checkpoint.progress.selection must be a metric and mode or null"
        )
    if progress["best"] is not None and not isinstance(progress["best"], (int, float)):
        raise ValueError("checkpoint.progress.best must be numeric or null")
    rng = state["rng_state"]
    _keys(rng, {"world_size", "ranks"}, "checkpoint.rng_state")
    if (
        type(rng["world_size"]) is not int
        or rng["world_size"] < 1
        or (
            not isinstance(rng["ranks"], list) or len(rng["ranks"]) != rng["world_size"]
        )
    ):
        raise ValueError("checkpoint.rng_state must contain one RNG state per rank")
    if progress["updates"] > progress["batches"]:
        raise ValueError("checkpoint.progress.updates exceeds consumed batches")
    if len(progress["history"]) != progress["epoch"]:
        raise ValueError(
            "checkpoint.progress.history length differs from the epoch count"
        )
    for index, rank in enumerate(rng["ranks"]):
        _keys(
            rank,
            {"python", "numpy", "torch", "cuda", "loaders"},
            f"checkpoint.rng_state.ranks[{index}]",
        )

        if not isinstance(rank["loaders"], dict):
            raise ValueError(
                f"checkpoint.rng_state.ranks[{index}].loaders must be a mapping"
            )
        for role, generators in rank["loaders"].items():
            field = f"checkpoint.rng_state.ranks[{index}].loaders.{role}"
            _keys(generators, {"loader", "sampler"}, field)
            for key, value in generators.items():
                if value is not None and (
                    not isinstance(value, torch.Tensor)
                    or value.dtype != torch.uint8
                    or value.ndim != 1
                ):
                    raise ValueError(f"{field}.{key} must be a byte tensor or null")


def read_checkpoint(path: PathInput) -> Options:
    if artifact_suffix(path) != ".ckpt":
        raise ValueError("Checkpoint path must end in .ckpt")
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    validate_checkpoint(state)
    return state


def read_weights(
    reference: PathInput,
    *,
    model_config: OptionMapping | None = None,
    use_ema: bool = True,
) -> tuple[Options, Options | None]:
    path, kind, entry = weight_path(reference, model_config=model_config)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if kind == "checkpoint":
        validate_checkpoint(payload)
        state = (
            payload["ema_state"]
            if use_ema and payload["ema_state"] is not None
            else payload["model_state"]
        )
        model = payload["model_spec"]
    else:
        _state_dict(payload, "weights")
        state, model = payload, entry["model_spec"] if entry else None
    if entry and model != entry["model_spec"]:
        raise ValueError("Published weights disagree with their declared model_spec")
    return state, model


def apply_weights(
    model: ModuleT, state: OptionMapping, saved_config: OptionMapping | None = None
) -> ModuleT:
    from .api import model_config

    current = model_config(model)
    if saved_config is not None and current is not None and current != saved_config:
        raise ValueError("Weight architecture does not match the supplied model")
    expected = model.state_dict()
    if expected.keys() != state.keys():
        raise ValueError(
            f"Weight keys differ: missing {sorted(expected.keys() - state.keys())}, unexpected {sorted(state.keys() - expected.keys())}"
        )
    for name, value in expected.items():
        source = state[name]
        if isinstance(value, torch.Tensor) and (
            not isinstance(source, torch.Tensor)
            or value.shape != source.shape
            or value.layout != source.layout
        ):
            raise ValueError(f"Weight shape or layout mismatch for {name}")
    model.load_state_dict(state)
    return model


def load_weights(
    model: ModuleT, weights: PathInput, *, use_ema: bool = True
) -> ModuleT:
    """Replace a model's weights and return the same module.

    Accepts a minitrain checkpoint or a PyTorch state dict. Checks keys and
    shapes before copying tensors. The model keeps its device and mode.

    Parameters
    ----------
    model : ModuleT
        PyTorch module used for the operation.
    weights : PathInput
        Path to a checkpoint or a PyTorch state dict.
    use_ema : bool
        Prefer exponential moving average weights when available.

    Returns
    -------
    ModuleT
        The same module with updated weights.
    """
    from .api import model_config

    state, config = read_weights(
        weights, model_config=model_config(model), use_ema=use_ema
    )
    return apply_weights(model, state, config)


class WeightsMixin:
    def load_weights(self, weights: PathInput, *, use_ema: bool = True) -> nn.Module:
        """Load compatible weights into this model and preserve its device and mode.

        Parameters
        ----------
        weights : PathInput
            Path to a checkpoint or a PyTorch state dict.
        use_ema : bool
            Prefer exponential moving average weights when available.

        Returns
        -------
        nn.Module
            The same module with updated weights.
        """
        return load_weights(self, weights, use_ema=use_ema)
