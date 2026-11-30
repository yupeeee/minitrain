"""Represent and validate editable experiment descriptions."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from os import PathLike
from typing import Any

from .._types import OptionMapping, Options, PathInput


class _Settings(dict):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.update(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name in self:
            return self[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, dict) and not isinstance(value, _Settings):
            value = _Settings(value)
        super().__setitem__(key, value)

    def __dir__(self) -> list[str]:
        fields = getattr(type(self), "__annotations__", {})
        return sorted(set(super().__dir__()) | self.keys() | fields.keys())

    def update(self, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other: OptionMapping) -> _Settings:
        self.update(other)
        return self


def plain(value: Any) -> Any:
    if isinstance(value, PathLike):
        return str(value)
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


class Recipe(_Settings):
    """Hold an editable experiment description.

    A full training recipe defines ``dataset``, ``model``, and ``trainer``.
    ``evaluation`` names evaluation datasets and ``runtime`` sets execution
    options. Partial recipes can hold just a model or trainer policy.
    Nested settings support mapping and attribute access.

    Parameters
    ----------
    dataset : str | OptionMapping | None
        Dataset name or dataset settings mapping.
    model : PathInput | OptionMapping | None
        Model settings, recipe path, or preset ID.
    trainer : PathInput | OptionMapping | None
        Trainer settings, recipe path, or preset ID.
    evaluation : Mapping[str, str | OptionMapping] | None
        Mapping from evaluation split names to dataset specifications.
    runtime : OptionMapping | None
        Device, seed, output directory, and resume settings.
    """

    dataset: str | _Settings
    model: PathInput | _Settings
    trainer: PathInput | _Settings
    evaluation: _Settings
    runtime: _Settings

    def __init__(
        self,
        *,
        dataset: str | OptionMapping | None = None,
        model: PathInput | OptionMapping | None = None,
        trainer: PathInput | OptionMapping | None = None,
        evaluation: Mapping[str, str | OptionMapping] | None = None,
        runtime: OptionMapping | None = None,
    ) -> None:
        values = dict(
            dataset=dataset,
            model=model,
            trainer=trainer,
            evaluation=evaluation,
            runtime=runtime,
        )
        super().__init__(
            plain({key: item for key, item in values.items() if item is not None})
        )
        validate_recipe(self)

    def to_dict(self) -> Options:
        """Return the recipe as an independent dictionary of plain values.

        Returns
        -------
        Options
            Independent dictionary of plain Python values.
        """
        return plain(self)

    @classmethod
    def from_dict(cls, mapping: OptionMapping) -> Recipe:
        """Validate a mapping and copy its settings into an editable recipe.

        Parameters
        ----------
        mapping : OptionMapping
            Recipe settings to validate and copy.

        Returns
        -------
        Recipe
            Validated, editable copy of the settings.
        """
        if not isinstance(mapping, Mapping):
            raise ValueError("Recipe must be a mapping")
        allowed = {"dataset", "model", "trainer", "evaluation", "runtime"}
        for key in mapping.keys() - allowed:
            raise ValueError(f"Unknown recipe option {key}")
        return cls(**mapping)


TRAINER_FIELDS = {
    "epochs",
    "max_batches",
    "grad_clip",
    "ema_decay",
    "precision",
    "compile_model",
    "best_metric",
    "best_mode",
    "checkpoint_every",
    "keep_checkpoints",
    "log_every",
}


def check_options(
    options: OptionMapping, allowed: Collection[str], section: str
) -> None:
    if not isinstance(options, Mapping):
        raise ValueError(f"{section} must be a mapping")
    for key in options.keys() - allowed:
        raise ValueError(f"Unknown option {section}.{key}")


def validate_recipe(recipe: OptionMapping, *, complete: bool = False) -> None:
    fields = {"dataset", "model", "trainer", "evaluation", "runtime"}
    for key in recipe.keys() - fields:
        raise ValueError(f"Unknown recipe option {key}")
    for key in ("dataset", "model", "trainer"):
        value = recipe.get(key)
        if value is None and not complete:
            continue
        if not isinstance(value, (str, Mapping, PathLike)) or not value:
            raise ValueError(f"Provide a {key} description")
        if key == "dataset" and isinstance(value, PathLike):
            raise ValueError("Use the image_folder dataset for a directory path")
        identifier = "task" if key == "trainer" else "name"
        if isinstance(value, Mapping) and not isinstance(value.get(identifier), str):
            raise ValueError(f"Provide {key}.{identifier}")
    trainer = recipe.get("trainer")
    if isinstance(trainer, Mapping):
        fields = {
            "task",
            "batch_size",
            "global_batch_size",
            "optimizer",
            "scheduler",
            "loader",
            "task_options",
        }
        for key in trainer.keys() - fields - TRAINER_FIELDS:
            raise ValueError(f"Unknown recipe option trainer.{key}")
        for section in ("loader", "task_options", "optimizer", "scheduler"):
            value = trainer.get(section)
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"trainer.{section} must be a mapping")
        if "optimizer" in trainer and trainer["optimizer"] is not None:
            from ..trainers.optim import optimizer_options

            optimizer_options(trainer["optimizer"])
    runtime = recipe.get("runtime")
    if runtime is None:
        runtime = {}
    if not isinstance(runtime, Mapping):
        raise ValueError("runtime must be a mapping")
    for key in runtime.keys() - {
        "device",
        "seed",
        "run_dir",
        "resume_from",
        "processes",
    }:
        raise ValueError(f"Unknown recipe option runtime.{key}")
    evaluation = recipe.get("evaluation")
    if evaluation is not None:
        if not isinstance(evaluation, Mapping):
            raise ValueError("evaluation must map roles to dataset descriptions")
        for role, spec in evaluation.items():
            if (
                not isinstance(role, str)
                or not role.isidentifier()
                or role in ("train", "val")
            ):
                raise ValueError(f"Invalid evaluation role {role!r}")
            if not isinstance(spec, (str, Mapping)) or (
                isinstance(spec, Mapping) and not isinstance(spec.get("name"), str)
            ):
                raise ValueError(f"Provide a dataset description for evaluation.{role}")
