"""Assemble dataset, model, runtime, and trainer descriptions."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from hashlib import sha256
from os import PathLike
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from torch import distributed as dist
from torch import nn
from torch.utils.data import Dataset

from ._types import DeviceInput, OptionMapping, Options, PathInput
from .datasets.api import data_root, make_dataset, validate_dataset_options
from .datasets.info import DatasetInfo, dataset_info
from .datasets.vision import DATASETS as VISION
from .models.api import (
    infer_dimensions,
    load_model,
    make_model,
    model_config,
    resolve_model_reference,
    validate_architecture,
)
from .models.weights import CATALOGUE, apply_weights, read_weights, weight_path
from .recipes.io import load_recipe, resolve_paths
from .recipes.schema import Recipe, validate_recipe
from .runtime import (
    UNSET,
    Runtime,
    Unset,
    distributed,
    is_distributed,
    is_primary,
    require_python_workers,
)
from .trainers.api import load_trainer, make_trainer
from .trainers.engine import TrainingRun

T = TypeVar("T")

_RANDOM = {"dummy", "sphere", "ellipse", "gaussian"}


def _describe(source: str | OptionMapping) -> Options:
    return {"name": source} if isinstance(source, str) else dict(source)


def _collective(action: Callable[[], T]) -> T | None:
    if not is_distributed():
        return action()
    result, failure = None, [None]
    if is_primary():
        try:
            result = action()
        except Exception as error:
            failure[0] = str(error)
    dist.broadcast_object_list(failure, src=0)
    if failure[0] is not None:
        raise RuntimeError(f"Shared preparation failed: {failure[0]}")
    return result


def _dataset(
    source: str | OptionMapping,
    role: str,
    seed: int,
    *,
    vocabulary: tuple[str, ...] | None = None,
    prepared: set[tuple[str, Path]] | None = None,
) -> Dataset[Any]:
    spec = _describe(source)
    name = spec["name"]
    if name in _RANDOM and spec.get("seed") is None:
        role_id = int.from_bytes(sha256(role.encode()).digest()[:8], "big")
        spec["seed"] = (seed + role_id) % 2**64
    if (
        name == "image_folder"
        and spec.get("targets") == "subfolders"
        and vocabulary is not None
    ):
        if tuple(spec.get("class_names", vocabulary)) != vocabulary:
            raise ValueError(
                f"evaluation.{role}.class_names conflicts with the training vocabulary"
            )
        spec["class_names"] = vocabulary
    if name in VISION and spec.get("download", True):
        root = data_root(spec.get("root"))
        key = (name, root.resolve())
        if key not in prepared:
            _collective(lambda: VISION[name].download_files(root))
            prepared.add(key)
        spec["download"] = False
    return make_dataset(**spec)


def _prepare_weights(reference: PathInput, model: nn.Module | None = None) -> PathInput:
    config = model_config(model) if model is not None else None
    if not is_distributed():
        return reference
    if str(reference).startswith("https://") or str(reference) in (
        {"default"} | CATALOGUE.keys()
    ):
        # The shared cache is filled before any rank reads the remote payload.
        _collective(lambda: weight_path(reference, model_config=config))
    return reference


def _model(
    spec: PathInput | OptionMapping,
    info: DatasetInfo | None,
    resume_from: PathInput | None,
) -> nn.Module:
    if not isinstance(spec, Mapping):
        spec = resolve_model_reference(spec, info=info)
    if not isinstance(spec, Mapping):
        if resume_from is not None:
            raise ValueError("Choose initial weights or resume_from")
        model = load_model(_prepare_weights(spec))
        architecture = model_config(model)
        if architecture is not None:
            infer_dimensions(architecture, info)
        return model
    spec = infer_dimensions(spec, info)
    weights, use_ema = spec.pop("weights", None), spec.pop("use_ema", True)
    if resume_from is not None and weights is not None:
        raise ValueError("Choose initial weights or resume_from")
    model = make_model(**spec)
    if weights is not None:
        reference = _prepare_weights(weights, model)
        state, config = read_weights(
            reference, model_config=model_config(model), use_ema=use_ema
        )
        apply_weights(model, state, config)
    return model


def _seed_assembly(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def run_recipe(
    recipe_or_ref: Recipe | OptionMapping | PathInput,
    *,
    device: DeviceInput | Unset = UNSET,
    seed: int | Unset = UNSET,
    run_dir: PathInput | None | Unset = UNSET,
    resume_from: PathInput | None | Unset = UNSET,
) -> TrainingRun:
    """Build and train the dataset and model described by a recipe.

    Accepts a Recipe, a mapping, a file path, or a preset ID. Omitted runtime
    keywords inherit recipe settings. Returns the completed epoch and step
    counts, along with metric history, in a TrainingRun.

    Parameters
    ----------
    recipe_or_ref : Recipe | OptionMapping | PathInput
        Recipe, settings mapping, recipe path, or preset ID.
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
    if isinstance(recipe_or_ref, Recipe):
        recipe = Recipe.from_dict(recipe_or_ref.to_dict())
    elif isinstance(recipe_or_ref, Mapping):
        recipe = Recipe.from_dict(recipe_or_ref)
    else:
        recipe = load_recipe(recipe_or_ref)
    resolve_paths(recipe, Path.cwd())
    validate_recipe(recipe, complete=True)
    runtime = Runtime.resolve(
        recipe.get("runtime") or {},
        device=device,
        seed=seed,
        run_dir=run_dir,
        resume_from=resume_from,
    )
    require_python_workers(runtime)
    policy = recipe.trainer
    if isinstance(policy, (str, PathLike)):
        trainer = load_trainer(policy)
    else:
        trainer = make_trainer(**policy)
    model_description = recipe.model
    model_spec = (
        model_description
        if isinstance(model_description, Mapping)
        else resolve_model_reference(model_description)
    )
    if isinstance(model_spec, Mapping):
        validate_architecture(model_spec, partial=True)
        if runtime.resume_from is not None and model_spec.get("weights") is not None:
            raise ValueError("Choose initial weights or resume_from")
    elif runtime.resume_from is not None:
        raise ValueError("Choose initial weights or resume_from")
    evaluation_descriptions = recipe.get("evaluation") or {}
    validate_dataset_options(_describe(recipe.dataset), field="dataset")
    for role, reference in evaluation_descriptions.items():
        validate_dataset_options(
            _describe(reference), field=f"evaluation.{role}", require_split=True
        )
    with distributed(runtime.device) as selected:
        _seed_assembly(runtime.seed)
        prepared = set()
        train = _dataset(
            recipe.dataset,
            "train",
            runtime.seed,
            prepared=prepared,
        )
        info = dataset_info(train)
        vocabulary = info.class_names if info is not None else None
        transform = trainer.settings["loader"].get("train_transform")
        if info is not None and isinstance(transform, Mapping) and "name" in transform:
            # A registered transform can change channels or spatial dimensions.
            shape = (
                (None, None, None)
                if info.input_shape and len(info.input_shape) == 3
                else None
            )
            info = DatasetInfo(
                shape, num_classes=info.num_classes, class_names=vocabulary
            )
        evaluation = {
            role: _dataset(
                spec,
                role,
                runtime.seed,
                vocabulary=vocabulary,
                prepared=prepared,
            )
            for role, spec in (recipe.get("evaluation") or {}).items()
        }
        _seed_assembly(runtime.seed)
        model = _model(recipe.model, info, runtime.resume_from)
        return trainer._run_ready(train, model, evaluation, runtime, selected)
