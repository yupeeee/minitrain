"""Run checkpoint evaluators described by YAML or JSON."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from ._registry import Registry
from ._types import Metrics, OptionMapping, Options, PathInput
from .datasets.api import SPLITS
from .datasets.api import data_root as resolve_data_root
from .datasets.api import make_dataset
from .models.api import load_model
from .models.weights import read_checkpoint
from .recipes.io import read_recipe, resolve_path
from .runtime import (
    Runtime,
    distributed,
    is_primary,
    launch_cli,
    require_python_workers,
)
from .tasks.base import local_evaluation
from .trainers.api import make_trainer

_EVALUATORS = Registry("evaluator")
_DISTRIBUTED_EVALUATORS = set()


def register_evaluator(
    name: str,
    evaluator: Callable[..., Mapping[str, Any] | None],
    *,
    distributed: bool = False,
) -> None:
    """Register a checkpoint evaluator.

    The callback receives named checkpoint paths, the run directory, and
    the selected device. Set ``distributed=True`` for a callback that
    coordinates its own ranks.

    Parameters
    ----------
    name : str
        Registered name.
    evaluator : Callable[..., Mapping[str, Any] | None]
        Callback returning JSON-serializable metrics on rank zero. Other
        ranks may return None.
    distributed : bool
        Run the evaluator on every rank when true.
    """
    _EVALUATORS.add(name, evaluator)
    if distributed:
        _DISTRIBUTED_EVALUATORS.add(name)


def _evaluate_task(
    *,
    checkpoints: Mapping[str, Path],
    run_dir: Path,
    device: torch.device,
    dataset: str | OptionMapping,
    task: str = "classification",
    batch_size: int = 32,
    loader: OptionMapping | None = None,
    task_options: OptionMapping | None = None,
    use_ema: bool = True,
) -> Metrics:
    path = checkpoints["model"]
    model = load_model(path, device=device, use_ema=use_ema)
    task_options = dict(task_options or {})
    if task == "generation":
        checkpoint = read_checkpoint(path)
        metadata = checkpoint["task_spec"]["metadata"]
        if metadata.get("prediction_type") != "epsilon":
            raise ValueError(
                "The built-in generation evaluator requires epsilon prediction"
            )
        schedule = metadata["schedule"]
        if any(
            key in task_options and task_options[key] != value
            for key, value in schedule.items()
        ):
            raise ValueError("Use the checkpoint's noise schedule for evaluation")
        task_options.update(schedule)
        task_options.setdefault("fid", {})
    trainer = make_trainer(
        task=task, batch_size=batch_size, loader=loader, task_options=task_options
    )
    spec = {"name": dataset} if isinstance(dataset, str) else dict(dataset)
    if SPLITS.get(spec["name"]) and "split" not in spec:
        raise ValueError("options.dataset.split is required for a partitioned source")
    if SPLITS.get(spec["name"]):
        spec["root"] = resolve_data_root(spec.get("root"))
    dataset = make_dataset(**spec)
    return trainer.evaluate(dataset, model)


def evaluate_recipe(
    reference: PathInput, *, _cli_args: Sequence[str] | None = None
) -> Options | None:
    """Evaluate named checkpoints and write metrics.json to the run directory.

    The request file selects an evaluator and supplies its options.
    Returns the metrics on rank zero and None on the other ranks.

    Parameters
    ----------
    reference : PathInput
        Path to the checkpoint evaluation request file.

    Returns
    -------
    Options | None
        Metrics on rank zero, or None on the other ranks.
    """
    path = Path(reference).expanduser().resolve()
    config = read_recipe(path)
    fields = {"evaluator", "checkpoints", "run_dir", "device", "options", "processes"}
    if not isinstance(config, dict) or config.keys() - fields:
        raise ValueError(
            "Expected evaluator, checkpoints, run_dir, and optional device, processes, and options"
        )
    name = config.get("evaluator")
    if not isinstance(name, str):
        raise ValueError("Provide an evaluator name")
    sources = config.get("checkpoints")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("checkpoints must map names to checkpoint paths")
    output = config.get("run_dir")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (*sources.values(), output)
    ):
        raise ValueError("Provide nonempty checkpoint paths and run_dir")
    if not isinstance(config.get("options", {}), dict):
        raise ValueError("options must be an object")
    paths = {
        key: Path(resolve_path(value, path.parent)) for key, value in sources.items()
    }
    run_dir = Path(resolve_path(output, path.parent))
    evaluator = _EVALUATORS.get(name)
    options = config.get("options", {}).copy()
    if name == "task":
        if "model" not in paths:
            raise ValueError("The task evaluator requires checkpoints.model")
        dataset = options.get("dataset")
        if isinstance(dataset, dict):
            for key in ("root", "path"):
                if key in dataset:
                    dataset[key] = resolve_path(dataset[key], path.parent)
    parallel = name in _DISTRIBUTED_EVALUATORS
    runtime = Runtime(
        device=config.get("device", "auto"), processes=config.get("processes", 1)
    )
    if parallel:
        if _cli_args is not None:
            launch_cli(_cli_args, processes=runtime.processes)
        require_python_workers(runtime)
    elif runtime.processes > 1:
        raise ValueError(f"Evaluator {name!r} does not support processes > 1")

    with distributed(runtime.device) as device:
        if not parallel and not is_primary():
            return None
        run_dir.mkdir(parents=True, exist_ok=True)
        with nullcontext() if parallel else local_evaluation():
            metrics = evaluator(
                checkpoints=paths, run_dir=run_dir, device=device, **options
            )
        if not is_primary():
            return None
        if not isinstance(metrics, Mapping):
            raise ValueError("An evaluator must return a mapping of metrics")
        result = dict(metrics)
        (run_dir / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result


register_evaluator("task", _evaluate_task, distributed=True)
