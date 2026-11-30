"""Run the training loop and evaluate named splits."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import islice
from time import perf_counter
from typing import Any

import torch
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .._types import DeviceInput, EvaluationLoaders, Metrics, OptionMapping, Options
from ..models.api import model_config
from ..models.weights import apply_weights
from ..recipes.schema import plain
from ..runtime import Runtime, is_distributed, is_primary
from ..tasks.base import TrainingTask, evaluate_split, synchronize_evaluation_model
from .checkpoint import (
    capture_rng,
    improves,
    read_resume,
    resolve_run_paths,
    restore_rng,
    save_epoch,
)
from .ema import EMA
from .loaders import shard_evaluation_loader
from .optim import make_optimizer, make_scheduler
from .precision import MixedPrecision
from .reporting import MetricLog, TrainingProgress


@dataclass
class TrainingRun:
    """Summarize a completed training run.

    ``epoch`` counts completed epochs, ``updates`` counts successful optimizer
    steps, and ``batches`` counts consumed training batches. ``history`` holds
    one dictionary of metrics per completed epoch.

    Parameters
    ----------
    epoch : int
        Completed epoch count.
    updates : int
        Successful optimizer update count.
    history : list[dict[str, int | float]]
        Metric records for completed epochs.
    batches : int
        Consumed training batch count.
    """

    epoch: int = 0
    updates: int = 0
    history: list[dict[str, int | float]] = field(default_factory=list)
    batches: int = 0


def _training_metrics(totals: Tensor) -> tuple[Metrics, float]:
    if is_distributed():
        dist.all_reduce(totals)
    loss, count, correct, classified, grad_norm, grad_count = totals.tolist()
    if not count:
        raise ValueError("The training loader is empty")
    metrics = {"loss": loss / count}
    if classified:
        metrics["accuracy"] = correct / classified
    if grad_count:
        metrics["grad_norm"] = grad_norm / grad_count
    return metrics, count


def fit(
    task: TrainingTask,
    model: nn.Module,
    train_loader: DataLoader[Any],
    *,
    validation_loader: DataLoader[Any] | None = None,
    evaluation_loaders: EvaluationLoaders | None = None,
    settings: OptionMapping,
    runtime: Runtime,
    device: DeviceInput,
) -> TrainingRun:
    selection = (
        (settings["best_metric"], settings["best_mode"])
        if settings["best_metric"] is not None
        else task.checkpoint_metric
    )
    if task.requires_validation and validation_loader is None:
        raise ValueError("This training task requires a validation loader")
    evaluation_loaders = dict(evaluation_loaders or {})
    for name in evaluation_loaders:
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name in ("train", "val", "validation")
        ):
            raise ValueError(f"Invalid extra evaluation split {name!r}")
    if selection is not None and any(
        selection[0].startswith(f"{name}_") for name in evaluation_loaders
    ):
        raise ValueError("Checkpoint selection must use training or validation metrics")
    device = torch.device(device)
    model.to(device)
    precision = MixedPrecision(settings["precision"], device)
    forward = torch.compile(model) if settings["compile_model"] else model
    if is_distributed():
        device_ids = [device.index] if device.type == "cuda" else None
        forward = DistributedDataParallel(forward, device_ids=device_ids)
    all_evaluation = {"validation": validation_loader, **evaluation_loaders}
    shards = {
        name: shard_evaluation_loader(loader)
        for name, loader in all_evaluation.items()
        if loader is not None and is_distributed() and task.distributed_evaluation
    }
    parallel_evaluation = any(loader is not None for loader in shards.values())
    optimizer = make_optimizer(model.parameters(), settings["optimizer"])
    scheduler, stepping = make_scheduler(optimizer, settings["scheduler"])
    ema = (
        EMA(model, settings["ema_decay"])
        if (is_primary() or parallel_evaluation) and settings["ema_decay"] is not None
        else None
    )
    run = TrainingRun()
    best = None
    architecture = model_config(model)

    def checkpoint_value(value: Any) -> Any:
        if callable(value):
            function = value if hasattr(value, "__qualname__") else type(value)
            return {"callable": f"{function.__module__}.{function.__qualname__}"}
        if isinstance(value, dict):
            return {key: checkpoint_value(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [checkpoint_value(item) for item in value]
        return value

    def describe_loader(loader: DataLoader[Any] | None) -> Options | None:
        if loader is None:
            return None
        sampler = loader.sampler
        return {
            "batch_size": loader.batch_size,
            "drop_last": loader.drop_last,
            "workers": loader.num_workers,
            "sampler": type(sampler).__qualname__,
            "sampler_seed": getattr(sampler, "seed", None),
            "sampler_shuffle": getattr(sampler, "shuffle", None),
        }

    task_spec = checkpoint_value(
        {
            "name": settings["task"],
            "options": settings["task_options"],
            "metadata": task.checkpoint_metadata(),
        }
    )
    resume_settings = {
        "optimizer": plain(settings["optimizer"]),
        "scheduler": plain(settings["scheduler"]),
        "loader": checkpoint_value(settings["loader"]),
        "loaders": {
            name: describe_loader(loader)
            for name, loader in {
                "train": train_loader,
                "validation": validation_loader,
                **evaluation_loaders,
            }.items()
        },
        "batch_size": settings["batch_size"],
        "global_batch_size": settings["global_batch_size"],
        "ema_decay": settings["ema_decay"],
        "grad_clip": settings["grad_clip"],
        "compile_model": settings["compile_model"],
        "precision": precision.name,
        "seed": runtime.seed,
    }
    run_dir, resume_from, same_run = resolve_run_paths(
        runtime.run_dir, runtime.resume_from
    )
    if resume_from is not None:
        state = read_resume(resume_from, resume_settings, selection, same_run=same_run)
        saved_task = state["task_spec"]
        if any(saved_task[key] != task_spec[key] for key in ("name", "options")):
            raise ValueError("Checkpoint task_spec differs from the supplied task")
        task.validate_checkpoint_metadata(saved_task["metadata"])
        if state["model_spec"] != architecture:
            raise ValueError(
                "Checkpoint model_spec differs from the supplied architecture"
            )
        restore_rng(
            state["rng_state"],
            device,
            train_loader,
            validation_loader,
            evaluation_loaders,
        )
        apply_weights(model, state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler_state"])
        precision.load_state_dict(state["scaler_state"])
        if ema is not None:
            ema.load_state_dict(state["ema_state"])
        previous = state["progress"]
        run = TrainingRun(
            previous["epoch"],
            previous["updates"],
            previous["history"],
            previous["batches"],
        )
        best = previous["best"] if same_run else None
        del state
    log = (
        MetricLog(run_dir, run.epoch) if is_primary() and run_dir is not None else None
    )
    step_logging = run_dir is not None and settings["log_every"] > 0

    with TrainingProgress(
        train_loader, settings["epochs"], run, settings["max_batches"]
    ) as progress:
        for epoch in range(run.epoch, settings["epochs"]):
            batches = train_loader
            if settings["max_batches"] is not None:
                remaining = settings["max_batches"] - run.batches
                if remaining <= 0:
                    break
                batches = islice(train_loader, remaining)
            progress.start_epoch(epoch + 1)
            sampler = train_loader.sampler
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            forward.train()
            totals = torch.zeros(6, dtype=torch.float64, device=device)
            previous = totals.clone()
            window_start = perf_counter()
            pending_window = False
            learning_rates = []

            def log_window() -> None:
                metrics, count = _training_metrics(totals - previous)
                if log is not None:
                    metrics["examples_per_second"] = count / max(
                        perf_counter() - window_start, 1e-9
                    )
                    metrics["lr"] = learning_rates
                    log.write("step", "train", epoch + 1, run.updates, metrics)

            for batch in batches:
                run.batches += 1
                optimizer.zero_grad(set_to_none=True)
                with precision.autocast():
                    loss, count, correct = task.training_batch(forward, batch, device)
                if step_logging:
                    learning_rates = [
                        float(group["lr"]) for group in optimizer.param_groups
                    ]
                stepped, norm = precision.update(
                    loss, optimizer, model, settings["grad_clip"]
                )
                if stepped:
                    run.updates += 1
                    if stepping == "update":
                        scheduler.step()
                    if ema is not None:
                        ema.update(model)
                    if norm is not None:
                        totals[4] += norm
                        totals[5] += 1
                totals[0] += loss.detach().double() * count
                totals[1] += count
                if correct is not None:
                    totals[2] += correct
                    totals[3] += count
                pending_window = True
                if (
                    step_logging
                    and stepped
                    and run.updates % settings["log_every"] == 0
                ):
                    log_window()
                    previous.copy_(totals)
                    window_start = perf_counter()
                    pending_window = False
                progress.advance(run.updates, totals)
            if step_logging and pending_window:
                log_window()
            train_metrics, _ = _training_metrics(totals)
            if stepping == "epoch":
                scheduler.step()
            run.epoch = epoch + 1
            metrics = {"epoch": run.epoch}
            metrics.update(
                {f"train_{name}": value for name, value in train_metrics.items()}
            )
            extra_scores = {}
            validation_scores = {}
            evaluation_model = ema.model if ema is not None else model
            if run.epoch % task.evaluation_every == 0:
                if parallel_evaluation:
                    synchronize_evaluation_model(
                        evaluation_model, include_parameters=ema is not None
                    )
                for name, loader in all_evaluation.items():
                    if loader is None:
                        continue
                    scores = evaluate_split(
                        task,
                        evaluation_model,
                        loader,
                        device,
                        sharded=shards.get(name),
                        synchronize=False,
                    )
                    if name == "validation":
                        validation_scores = scores
                        prefix = "val"
                    else:
                        extra_scores[name] = scores
                        prefix = name
                    metrics.update(
                        {f"{prefix}_{key}": value for key, value in scores.items()}
                    )
            if is_primary() and run_dir is not None:
                task.save_previews(evaluation_model, device, run.epoch, run_dir)
            run.history.append(metrics)
            progress.finish_epoch(metrics)

            if log is not None:
                log.write("epoch", "train", run.epoch, run.updates, train_metrics)
                if validation_scores:
                    log.write(
                        "epoch", "validation", run.epoch, run.updates, validation_scores
                    )
                for name, scores in extra_scores.items():
                    if scores:
                        log.write("epoch", name, run.epoch, run.updates, scores)
            if run_dir is not None:
                rng = capture_rng(
                    device, train_loader, validation_loader, evaluation_loaders
                )
            if log is not None:
                improved = improves(metrics, selection, best)
                if improved:
                    best = metrics[selection[0]]
                save_epoch(
                    run_dir,
                    {
                        "model_spec": architecture,
                        "model_state": model.state_dict(),
                        "ema_state": ema.state_dict() if ema is not None else None,
                        "task_spec": task_spec,
                        "settings": resume_settings,
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": (
                            scheduler.state_dict() if scheduler is not None else None
                        ),
                        "scaler_state": precision.state_dict(),
                        "progress": {
                            "epoch": run.epoch,
                            "updates": run.updates,
                            "batches": run.batches,
                            "history": run.history,
                            "selection": selection,
                            "best": best,
                        },
                        "rng_state": rng,
                    },
                    improved=improved,
                    interval=settings["checkpoint_every"],
                    keep=settings["keep_checkpoints"],
                )
    return run
