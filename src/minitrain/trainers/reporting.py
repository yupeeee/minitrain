"""Report progress and save metrics and sample grids."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping
from math import ceil, isfinite, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import TYPE_CHECKING, Any

from torch import Tensor
from tqdm import tqdm

from .._types import OptionMapping, PathInput
from ..runtime import is_primary

if TYPE_CHECKING:
    from .engine import TrainingRun


class TrainingProgress:
    def __init__(
        self,
        loader: Iterable[Any],
        epochs: int,
        run: TrainingRun,
        max_batches: int | None = None,
    ) -> None:
        self.bar = None
        self.epochs = epochs
        self.epoch = min(run.epoch, epochs)
        self.step = run.updates
        last = run.history[-1] if run.history else {}
        self.train_loss = last.get("train_loss")
        self.eval_loss = last.get("val_loss")
        self.next_refresh = 0.0
        self.log = None
        if is_primary():
            try:
                batches = len(loader)
            except TypeError:
                batches = None
            total = None if batches is None else batches * epochs
            initial = 0 if batches is None else batches * self.epoch
            if max_batches is not None:
                initial = min(run.batches, max_batches)
                total = (
                    max_batches
                    if batches is None
                    else min(max_batches, run.batches + batches * (epochs - self.epoch))
                )
            if sys.stderr.isatty():
                self.bar = tqdm(
                    total=total,
                    initial=initial,
                    unit="batch",
                    dynamic_ncols=True,
                    bar_format="[{elapsed}<{remaining}] {desc} |{bar}|",
                    desc=self._description(),
                )
            else:
                self.log = sys.stderr
                self.total = total
                self.batches = self.initial = initial
                self.started = perf_counter()
                self.next_refresh = self.started + 30
                self.last_line = None
                self._write_log(self.started)

    def _write_log(self, now: float) -> None:
        elapsed = now - self.started
        rate = (self.batches - self.initial) / elapsed if elapsed > 0 else None
        line = tqdm.format_meter(
            self.batches,
            self.total,
            elapsed,
            rate=rate,
            ncols=100,
            ascii=True,
            prefix=self._description(),
            bar_format="[{elapsed}<{remaining}] {desc} |{bar}| {n_fmt}/{total_fmt}",
        )
        if line != self.last_line:
            print(line, file=self.log, flush=True)
            self.last_line = line

    def __enter__(self) -> TrainingProgress:
        return self

    def __exit__(self, *_: object) -> None:
        if self.log is not None:
            self._write_log(perf_counter())
        if self.bar is not None:
            self.bar.close()

    def _fields(self) -> dict[str, str | int]:
        return {
            "epoch": f"{self.epoch}/{self.epochs}",
            "step": self.step,
            "train_loss": "-" if self.train_loss is None else f"{self.train_loss:.4f}",
            "eval_loss": "-" if self.eval_loss is None else f"{self.eval_loss:.4f}",
        }

    def _description(self) -> str:
        return " ".join(f"{key}={value}" for key, value in self._fields().items())

    def start_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        if self.bar is not None:
            self.next_refresh = 0.0
            self.bar.set_description_str(self._description(), refresh=False)

    def advance(self, step: int, totals: Tensor) -> None:
        if self.bar is None and self.log is None:
            return
        self.step = step
        now = perf_counter()
        if self.log is not None:
            self.batches += 1
        if now >= self.next_refresh:
            loss_sum, count = totals[:2].tolist()
            if count:
                self.train_loss = loss_sum / count
            if self.bar is not None:
                self.bar.set_description_str(self._description(), refresh=False)
            else:
                self._write_log(now)
            self.next_refresh = now + (0.5 if self.bar is not None else 30)
        if self.bar is not None:
            self.bar.update()

    def finish_epoch(self, metrics: Mapping[str, int | float]) -> None:
        if self.bar is None and self.log is None:
            return
        self.train_loss = metrics["train_loss"]
        self.eval_loss = metrics.get("val_loss", self.eval_loss)
        if self.bar is not None:
            self.bar.set_description_str(self._description())


class MetricLog:
    def __init__(self, run_dir: PathInput, completed_epoch: int) -> None:
        directory = Path(run_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "metrics.jsonl"
        if self.path.exists():
            self._trim(completed_epoch)

    def _trim(self, completed_epoch: int) -> None:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self.path.parent,
            delete=False,
        ) as output:
            temporary = Path(output.name)
            try:
                with self.path.open(encoding="utf-8") as source:
                    for line in source:
                        try:
                            event = json.loads(line)
                        except json.JSONDecodeError:
                            break
                        if event["epoch"] <= completed_epoch:
                            output.write(line)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)

    def write(
        self, scope: str, split: str, epoch: int, update: int, metrics: OptionMapping
    ) -> None:
        metrics = {
            name: (None if isinstance(value, float) and not isfinite(value) else value)
            for name, value in metrics.items()
        }
        event = dict(
            scope=scope, split=split, epoch=epoch, update=update, metrics=metrics
        )
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event) + "\n")


def save_sample_grid(images: Tensor, path: PathInput) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    images = images.detach().cpu().float().permute(0, 2, 3, 1).numpy()
    columns = ceil(sqrt(len(images)))
    rows = ceil(len(images) / columns)
    figure = Figure(figsize=(2 * columns, 2 * rows))
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.set_axis_off()
        if index < len(images):
            image = images[index]
            if image.shape[-1] == 1:
                axis.imshow(image[..., 0], cmap="gray", vmin=0, vmax=1)
            else:
                axis.imshow(image)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", pad_inches=0)
