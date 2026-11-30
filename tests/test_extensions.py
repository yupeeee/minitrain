"""Exercise registered components through distributed CLI runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor

from minitrain.tasks.diffusion import DiffusionTask
from minitrain.trainers.loaders import retain_class, stratified_split

EXTENSION = """
\"\"\"Register offline fixtures for distributed training and evaluation.\"\"\"

from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset

import minitrain
from minitrain._types import DataInput, EvaluationInput, LoaderGroup, OptionMapping
from minitrain.tasks.classification import ClassificationTask
from minitrain.trainers.loaders import prepare_loaders


def dataset(*, root: Path, split: str, size: int) -> TensorDataset:
    count = size
    return TensorDataset(torch.arange(count * 2).float().reshape(count, 2), torch.arange(count) % 2)


def scale(*, divisor: float) -> Callable[[Tensor], Tensor]:
    return lambda values: values / divisor


def scores(*, checkpoints: dict[str, Path], run_dir: Path, device: torch.device) -> dict[str, bool]:
    first = minitrain.load_model(checkpoints["first"], device=device)
    second = minitrain.load_model(checkpoints["second"], device=device)
    return {"agree": bool(torch.equal(first.weight, second.weight))}


minitrain.register_model("toy-linear", nn.Linear)


def loaders(
    dataset: DataInput, *, evaluation: EvaluationInput, batch_size: int,
    loader: OptionMapping, task: ClassificationTask, distributed: bool,
) -> LoaderGroup:
    assert distributed
    return prepare_loaders(dataset, evaluation=evaluation, batch_size=batch_size,
                           loader=loader, task=task, distributed=distributed)

minitrain.register_task("toy-classifier", ClassificationTask, loaders=loaders)
minitrain.register_dataset("toy-pairs", dataset, splits=("train", "test"))
minitrain.register_evaluator("compare", scores)
minitrain.register_transform("scale", scale)
"""

TRAIN = """
model: {name: toy-linear, in_features: 2, out_features: 2}
dataset: {name: toy-pairs, split: train, size: 24}
evaluation:
  validation: {name: toy-pairs, split: test, size: 4}
  test: {name: toy-pairs, split: test, size: 4}
trainer:
  task: toy-classifier
  global_batch_size: 4
  loader:
    train_transform: {name: scale, options: {divisor: 25}}
    eval_transform: {name: scale, options: {divisor: 25}}
  optimizer: {name: adadelta}
  epochs: 3
  max_batches: 8
  best_metric: val_loss
  best_mode: min
runtime: {device: cpu, processes: 2, run_dir: output}
"""


class RecipeExtensionTests(unittest.TestCase):
    def test_distributed_training_and_checkpoint_evaluation_from_yaml(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "recipe_extension.py").write_text(EXTENSION)
            (root / "train.yaml").write_text(TRAIN)
            source = Path(__file__).resolve().parents[1] / "src"
            env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(source)}
            args = [sys.executable, "-m", "minitrain"]

            def cli(*arguments: str) -> None:
                result = subprocess.run(
                    [*args, *arguments, "--extension", "recipe_extension"],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            cli("train.yaml")
            path = root / "output" / "last.ckpt"
            state = torch.load(path, weights_only=True)
            self.assertEqual(
                (
                    state["progress"]["epoch"],
                    state["progress"]["updates"],
                    state["progress"]["batches"],
                ),
                (2, 8, 8),
            )
            self.assertEqual(state["model_spec"]["name"], "toy-linear")
            self.assertIn("val_loss", state["progress"]["history"][-1])
            self.assertIn("test_accuracy", state["progress"]["history"][-1])
            log = (root / "output" / "metrics.jsonl").read_text().splitlines()
            self.assertEqual(
                {json.loads(line)["split"] for line in log},
                {"train", "validation", "test"},
            )

            (root / "train.yaml").write_text(
                TRAIN.replace("max_batches: 8", "max_batches: 9").replace(
                    "run_dir: output", "resume_from: output/last.ckpt"
                )
            )
            cli("train.yaml")
            state = torch.load(path, weights_only=True)
            self.assertEqual(
                (
                    state["progress"]["epoch"],
                    state["progress"]["updates"],
                    state["progress"]["batches"],
                ),
                (3, 9, 9),
            )

            evaluation = (
                "evaluator: task\ndevice: cpu\nrun_dir: scores\n"
                "checkpoints: {model: output/last.ckpt}\n"
                "options: {dataset: {name: toy-pairs, split: test, size: 5}, batch_size: 2}\n"
            )
            (root / "single.yaml").write_text(evaluation)
            (root / "parallel.yaml").write_text(
                evaluation.replace(
                    "run_dir: scores", "run_dir: scores-ddp\nprocesses: 2"
                )
            )
            cli("evaluate", "single.yaml")
            cli("evaluate", "parallel.yaml")
            single = json.loads((root / "scores" / "metrics.json").read_text())
            parallel = json.loads((root / "scores-ddp" / "metrics.json").read_text())
            self.assertEqual(single.keys(), parallel.keys())
            for name in single:
                self.assertAlmostEqual(single[name], parallel[name], places=6)

            (root / "eval.yaml").write_text(
                "evaluator: compare\ndevice: cpu\nrun_dir: report\n"
                "checkpoints: {first: output/last.ckpt, second: output/last.ckpt}\n"
            )
            cli("evaluate", "eval.yaml")
            self.assertEqual(
                json.loads((root / "report" / "metrics.json").read_text()),
                {"agree": True},
            )

    def test_class_subsets_leave_validation_untouched(self) -> None:
        class LabeledDataset:
            targets = [0] * 7 + [1] * 13

            def __len__(self) -> int:
                return len(self.targets)

        dataset = LabeledDataset()
        train, validation = stratified_split(dataset, 6, seed=3)
        self.assertEqual([dataset.targets[i] for i in validation.indices].count(0), 2)
        self.assertFalse(set(train.indices) & set(validation.indices))
        kept = retain_class(train, label=0, fraction=0.4, seed=5)
        self.assertEqual(
            [dataset.targets[train.indices[i]] for i in kept.indices].count(0), 2
        )
        self.assertEqual(
            kept.indices, retain_class(train, label=0, fraction=0.4, seed=5).indices
        )

    def test_diffusion_checkpoint_defaults_and_configured_objective(self) -> None:
        task = DiffusionTask(
            timesteps=8,
            beta_schedule="cosine",
            timestep_sampling="paired",
            loss_reduction="sum_per_example",
        )
        self.assertEqual(
            task.checkpoint_metadata()["schedule"]["beta_schedule"], "cosine"
        )
        observed = []

        def model(noisy: Tensor, times: Tensor) -> Tensor:
            observed.append(times.clone())
            return torch.zeros_like(noisy)

        images = torch.ones(4, 3)
        torch.manual_seed(5)
        loss, count = task.batch_loss(model, images, "cpu")
        torch.manual_seed(5)
        torch.randint(8, (3,))
        expected = torch.randn_like(images).square().sum(1).mean()
        torch.testing.assert_close(loss, expected)
        self.assertEqual(count, 4)
        self.assertEqual(int(observed[0][0] + observed[0][3]), 7)

    def test_registry_enforces_unique_callable_names(self) -> None:
        from minitrain._registry import Registry

        registry = Registry("fixture")

        def identity(value: int) -> int:
            return value

        registry.add("identity", identity)
        self.assertEqual(registry.get("identity")(7), 7)
        self.assertEqual(registry.names(), ("identity",))
        with self.assertRaisesRegex(ValueError, "already registered"):
            registry.add("identity", identity)
        with self.assertRaisesRegex(ValueError, "callable"):
            registry.add("invalid", 2)
        with self.assertRaisesRegex(ValueError, "Available: identity"):
            registry.get("missing")
