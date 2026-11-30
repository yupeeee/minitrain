"""Verify checkpoint evaluation and FID reporting."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset

from minitrain import make_trainer


class ToyDenoiser(nn.Conv2d):
    def forward(self, images: Tensor, timesteps: Tensor) -> Tensor:
        return super().forward(images)


class FakeFID:
    def __init__(self) -> None:
        self.real_batches = []
        self.fake_batches = []
        self.results = []

    def update(self, pixels: Tensor, *, real: bool) -> None:
        assert pixels.dtype == torch.uint8 and pixels.shape[1] == 3
        torch.testing.assert_close(pixels[:, 0], pixels[:, 1])
        (self.real_batches if real else self.fake_batches).append(len(pixels))

    def compute(self) -> Tensor:
        self.results.append(self.fake_batches.copy())
        return torch.tensor(10.0 - len(self.results))

    def reset(self) -> None:
        self.fake_batches.clear()


class FIDTests(unittest.TestCase):
    def test_logs_periodic_fid_and_reuses_the_real_features(self) -> None:
        data = TensorDataset(torch.rand(4, 1, 4, 4), torch.zeros(4, dtype=torch.long))
        recipe = {
            "task": "generation",
            "task_options": {
                "timesteps": 4,
                "fid": {"every": 2, "samples": 3, "batch_size": 2, "steps": 2},
            },
            "epochs": 4,
            "batch_size": 2,
        }
        trainer = make_trainer(**recipe)
        backend = FakeFID()
        with (
            TemporaryDirectory() as temporary,
            patch(
                "minitrain.tasks.metrics._inception_fid",
                return_value=backend,
            ) as factory,
        ):
            directory = Path(temporary)
            run = trainer.run(
                data,
                ToyDenoiser(1, 1, 1),
                device="cpu",
                evaluation=data,
                run_dir=directory,
            )

            factory.assert_called_once()
            self.assertEqual(backend.real_batches, [2, 2])
            self.assertEqual(backend.results, [[2, 1], [2, 1]])
            self.assertEqual(
                [row.get("val_fid") for row in run.history], [None, 9, None, 8]
            )
            with (directory / "metrics.jsonl").open(encoding="utf-8") as source:
                validation_events = [
                    row
                    for row in map(json.loads, source)
                    if row["split"] == "validation"
                ]
            self.assertEqual(
                [row["metrics"]["fid"] for row in validation_events], [9, 8]
            )
            checkpoint = torch.load(directory / "best.ckpt", weights_only=True)
            self.assertEqual(checkpoint["progress"]["best"], 8)
            self.assertFalse((directory / "fid.png").exists())

    def test_enabled_fid_requires_a_validation_loader(self) -> None:
        trainer = make_trainer("generation", task_options={"fid": {}})
        with self.assertRaisesRegex(ValueError, "validation_fraction"):
            trainer.run(torch.rand(4, 1, 4, 4), ToyDenoiser(1, 1, 1), device="cpu")


class EvaluationRecipeTests(unittest.TestCase):
    def test_checkpoint_evaluation_matches_direct_classification(self) -> None:
        import minitrain as mt

        dataset = mt.make_dataset(
            "dummy",
            num_samples=8,
            shape=(1, 16, 16),
            targets={"num_classes": 10},
            seed=2,
        )
        model = mt.make_model("small_cnn", in_channels=1)
        trainer = mt.make_trainer("classification", task_options={"top_k": 3})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer.run(dataset, model, run_dir=root, device="cpu")
            recipe = root / "evaluate.json"
            recipe.write_text(
                json.dumps(
                    {
                        "evaluator": "task",
                        "device": "cpu",
                        "run_dir": "evaluation",
                        "checkpoints": {"model": "last.ckpt"},
                        "options": {
                            "dataset": {
                                "name": "dummy",
                                "num_samples": 8,
                                "shape": [1, 16, 16],
                                "targets": {"num_classes": 10},
                                "seed": 2,
                            },
                            "task_options": {"top_k": 3},
                        },
                    }
                )
            )
            scores = mt.evaluate_recipe(recipe)
            self.assertEqual(scores, trainer.evaluate(dataset, model))
            self.assertEqual(
                scores, json.loads((root / "evaluation" / "metrics.json").read_text())
            )
            self.assertTrue(model.training)

    def test_generation_recipe_reuses_checkpoint_schedule(self) -> None:
        import minitrain as mt

        model = mt.make_model(
            "unet", in_channels=1, width=4, channel_mult=[1], attention_heads=0
        )
        trainer = mt.make_trainer(
            "generation", task_options={"timesteps": 4, "beta_schedule": "cosine"}
        )
        with (
            TemporaryDirectory() as tmp,
            patch("minitrain.tasks.metrics._inception_fid", return_value=FakeFID()),
        ):
            root = Path(tmp)
            trainer.run(torch.rand(4, 1, 4, 4), model, run_dir=root, device="cpu")
            recipe = root / "evaluate.json"
            config = {
                "evaluator": "task",
                "device": "cpu",
                "run_dir": "evaluation",
                "checkpoints": {"model": "last.ckpt"},
                "options": {
                    "task": "generation",
                    "dataset": {
                        "name": "dummy",
                        "num_samples": 4,
                        "shape": [1, 4, 4],
                        "seed": 2,
                    },
                    "task_options": {"fid": {"samples": 2, "steps": 2}},
                },
            }
            recipe.write_text(json.dumps(config))
            self.assertEqual(mt.evaluate_recipe(recipe), {"fid": 9.0})
            config["options"]["task_options"]["timesteps"] = 8
            recipe.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "checkpoint's noise schedule"):
                mt.evaluate_recipe(recipe)


def _generate_samples(shape: tuple[int, ...], *, generator: torch.Generator) -> Tensor:
    return torch.rand(shape, generator=generator)


class MomentFID:
    def __init__(self) -> None:
        for split in ("real", "fake"):
            for stat in ("features_sum", "features_cov_sum", "features_num_samples"):
                setattr(self, f"{split}_{stat}", torch.zeros((), dtype=torch.float64))

    def update(self, pixels: Tensor, *, real: bool) -> None:
        split = "real" if real else "fake"
        features = pixels[:, 0, 0, 0].double()
        getattr(self, f"{split}_features_sum").add_(features.sum())
        getattr(self, f"{split}_features_cov_sum").add_(features.square().sum())
        getattr(self, f"{split}_features_num_samples").add_(len(features))

    def compute(self) -> Tensor:
        real = self.real_features_sum / self.real_features_num_samples
        fake = self.fake_features_sum / self.fake_features_num_samples
        real_variance = (
            self.real_features_cov_sum / self.real_features_num_samples - real.square()
        )
        fake_variance = (
            self.fake_features_cov_sum / self.fake_features_num_samples - fake.square()
        )
        return (real - fake).square() + (
            real_variance.sqrt() - fake_variance.sqrt()
        ).square()

    def reset(self) -> None:
        self.fake_features_sum.zero_()
        self.fake_features_cov_sum.zero_()
        self.fake_features_num_samples.zero_()


def _evaluate_distributed_fid(rank: int, root: Path) -> None:
    from torch import distributed as dist
    from torch.utils.data import DataLoader

    from minitrain.tasks.metrics import FIDEvaluator
    from minitrain.trainers.loaders import shard_evaluation_loader

    dist.init_process_group(
        "gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=2
    )
    try:
        images = torch.linspace(0, 1, 5 * 16).reshape(5, 1, 4, 4)
        loader = shard_evaluation_loader(DataLoader(images, batch_size=2))
        if loader is None:
            raise RuntimeError("Expected a sharded evaluation loader")
        evaluator = FIDEvaluator(samples=5, batch_size=2, seed=4)
        with patch(
            "minitrain.tasks.metrics._inception_fid", return_value=MomentFID()
        ) as factory:
            scores = [
                evaluator.evaluate(loader, _generate_samples, torch.device("cpu"))
                for _ in range(2)
            ]
            factory.assert_called_once()
        (root / f"rank-{rank}.json").write_text(json.dumps(scores))
    finally:
        dist.destroy_process_group()


class DistributedFIDTests(unittest.TestCase):
    def test_distributed_fid_merges_uneven_batches_and_reuses_real_statistics(
        self,
    ) -> None:
        from torch.utils.data import DataLoader

        from minitrain.tasks.metrics import FIDEvaluator

        images = torch.linspace(0, 1, 5 * 16).reshape(5, 1, 4, 4)
        loader = DataLoader(images, batch_size=2)
        evaluator = FIDEvaluator(samples=5, batch_size=2, seed=4)
        with patch("minitrain.tasks.metrics._inception_fid", return_value=MomentFID()):
            expected = evaluator.evaluate(
                loader, _generate_samples, torch.device("cpu")
            )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.multiprocessing.spawn(
                _evaluate_distributed_fid, args=(root,), nprocs=2
            )
            for rank in range(2):
                scores = json.loads((root / f"rank-{rank}.json").read_text())
                self.assertEqual(scores, [expected, expected])
