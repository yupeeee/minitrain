"""Reject invalid options and malformed artifacts at public boundaries."""

from __future__ import annotations

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn

import minitrain as mt
from minitrain.diffusion import NoiseSchedule, sample
from minitrain.diffusion.sampling import sampling_times


class InvalidOptionsTests(unittest.TestCase):
    def test_dataset_options_fail_with_actionable_errors(self) -> None:
        cases = (
            ("sphere", {"num_samples": 0, "dim": 3}, "positive integers"),
            ("sphere", {"num_samples": 2, "dim": 2, "radius": 0}, "radius"),
            ("ellipse", {"num_samples": 2, "axes": [1, 2], "dim": 1}, "ellipse"),
            (
                "gaussian",
                {"num_samples": 2, "dim": 2, "cov": [[1, 0], [1, 1]]},
                "symmetric",
            ),
            (
                "gaussian",
                {"num_samples": 2, "dim": 2, "cov": [[1, 0], [0, -1]]},
                "semidefinite",
            ),
            ("gaussian", {"num_samples": 2, "dim": 2, "mean": [0]}, "length dim"),
            ("grid", {"bounds": [[0, 1]], "points_per_axis": [2, 3]}, "each axis"),
            ("grid", {"bounds": [[1, 0]], "points_per_axis": 2}, "ordered"),
            (
                "dummy",
                {"num_samples": 2, "shape": [2], "targets": {"label": 1}},
                "targets",
            ),
        )
        for name, options, message in cases:
            with self.subTest(name=name, options=options):
                with self.assertRaisesRegex(ValueError, message):
                    mt.make_dataset(name, **options)

    def test_model_options_report_invalid_shapes_and_channels(self) -> None:
        cases = (
            ("convnet", {"channels": []}, "positive"),
            ("convnet", {"pool_after": [3]}, "indices"),
            ("convnet", {"head_grid": 0}, "head_grid"),
            ("resnet", {"dropout": 0.1}, "preactivation"),
            ("resnet", {"stage_widths": [16]}, "per stage"),
            ("resnet", {"stem_kernel": 2}, "odd"),
            ("vit", {"image_size": 29}, "multiple"),
            ("vit", {"dim": 15, "heads": 2}, "divisible"),
            ("vit", {"pooling": "mean"}, "pooling"),
            ("unet", {"res_blocks": [1]}, "depth"),
            ("unet", {"attention_levels": [3]}, "index"),
            ("unet", {"attention_heads": 3}, "divide"),
            ("unet", {"initialization": "other"}, "initialization"),
        )
        for name, options, message in cases:
            with self.subTest(name=name, options=options):
                with self.assertRaisesRegex(ValueError, message):
                    mt.make_model(name, in_channels=1, **options)
        model = mt.make_model("vit", in_channels=1)
        with self.assertRaisesRegex(ValueError, "32x32"):
            model(torch.zeros(1, 1, 28, 28))

    def test_optimizer_and_training_options_fail_early(self) -> None:
        cases = (
            ({"epochs": 0}, "epochs"),
            ({"global_batch_size": 4, "batch_size": 2}, "batch_size"),
            ({"batch_size": 0}, "batch_size"),
            ({"checkpoint_every": -1}, "checkpoint_every"),
            ({"best_metric": "test_loss", "best_mode": "min"}, "best_metric"),
            ({"best_metric": "val_loss"}, "best_mode"),
            ({"precision": "double"}, "precision"),
            ({"compile_model": "yes"}, "compile_model"),
            ({"ema_decay": 1.0}, "ema_decay"),
            ({"grad_clip": 0.0}, "grad_clip"),
            ({"loader": {"batchsize": 2}}, "loader.batchsize"),
            ({"optimizer": {"name": "unknown"}}, "optimizer.name"),
            ({"scheduler": {"name": "step", "step_size": 0}}, "step_size"),
            ({"scheduler": {"name": "step", "step_size": 2, "gamma": 2}}, "gamma"),
            ({"scheduler": {"name": "warmup", "warmup_steps": -1}}, "warmup_steps"),
            ({"scheduler": {"name": "cosine", "decay_steps": 0}}, "decay_steps"),
            (
                {"scheduler": {"name": "cosine", "decay_steps": 8, "lr_floor": -1}},
                "lr_floor",
            ),
        )
        for options, message in cases:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    mt.make_trainer("classification", **options)

    def test_recipe_validates_edited_and_nested_sections(self) -> None:
        for config, message in (
            ({"trainer": []}, "trainer"),
            ({"trainer": {"epochs": 1}}, "trainer.task"),
            ({"trainer": {"task": "classification", "loader": 2}}, "trainer.loader"),
            ({"runtime": {"devices": 1}}, "runtime.devices"),
            ({"evaluation": []}, "evaluation"),
            ({"evaluation": {"train": "mnist"}}, "evaluation role"),
            ({"evaluation": {"test": {"split": "test"}}}, "evaluation.test"),
        ):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, message):
                    mt.Recipe.from_dict(config)
        recipe = mt.Recipe(trainer={"task": "classification"})
        with self.assertRaisesRegex(ValueError, "dataset"):
            mt.run_recipe(recipe)
        recipe.update(dataset="mnist", model={"name": "small_cnn", "in_channels": 3})
        recipe.dataset = {"name": "mnist", "split": "typo"}
        with self.assertRaisesRegex(ValueError, "dataset.split"):
            mt.run_recipe(recipe)

    def test_sampler_validates_options_and_tensor_shapes(self) -> None:
        for options, message in (
            ({"method": "other"}, "method"),
            ({"spacing": "other"}, "spacing"),
            ({"eta": -1}, "eta"),
            ({"steps": 11}, "steps"),
            ({"ddpm_variance": "other"}, "variance"),
            ({"ddpm_mean": "other"}, "mean"),
            ({"ddpm_mean": "epsilon"}, "require method=ddpm"),
        ):
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, message):
                    sampling_times(10, **({"method": "ddim"} | options))
        for options in (
            {"timesteps": 0},
            {"beta_schedule": "other"},
            {"beta_end": 1.0},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    NoiseSchedule(**options)

        class BadDenoiser(nn.Module):
            def forward(self, images: Tensor, timesteps: Tensor) -> Tensor:
                return images[..., :1]

        model = BadDenoiser().train()
        with self.assertRaisesRegex(ValueError, "output must match"):
            sample(model, (1, 2, 2), steps=1)
        self.assertTrue(model.training)
        with self.assertRaisesRegex(ValueError, "initial_noise"):
            sample(model, (1, 2, 2), initial_noise=torch.zeros(1, 2, 3), steps=1)
        with self.assertRaisesRegex(ValueError, "shape"):
            sample(model, (1, 0), steps=1)

    def test_checkpoint_reader_rejects_malformed_sections(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = mt.make_model("small_cnn", in_channels=1)
            data = mt.make_dataset(
                "dummy",
                num_samples=2,
                shape=(1, 16, 16),
                targets={"num_classes": 10},
                seed=4,
            )
            mt.make_trainer("classification").run(
                data, model, run_dir=root, device="cpu"
            )
            original = torch.load(root / "last.ckpt", weights_only=True)
            for key, value in (
                ("model_spec", {"name": "small_cnn", "weights": "wrong.pt"}),
                ("model_state", {"layer": 3}),
                ("ema_state", 1),
                ("task_spec", {"name": 23, "options": {}, "metadata": {}}),
                ("settings", []),
                ("scheduler_state", 4),
                ("progress", original["progress"] | {"updates": -1}),
                ("progress", original["progress"] | {"selection": ["x", "max"]}),
                ("rng_state", {"world_size": 3, "ranks": []}),
            ):
                with self.subTest(key=key, value=value):
                    payload = deepcopy(original)
                    payload[key] = value
                    path = root / "bad.ckpt"
                    torch.save(payload, path)
                    with self.assertRaisesRegex(ValueError, key):
                        mt.load_model(path)
