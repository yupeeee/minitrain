"""Verify model construction, inference, and checkpoint loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from minitrain import load_model, load_weights, make_model, make_trainer
from minitrain.models.api import model_config


class ModelLoadingTests(unittest.TestCase):
    def test_registered_models_round_trip_through_training_checkpoint(self) -> None:
        images = torch.rand(2, 1, 28, 28)
        labeled = TensorDataset(images, torch.arange(2))
        specs = {
            "small_cnn": {},
            "convnet": {"channels": (4, 8)},
            "resnet": {"width": 4, "blocks": (1, 1, 1)},
            "vit": {"image_size": 28, "dim": 8, "heads": 2, "depth": 1},
            "unet": {
                "width": 8,
                "channel_mult": (1, 2),
                "res_blocks": 1,
                "attention_heads": 0,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, options in specs.items():
                with self.subTest(name=name):
                    model = make_model(name, in_channels=1, **options)
                    generation = name == "unet"
                    task = "generation" if generation else "classification"
                    run = Path(directory) / name
                    trainer = make_trainer(task, batch_size=2, ema_decay=0.9)
                    trainer.run(
                        images if generation else labeled,
                        model,
                        device="cpu",
                        run_dir=run,
                    )
                    path = run / "last.ckpt"
                    checkpoint = torch.load(path, weights_only=True)
                    ema = load_model(path)
                    raw = load_model(path, use_ema=False)
                    self.assertFalse(ema.training)
                    self.assertEqual(model_config(raw), model_config(model))
                    torch.testing.assert_close(
                        ema.state_dict(), checkpoint["ema_state"]
                    )
                    inputs = (
                        (images, torch.zeros(2, dtype=torch.long))
                        if generation
                        else (images,)
                    )
                    model.eval()
                    torch.testing.assert_close(raw(*inputs), model(*inputs))

    def test_plain_module_checkpoint_supplies_weights(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Linear(2, 2)
            data = TensorDataset(torch.ones(2, 2), torch.arange(2))
            make_trainer("classification").run(
                data, model, device="cpu", run_dir=directory
            )
            path = Path(directory) / "last.ckpt"
            with self.assertRaisesRegex(ValueError, "model_spec"):
                load_model(path)
            restored = load_weights(nn.Linear(2, 2), path)
            self.assertTrue(restored.training)
            torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_artifact_kind_determines_the_reader(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            state = make_model("small_cnn", in_channels=1).state_dict()
            for suffix in (".ckpt", ".pt", ""):
                torch.save(state, path / f"weights{suffix}")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                load_model(path / "weights.ckpt")
            with self.assertRaisesRegex(ValueError, "model_spec"):
                load_model(path / "weights.pt")
            with self.assertRaisesRegex(ValueError, "artifact kind"):
                load_model(path / "weights")

    def test_alternate_tokenizers_and_classifier_stages_preserve_batch_shape(
        self,
    ) -> None:
        x = torch.rand(2, 1, 28, 28)
        for name, options in (
            (
                "vit",
                {
                    "image_size": 28,
                    "conv_layers": 2,
                    "pooling": "attention",
                    "positional_embedding": False,
                    "dim": 8,
                    "heads": 2,
                },
            ),
            (
                "resnet",
                {
                    "width": 4,
                    "stage_widths": [8, 12],
                    "stage_strides": [1, 2],
                    "blocks": [1, 2],
                    "stem_pool": True,
                    "preactivation": True,
                    "dropout": 0.1,
                },
            ),
            (
                "convnet",
                {
                    "channels": [4, 8],
                    "pool_after": [1],
                    "head_grid": 2,
                    "hidden": [4],
                    "feature_dropout": 0.1,
                    "head_dropout": 0.1,
                },
            ),
        ):
            with self.subTest(model=name):
                model = make_model(name, in_channels=1, num_classes=3, **options)
                scores = model(x)
                self.assertEqual(scores.shape, (2, 3))
                scores.sum().backward()
                self.assertTrue(
                    all(param.grad is not None for param in model.parameters())
                )
