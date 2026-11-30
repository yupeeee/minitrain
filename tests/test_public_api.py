"""Exercise the independent component APIs and complete recipes offline."""

from __future__ import annotations

import gzip
import json
import struct
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from PIL import Image
from torch import Tensor, nn

import minitrain as mt
from minitrain.cli import main
from minitrain.recipes.io import list_presets
from minitrain.trainers.precision import MixedPrecision


class PublicAPITests(unittest.TestCase):
    def test_seeded_hand_assembly_matches_recipe_yaml_json_and_cli(self) -> None:
        dataset_spec = {
            "name": "dummy",
            "num_samples": 16,
            "shape": [1, 28, 28],
            "targets": {"num_classes": 2},
            "seed": 12,
        }
        model_spec = {"name": "small_cnn", "in_channels": 1, "num_classes": 2}
        trainer_spec = {
            "task": "classification",
            "batch_size": 4,
            "loader": {"validation_fraction": 0.25, "split_seed": 7},
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            torch.manual_seed(17)
            dataset = mt.make_dataset(**dataset_spec)
            model = mt.make_model(**model_spec)
            hand = mt.make_trainer(**trainer_spec).run(
                dataset, model, seed=17, device="cpu"
            )
            recipe = mt.Recipe(
                dataset=dataset_spec,
                model=model_spec,
                trainer=trainer_spec,
                runtime={"seed": 17, "device": "cpu"},
            )
            python = mt.run_recipe(recipe, run_dir=base / "python")
            self.assertEqual(hand.history, python.history)
            for suffix in ("json", "yaml"):
                # JSON is also a valid YAML document.
                filename = base / f"recipe.{suffix}"
                config = recipe.to_dict()
                config["runtime"]["run_dir"] = suffix
                filename.write_text(json.dumps(config), encoding="utf-8")
                if suffix == "json":
                    self.assertEqual(mt.run_recipe(filename).history, hand.history)
                else:
                    self.assertEqual(main([str(filename)]), 0)
                weights = mt.load_model(base / suffix / "last.ckpt")
                torch.testing.assert_close(
                    model.state_dict(), weights.state_dict(), rtol=0, atol=0
                )
            self.assertNotIn("run_dir", recipe.runtime)

    def test_generators_and_vocabulary(self) -> None:
        sphere = mt.make_dataset("sphere", num_samples=8, dim=4, radius=2, seed=1)
        torch.testing.assert_close(sphere.inputs.norm(dim=1), torch.full((8,), 2.0))
        for seed in (1, 2):
            other = mt.make_dataset("sphere", num_samples=8, dim=4, radius=2, seed=seed)
            self.assertEqual(torch.equal(other.inputs, sphere.inputs), seed == 1)
        ellipse = mt.make_dataset("ellipse", num_samples=8, axes=(2, 3), dim=3, seed=1)
        torch.testing.assert_close(
            (ellipse.inputs[:, :2] / torch.tensor([2, 3])).square().sum(1),
            torch.ones(8),
        )
        self.assertFalse(ellipse.inputs[:, 2].any())
        gaussian = mt.make_dataset(
            "gaussian", num_samples=8, dim=2, cov=[[1, 0], [0, 0]], seed=1
        )
        self.assertFalse(gaussian.inputs[:, 1].any())
        grid = mt.make_dataset("grid", bounds=[[0, 2], [-1, 1]], points_per_axis=[2, 3])
        self.assertEqual(
            grid.inputs.tolist(), [[0, -1], [0, 0], [0, 1], [2, -1], [2, 0], [2, 1]]
        )
        dummy = mt.make_dataset(
            "dummy", num_samples=2, shape=[4], targets={"shape": [2, 1]}
        )
        self.assertEqual(dummy[0][1].shape, (2, 1))
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for name in ("train/a", "train/b", "test/b"):
                folder = base / name
                folder.mkdir(parents=True)
                Image.new("L", (28, 28)).save(folder / "image.png")
            train = mt.make_dataset(
                "image_folder", path=base / "train", targets="subfolders", mode="L"
            )
            test = mt.make_dataset(
                "image_folder",
                path=base / "test",
                targets="subfolders",
                mode="L",
                class_names=train.info.class_names,
            )
            self.assertEqual(test[0][1], 1)
            self.assertEqual(test[0][0].shape, (1, 28, 28))

    def test_native_dataset_and_weights_public_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "mnist"
            folder.mkdir()
            (folder / "t10k-images-idx3-ubyte.gz").write_bytes(
                gzip.compress(struct.pack(">4I", 2051, 1, 28, 28) + bytes([128]) * 784)
            )
            (folder / "t10k-labels-idx1-ubyte.gz").write_bytes(
                gzip.compress(struct.pack(">2I", 2049, 1) + bytes([7]))
            )
            data = mt.load_dataset(
                name="mnist", split="test", root=root, download=False
            )
            self.assertEqual(
                (len(data), data[0][1], data.info.input_shape), (1, 7, (1, 28, 28))
            )
            with self.assertRaisesRegex(ValueError, "supports splits"):
                mt.load_dataset("mnist", split="validation", root=root)
            model = nn.Linear(2, 2)
            path = root / "weights.pt"
            torch.save({"weight": torch.zeros(2, 2), "bias": torch.zeros(3)}, path)
            before = model.weight.detach().clone()
            with self.assertRaisesRegex(ValueError, "shape"):
                mt.load_weights(model, path)
            torch.testing.assert_close(model.weight, before)
            torch.save(model.state_dict(), path)
            with self.assertRaisesRegex(ValueError, "no model_spec"):
                mt.load_model(path)
            with patch(
                "minitrain.models.weights.fetch_file", return_value=path
            ) as fetch:
                self.assertIs(
                    mt.load_weights(model, "https://example.test/weights.pt"), model
                )
                fetch.assert_called_once()
            self.assertTrue(mt.load_model("small_cnn", in_channels=1).training)
            with self.assertRaisesRegex(ValueError, "No default published"):
                mt.load_model("small_cnn", in_channels=1, weights="default")

    def test_preset_override_and_reference_cycle(self) -> None:
        self.assertEqual(len(list_presets()), 10)
        load = mt.load_trainer(
            "classification/cifar10-resnet20", epochs=2, optimizer={"name": "adamw"}
        )
        self.assertEqual(load.settings["optimizer"]["name"], "adamw")
        self.assertNotIn("momentum", load.settings["optimizer"])
        self.assertEqual(load.settings["epochs"], 2)
        self.assertIsInstance(
            mt.load_model("classification/mnist-small-cnn"), nn.Module
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loop.yaml"
            path.write_text("model: loop.yaml\ntrainer: loop.yaml\n")
            with self.assertRaisesRegex(ValueError, "Cyclic model reference"):
                mt.load_model(path)
            with self.assertRaisesRegex(ValueError, "Cyclic trainer reference"):
                mt.load_trainer(path)

    def test_prepared_loader_preserves_batches_and_skipped_updates(self) -> None:
        from torch.utils.data import DataLoader

        dataset = mt.make_dataset(
            "dummy", num_samples=8, shape=[2], targets={"num_classes": 2}, seed=13
        )
        loader = DataLoader(dataset, batch_size=2)
        trainer = mt.make_trainer("classification", batch_size=64, max_batches=3)
        update = MixedPrecision.update
        calls = 0

        def skips_first(
            precision: MixedPrecision, *args: Any
        ) -> tuple[bool, Tensor | None]:
            nonlocal calls
            calls += 1
            return (False, None) if calls == 1 else update(precision, *args)

        with patch.object(MixedPrecision, "update", skips_first):
            run = trainer.run(loader, nn.Linear(2, 2), device="cpu")
        self.assertEqual((run.epoch, run.batches, run.updates), (1, 3, 2))
        fresh = trainer.run(loader, nn.Linear(2, 2), device="cpu")
        self.assertEqual((fresh.epoch, fresh.batches, fresh.updates), (1, 3, 3))
        with self.assertRaisesRegex(ValueError, "Global batching"):
            mt.make_trainer("classification", global_batch_size=8).run(
                loader, nn.Linear(2, 2), device="cpu"
            )

    def test_weight_cache_and_recipe_relative_file(self) -> None:
        import hashlib
        from io import BytesIO

        from minitrain._download import fetch_file

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path = base / "weights.pt"
            fresh = mt.make_model("small_cnn", in_channels=1)
            torch.save(fresh.state_dict(), path)
            payload = path.read_bytes()
            response = BytesIO(payload)
            response.headers = {"Content-Length": str(len(payload))}
            cache = base / "cached.pt"
            digest = "sha256:" + hashlib.sha256(payload).hexdigest()
            with patch(
                "minitrain._download.urlopen", return_value=response
            ) as open_url:
                for _ in range(2):
                    self.assertEqual(
                        fetch_file(
                            "https://example.test/weights.pt", cache, digest=digest
                        ).read_bytes(),
                        payload,
                    )
                open_url.assert_called_once()
            (base / "model.yml").write_text(
                "model: {name: small_cnn, in_channels: 1, weights: weights.pt}\n"
            )
            restored = mt.load_model(base / "model.yml")
            self.assertFalse(restored.training)
            self.assertTrue(mt.load_model(base / "model.yml", weights=None).training)
            torch.testing.assert_close(fresh.state_dict(), restored.state_dict())
            with self.assertRaisesRegex(ValueError, "trainer.optimizer.momemtum"):
                mt.Recipe(
                    trainer={
                        "task": "classification",
                        "optimizer": {"name": "sgd", "momemtum": 0.9},
                    }
                )

    def test_recipe_distinguishes_initial_weights_and_resume_state(self) -> None:
        data = {
            "name": "dummy",
            "num_samples": 4,
            "shape": [1, 16, 16],
            "targets": {"num_classes": 10},
            "seed": 7,
        }
        options = {"task": "classification", "optimizer": {"name": "sgd", "lr": 0.0}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = mt.make_model("small_cnn", in_channels=1)
            weights = root / "initial.pt"
            torch.save(model.state_dict(), weights)
            recipe = mt.Recipe(
                dataset=data,
                trainer=options,
                model={"name": "small_cnn", "weights": weights},
            )
            mt.run_recipe(recipe, device="cpu", run_dir=root / "first")
            checkpoint = root / "first" / "last.ckpt"
            torch.testing.assert_close(
                mt.load_model(checkpoint).state_dict(), model.state_dict()
            )
            with self.assertRaisesRegex(
                ValueError, "Choose initial weights or resume_from"
            ):
                mt.run_recipe(recipe, device="cpu", resume_from=checkpoint)
            recipe.model = str(checkpoint)
            run = mt.run_recipe(recipe, device="cpu", run_dir=root / "second")
            self.assertEqual((run.epoch, run.batches, run.updates), (1, 1, 1))
            torch.testing.assert_close(
                mt.load_model(root / "second" / "last.ckpt").state_dict(),
                model.state_dict(),
            )

    def test_folder_recipe_reuses_class_indices_for_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for role in ("train/a", "train/b", "test/b"):
                folder = root / role
                folder.mkdir(parents=True)
                Image.new("L", (16, 16)).save(folder / "example.png")
            recipe = mt.Recipe(
                dataset={
                    "name": "image_folder",
                    "path": root / "train",
                    "mode": "L",
                    "targets": "subfolders",
                },
                model={"name": "small_cnn"},
                trainer={"task": "classification"},
                evaluation={
                    "test": {
                        "name": "image_folder",
                        "path": root / "test",
                        "mode": "L",
                        "targets": "subfolders",
                    }
                },
            )
            run = mt.run_recipe(recipe, device="cpu")
            self.assertIn("test_accuracy", run.history[-1])
            recipe.evaluation.test.class_names = ["b"]
            with self.assertRaisesRegex(
                ValueError, "conflicts with the training vocabulary"
            ):
                mt.run_recipe(recipe, device="cpu")
