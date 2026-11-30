"""Verify preset resolution and recipe validation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from minitrain import Recipe, load_recipe, load_trainer
from minitrain.recipes.io import list_presets


class RecipeTests(unittest.TestCase):
    def test_presets_are_complete_and_extractable(self) -> None:
        self.assertEqual(len(list_presets()), 10)
        for reference in list_presets():
            with self.subTest(reference=reference):
                recipe = load_recipe(reference)
                self.assertEqual(recipe.trainer.task, reference.split("/")[0])
                self.assertEqual(
                    load_trainer(reference).settings["epochs"], recipe.trainer.epochs
                )

    def test_from_dict_is_independent_and_json_yaml_share_validation(self) -> None:
        mapping = {"trainer": {"task": "classification", "epochs": 2}}
        recipe = Recipe.from_dict(mapping)
        recipe.trainer.epochs = 3
        self.assertEqual(mapping["trainer"]["epochs"], 2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in (".yaml", ".json"):
                path = root / f"policy{suffix}"
                path.write_text(json.dumps(recipe.to_dict()))
                self.assertEqual(load_recipe(path).to_dict(), recipe.to_dict())
                self.assertEqual(load_trainer(path).settings["epochs"], 3)

    def test_rejects_duplicate_keys_and_unknown_options(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.yml"
            for content, expected in (
                ("trainer: {epochs: 1, epochs: 2}", "Duplicate"),
                ("trainer: {task: classification, epocs: 1}", "trainer.epocs"),
                (
                    "trainer: {task: classification, optimizer: {name: sgd, momemtum: 0.9}}",
                    "trainer.optimizer.momemtum",
                ),
                ("experiment: {}", "experiment"),
            ):
                with self.subTest(expected=expected):
                    path.write_text(content)
                    with self.assertRaisesRegex(ValueError, expected):
                        load_recipe(path)

    def test_experiment_paths_resolve_relative_to_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "experiment.yaml"
            path.write_text(
                "dataset: {name: mnist, root: cache}\nmodel: {name: small_cnn, weights: model.pt}\n"
                "trainer: {task: classification}\nruntime: {run_dir: runs}\n"
            )
            recipe = load_recipe(path)
            self.assertEqual(recipe.dataset.root, str(root / "cache"))
            self.assertEqual(recipe.model.weights, str(root / "model.pt"))
            self.assertEqual(recipe.runtime.run_dir, str(root / "runs"))
