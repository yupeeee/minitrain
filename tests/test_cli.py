"""Exercise command parsing and the public package surface."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import minitrain
from minitrain.cli import main


class CLITests(unittest.TestCase):
    def test_help_and_public_surface(self) -> None:
        expected = {
            "Recipe",
            "Trainer",
            "TrainingTask",
            "evaluate_recipe",
            "load_dataset",
            "make_dataset",
            "load_model",
            "make_model",
            "load_weights",
            "load_trainer",
            "make_trainer",
            "load_recipe",
            "run_recipe",
            "register_dataset",
            "register_evaluator",
            "register_model",
            "register_task",
            "register_transform",
        }
        self.assertEqual(set(minitrain.__all__), expected)
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["--help"]), 0)
        self.assertIn("classification/mnist-small-cnn", stdout.getvalue())
        self.assertIn("generation/cifar10-unet", stdout.getvalue())

    def test_evaluation_help_describes_request_files(self) -> None:
        stdout = StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["evaluate", "--help"]), 0)
        help_text = stdout.getvalue()
        self.assertIn("YAML/JSON evaluation file", help_text)
        self.assertIn("registers custom components", help_text)
        self.assertNotIn("Bundled preset", help_text)

    def test_training_and_evaluation_requests_have_separate_readers(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.yaml"
            path.write_text("dataset: mnist\n")
            err = StringIO()
            with redirect_stderr(err):
                self.assertEqual(main(["evaluate", str(path)]), 2)
            self.assertIn("evaluator", err.getvalue())
