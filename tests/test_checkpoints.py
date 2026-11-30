"""Verify checkpoint resume, branching, and training-state parity."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import TensorDataset

from minitrain import make_trainer
from minitrain.trainers.checkpoint import BEST_CHECKPOINT_NAME, CHECKPOINT_NAME
from minitrain.trainers.engine import TrainingRun


class CheckpointTests(unittest.TestCase):
    def test_resumed_training_matches_uninterrupted_training(self) -> None:
        dataset = TensorDataset(
            torch.arange(16).reshape(8, 2).float() / 16, torch.arange(8) % 2
        )

        def fit(
            run_dir: Path, epochs: int, *, resume_from: Path | None = None
        ) -> tuple[nn.Module, TrainingRun]:
            torch.manual_seed(3 if resume_from is None else 42)
            model = nn.Sequential(nn.Dropout(0.25), nn.Linear(2, 2))
            trainer = make_trainer(
                "classification",
                batch_size=4,
                ema_decay=0.9,
                scheduler={"name": "cosine", "decay_steps": 8},
                epochs=epochs,
                checkpoint_every=1,
                keep_checkpoints=1,
            )
            run = trainer.run(
                dataset,
                model,
                device="cpu",
                evaluation=dataset,
                run_dir=run_dir,
                resume_from=resume_from,
            )
            return model, run

        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected_model, expected_run = fit(root / "full", 2)
            resumed = root / "resumed"
            fit(resumed, 1)
            model, run = fit(resumed, 2, resume_from=resumed / CHECKPOINT_NAME)

            self.assertEqual(run.history, expected_run.history)
            self.assertEqual(run.updates, expected_run.updates)
            expected_state = torch.load(
                root / "full" / CHECKPOINT_NAME, weights_only=True
            )
            actual_state = torch.load(resumed / CHECKPOINT_NAME, weights_only=True)
            for key in (
                "model_state",
                "ema_state",
                "optimizer_state",
                "scheduler_state",
            ):
                torch.testing.assert_close(
                    actual_state[key], expected_state[key], rtol=0, atol=0
                )
            for actual, expected in zip(
                model.parameters(), expected_model.parameters()
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertEqual(actual_state["progress"], expected_state["progress"])
            self.assertTrue((resumed / BEST_CHECKPOINT_NAME).is_file())
            self.assertEqual(
                [p.name for p in resumed.glob("epoch-*.ckpt")], ["epoch-0002.ckpt"]
            )
            records = map(
                json.loads, (resumed / "metrics.jsonl").read_text().splitlines()
            )
            self.assertEqual(
                [row["epoch"] for row in records if row["split"] == "validation"],
                [1, 2],
            )

    def test_resume_rejects_changed_settings_before_restoring_weights(self) -> None:
        dataset = TensorDataset(
            torch.arange(16).reshape(8, 2).float(), torch.arange(8) % 2
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            trainer = make_trainer("classification", batch_size=4)
            trainer.run(dataset, nn.Linear(2, 2), run_dir=root, device="cpu")
            with self.assertRaisesRegex(ValueError, "Resume last.ckpt"):
                trainer.run(dataset, nn.Linear(2, 2), run_dir=root, device="cpu")
            candidate = nn.Linear(2, 2)
            before = candidate.weight.detach().clone()
            with self.assertRaisesRegex(ValueError, "Checkpoint settings differ"):
                trainer.run(
                    dataset,
                    candidate,
                    resume_from=root / CHECKPOINT_NAME,
                    device="cpu",
                    seed=5,
                )
            torch.testing.assert_close(candidate.weight, before)
            resumed = make_trainer("classification", batch_size=4, epochs=2)
            branched = resumed.run(
                dataset,
                candidate,
                run_dir=root / "branch",
                resume_from=root / CHECKPOINT_NAME,
                device="cpu",
            )
            self.assertEqual((branched.epoch, branched.batches), (2, 4))
            original = torch.load(root / CHECKPOINT_NAME, weights_only=True)
            self.assertEqual(original["progress"]["epoch"], 1)
