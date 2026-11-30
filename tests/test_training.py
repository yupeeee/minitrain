"""Verify training options, progress reporting, and artifacts."""

from __future__ import annotations

import json
import unittest
import warnings
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset
from tqdm import tqdm as tqdm_class

from minitrain import make_trainer
from minitrain.trainers import TrainingRun
from minitrain.trainers.reporting import TrainingProgress, save_sample_grid


class TrainingProgressTests(unittest.TestCase):
    def test_one_bar_displays_both_losses_for_the_full_run(self) -> None:
        data = TensorDataset(torch.ones(4, 2), torch.tensor([0, 1, 0, 1]))
        with (
            patch("minitrain.trainers.reporting.sys.stderr.isatty", return_value=True),
            patch("minitrain.trainers.reporting.tqdm") as tqdm,
        ):
            bar = tqdm.return_value
            bar.disable = False
            run = make_trainer(
                "classification", epochs=2, batch_size=2, log_every=0
            ).run(
                data,
                nn.Linear(2, 2),
                device="cpu",
                evaluation=data,
            )

        tqdm.assert_called_once()
        self.assertEqual(tqdm.call_args.kwargs["total"], 4)
        self.assertEqual(bar.update.call_count, 4)
        bar.close.assert_called_once()
        description = bar.set_description_str.call_args.args[0]
        fields = dict(field.split("=", 1) for field in description.split())
        self.assertEqual(fields["epoch"], "2/2")
        self.assertEqual(fields["step"], str(run.updates))
        self.assertEqual(fields["train_loss"], f"{run.history[-1]['train_loss']:.4f}")
        self.assertEqual(fields["eval_loss"], f"{run.history[-1]['val_loss']:.4f}")
        line = tqdm_class.format_meter(
            n=50,
            total=100,
            elapsed=30,
            rate=2,
            ncols=80,
            prefix=description,
            bar_format=tqdm.call_args.kwargs["bar_format"],
        )
        self.assertIn("[00:30<00:25]", line)
        self.assertIn(f"eval_loss={fields['eval_loss']}", line)

    def test_redirected_progress_is_throttled_and_line_oriented(self) -> None:
        output = StringIO()
        with (
            patch("minitrain.trainers.reporting.sys.stderr", output),
            patch(
                "minitrain.trainers.reporting.perf_counter",
                side_effect=[0, 1, 31, 32, 33],
            ),
        ):
            with TrainingProgress([0, 1, 2], 1, TrainingRun()) as progress:
                progress.start_epoch(1)
                for step in range(1, 4):
                    progress.advance(step, torch.tensor([2.0, 1]))
                progress.finish_epoch({"train_loss": 1.5, "val_loss": 1.0})
        lines = output.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertNotIn("\r", output.getvalue())
        self.assertIn("step=0", lines[0])
        self.assertIn("step=2", lines[1])
        self.assertIn("step=3 train_loss=1.5000 eval_loss=1.0000", lines[-1])
        self.assertIn("3/3", lines[-1])

    def test_worker_rank_does_not_create_a_bar(self) -> None:
        with (
            patch("minitrain.trainers.reporting.is_primary", return_value=False),
            patch("minitrain.trainers.reporting.tqdm") as tqdm,
        ):
            with TrainingProgress([0], 1, TrainingRun()) as progress:
                progress.start_epoch(1)
                progress.advance(1, torch.tensor([2.0, 1]))
            tqdm.assert_not_called()


class TrainingLogTests(unittest.TestCase):
    def test_training_writes_events_and_checkpoints_without_scalar_plots(self) -> None:
        data = TensorDataset(torch.ones(6, 2), torch.tensor([0, 1, 0, 1, 0, 1]))
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            make_trainer("classification", batch_size=2, log_every=2).run(
                data, nn.Linear(2, 2), evaluation=data, device="cpu", run_dir=directory
            )
            events = [
                json.loads(line)
                for line in (directory / "metrics.jsonl").read_text().splitlines()
            ]
            steps = [event for event in events if event["scope"] == "step"]
            self.assertEqual([event["update"] for event in steps], [2, 3])
            self.assertTrue(all(event["metrics"]["lr"] for event in steps))
            self.assertTrue((directory / "last.ckpt").is_file())
            self.assertTrue((directory / "best.ckpt").is_file())
            self.assertEqual(list(directory.glob("*.png")), [])


class SampleGridTests(unittest.TestCase):
    def test_grayscale_and_rgb_grids_render_without_deprecation(self) -> None:
        with TemporaryDirectory() as directory, warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            for channels in (1, 3):
                with self.subTest(channels=channels):
                    path = Path(directory) / f"samples-{channels}.png"
                    save_sample_grid(
                        torch.rand(2, channels, 4, 4, dtype=torch.bfloat16), path
                    )
                    self.assertTrue(path.is_file())


class TrainingOptionsTests(unittest.TestCase):
    def test_optimizers_and_schedulers_step_with_the_documented_units(self) -> None:
        from minitrain.trainers.optim import make_optimizer, make_scheduler

        for name in ("adam", "adamw", "sgd", "adadelta"):
            with self.subTest(optimizer=name):
                model = nn.Linear(2, 2)
                opt = make_optimizer(model.parameters(), {"name": name, "lr": 0.1})
                self.assertEqual(type(opt).__name__.lower(), name)
                model(torch.ones(1, 2)).sum().backward()
                opt.step()

        cases = (
            (None, None, (0.1, 0.1, 0.1)),
            ({"name": "warmup", "warmup_steps": 2}, "update", (0.05, 0.1, 0.1)),
            (
                {"name": "cosine", "decay_steps": 2, "lr_floor": 0.1},
                "update",
                (0.1, 0.055, 0.01),
            ),
            (
                {"name": "step", "step_size": 1, "gamma": 0.5},
                "epoch",
                (0.1, 0.05, 0.025),
            ),
        )
        for spec, expected_unit, expected_rates in cases:
            with self.subTest(schedule=spec):
                opt = torch.optim.SGD(nn.Linear(1, 1).parameters(), lr=0.1)
                scheduler, unit = make_scheduler(opt, spec)
                self.assertEqual(unit, expected_unit)
                for expected in expected_rates:
                    self.assertAlmostEqual(opt.param_groups[0]["lr"], expected)
                    opt.step()
                    if scheduler is not None:
                        scheduler.step()

    def test_cpu_bfloat16_and_gradient_clipping(self) -> None:
        from minitrain.trainers.precision import MixedPrecision, resolve_precision

        cpu = torch.device("cpu")
        self.assertEqual(resolve_precision("auto", cpu), "fp32")
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            resolve_precision("fp16", cpu)
        model = nn.Linear(2, 2)
        precision = MixedPrecision("bf16", cpu)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        with precision.autocast():
            output = model(torch.ones(1, 2))
            self.assertEqual(output.dtype, torch.bfloat16)
            loss = output.float().square().sum()
        stepped, norm = precision.update(loss, optimizer, model, 0.1)
        self.assertTrue(stepped)
        self.assertIsInstance(norm, torch.Tensor)
        self.assertIsNone(precision.state_dict())

    def test_image_transforms_and_prepared_loaders(self) -> None:
        from torch.utils.data import DataLoader

        from minitrain.trainers.loaders import prepare_loader
        from minitrain.trainers.transforms import image_transform, make_transform

        images = torch.arange(12).reshape(1, 3, 4).float()
        transform = image_transform(crop_padding=1, mean=[2.0], std=[2.0])
        self.assertEqual(transform(images).shape, images.shape)
        normalized = image_transform(mean=[2.0], std=[2.0], training=False)
        torch.testing.assert_close(normalized(images), (images - 2) / 2)
        with patch("torch.rand", return_value=torch.tensor(0.0)):
            torch.testing.assert_close(
                image_transform(horizontal_flip=True)(images), images.flip(-1)
            )
        labeled = TensorDataset(images.unsqueeze(0), torch.tensor([1]))
        loader = prepare_loader(labeled, 1, transform=normalized)
        image_batch, targets = next(iter(loader))
        torch.testing.assert_close(image_batch[0], normalized(images))
        self.assertEqual(targets.tolist(), [1])

        prepared = DataLoader(labeled, batch_size=1)
        self.assertIs(prepare_loader(prepared, 2, transform=normalized), prepared)
        with self.assertRaisesRegex(ValueError, "deterministic"):
            image_transform(horizontal_flip=True, training=False)
        with self.assertRaisesRegex(ValueError, "both mean and std"):
            image_transform(mean=[0.0])
        with self.assertRaisesRegex(ValueError, "positive standard deviation"):
            image_transform(mean=[0.0], std=[0.0])
        with self.assertRaisesRegex(ValueError, "Unknown transform option"):
            make_transform({"name": "anything", "extra": {}}, training=False)
