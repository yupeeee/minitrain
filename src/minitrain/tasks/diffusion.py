"""Train and evaluate epsilon-prediction diffusion models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .._types import Metrics, OptionMapping, Options
from ..diffusion import NoiseSchedule, sample
from ..diffusion.sampling import sampling_times
from ..trainers.loaders import images_from_batch
from ..trainers.reporting import save_sample_grid
from .base import TrainingTask
from .metrics import FIDEvaluator


class DiffusionTask(TrainingTask):
    distributed_evaluation = True

    """Train an unconditional model that implements model(noisy, timesteps)."""

    default_optimizer = {"name": "adamw", "lr": 0.0002, "weight_decay": 0.0}

    def __init__(
        self,
        *,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        timestep_sampling: str = "independent",
        loss_reduction: str = "mean",
        sampling: OptionMapping | None = None,
        fid: OptionMapping | None = None,
    ) -> None:
        self.schedule = NoiseSchedule(timesteps, beta_start, beta_end, beta_schedule)
        if timestep_sampling not in ("independent", "paired"):
            raise ValueError("timestep_sampling must be independent or paired")
        if loss_reduction not in ("mean", "sum_per_example"):
            raise ValueError("loss_reduction must be mean or sum_per_example")
        self.timestep_sampling = timestep_sampling
        self.loss_reduction = loss_reduction
        self.timesteps = timesteps
        self.alpha_bar = self.schedule.alpha_bar()
        self.sampling = (
            self._preview_options(**sampling) if sampling is not None else None
        )
        self.fid = None
        if fid is not None:
            self._configure_fid(**fid)

    def _preview_options(
        self,
        *,
        shape: Sequence[int],
        every: int = 1,
        count: int = 16,
        seed: int = 0,
        method: str = "ddim",
        steps: int | None = None,
        spacing: str = "uniform",
        eta: float = 0.0,
        clip_denoised: bool = True,
        ddpm_variance: str = "fixed_small",
        ddpm_mean: str = "clean",
    ) -> tuple[int, tuple[int, ...], int, Options]:
        if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("sampling.shape must be [channels, height, width]")
        if shape[0] not in (1, 3):
            raise ValueError("Preview grids require one or three channels")
        if any(type(value) is not int or value < 1 for value in (every, count)):
            raise ValueError(
                "sampling.every and sampling.count must be positive integers"
            )
        if type(seed) is not int:
            raise ValueError("sampling.seed must be an integer")
        sampling_times(
            self.timesteps,
            method,
            steps,
            spacing,
            eta,
            ddpm_variance=ddpm_variance,
            ddpm_mean=ddpm_mean,
        )
        return (
            every,
            (count, *shape),
            seed,
            dict(
                method=method,
                steps=steps,
                spacing=spacing,
                eta=eta,
                clip_denoised=clip_denoised,
                ddpm_variance=ddpm_variance,
                ddpm_mean=ddpm_mean,
            ),
        )

    def _configure_fid(
        self,
        *,
        every: int = 5,
        samples: int = 1000,
        batch_size: int = 64,
        seed: int = 0,
        method: str = "ddim",
        steps: int | None = None,
        spacing: str = "uniform",
        eta: float = 0.0,
        clip_denoised: bool = True,
        ddpm_variance: str = "fixed_small",
        ddpm_mean: str = "clean",
    ) -> None:
        if type(every) is not int or every < 1:
            raise ValueError("fid.every must be a positive integer")
        sampling_times(
            self.timesteps,
            method,
            steps,
            spacing,
            eta,
            ddpm_variance=ddpm_variance,
            ddpm_mean=ddpm_mean,
        )
        self.fid = FIDEvaluator(samples, batch_size, seed)
        self.fid_sampler = dict(
            method=method,
            steps=steps,
            spacing=spacing,
            eta=eta,
            clip_denoised=clip_denoised,
            ddpm_variance=ddpm_variance,
            ddpm_mean=ddpm_mean,
        )
        self.evaluation_every = every
        self.requires_validation = True
        self.checkpoint_metric = ("val_fid", "min")

    def evaluate(
        self, model: nn.Module, loader: DataLoader[Any], device: torch.device
    ) -> Metrics:
        if self.fid is None:
            return {}
        generate = partial(self.sample, model, **self.fid_sampler)
        return {"fid": self.fid.evaluate(loader, generate, device)}

    def checkpoint_metadata(self) -> Options:
        return {
            "schedule": asdict(self.schedule),
            "prediction_type": "epsilon",
            "timestep_sampling": self.timestep_sampling,
            "loss_reduction": self.loss_reduction,
        }

    def sample(self, model: nn.Module, shape: Sequence[int], **options: Any) -> Tensor:
        return sample(model, shape, schedule=self.schedule, **options)

    def save_previews(
        self, model: nn.Module, device: torch.device, epoch: int, run_dir: Path
    ) -> None:
        if self.sampling is None:
            return
        every, shape, seed, options = self.sampling
        if epoch % every == 0:
            generator = torch.Generator(device=device).manual_seed(seed)
            images = self.sample(model, shape, generator=generator, **options)
            save_sample_grid(images, run_dir / f"samples-epoch-{epoch:04d}.png")

    def batch_loss(
        self, model: nn.Module, batch: Tensor | Sequence[Any], device: torch.device
    ) -> tuple[Tensor, int]:
        images = images_from_batch(batch)
        clean = images.to(device).mul(2).sub(1)
        size = len(clean)
        draws = size // 2 + 1 if self.timestep_sampling == "paired" else size
        times = torch.randint(self.timesteps, (draws,), device=device)
        if self.timestep_sampling == "paired":
            times = torch.cat((times, self.timesteps - 1 - times))[:size]
        noise = torch.randn_like(clean)
        self.alpha_bar = self.alpha_bar.to(device)
        alpha = self.alpha_bar[times].reshape(-1, *([1] * (clean.ndim - 1)))
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
        prediction = model(noisy, times)
        if prediction.shape != noise.shape:
            raise ValueError("The denoiser output must match the shape of its input")
        if self.loss_reduction == "sum_per_example":
            squared_error = (prediction.float() - noise.float()).square()
            return squared_error.flatten(1).sum(1).mean(), size
        return F.mse_loss(prediction, noise), size
