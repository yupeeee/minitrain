"""Define discrete noise schedules for training and sampling."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import torch
from torch import Tensor


@dataclass(frozen=True)
class NoiseSchedule:
    """Describe a linear or cosine diffusion noise schedule.

    Use the training schedule when sampling from a checkpoint. A linear
    schedule uses ``beta_start`` and ``beta_end`` over ``timesteps`` steps.

    Parameters
    ----------
    timesteps : int
        Number of diffusion steps in the training schedule.
    beta_start : float
        First beta value for a linear schedule.
    beta_end : float
        Last beta value for a linear schedule.
    beta_schedule : str
        Schedule type, "linear" or "cosine".
    """

    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 0.02
    beta_schedule: str = "linear"

    def __post_init__(self) -> None:
        if type(self.timesteps) is not int or self.timesteps < 1:
            raise ValueError("timesteps must be a positive integer")
        if self.beta_schedule not in ("linear", "cosine"):
            raise ValueError("beta_schedule must be linear or cosine")
        if not 0 < self.beta_start <= self.beta_end < 1:
            raise ValueError("Expected 0 < beta_start <= beta_end < 1")

    def alpha_bar(self) -> Tensor:
        """Return the cumulative alpha values as a float32 tensor of shape (timesteps,).

        Returns
        -------
        Tensor
            Cumulative alpha values as a float32 tensor of shape
            (timesteps,).
        """
        if self.beta_schedule == "cosine":
            times = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
            cumulative = ((times + 0.008) / 1.008 * (pi / 2)).cos().square()
            betas = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
            return (1 - betas).cumprod(0).float()
        betas = torch.linspace(
            self.beta_start, self.beta_end, self.timesteps, dtype=torch.float32
        )
        return (1 - betas).cumprod(0)
