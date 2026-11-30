"""Compute discrete reverse diffusion updates."""

from __future__ import annotations

import torch
from torch import Tensor


def ddim_step(
    clean: Tensor,
    epsilon: Tensor,
    alpha: Tensor,
    next_alpha: Tensor,
    eta: float,
    generator: torch.Generator | None,
) -> Tensor:
    variance = (1 - next_alpha) / (1 - alpha) * (1 - alpha / next_alpha)
    sigma = eta * variance.sqrt()
    direction = (1 - next_alpha - sigma.square()).clamp_min(0).sqrt()
    result = next_alpha.sqrt() * clean + direction * epsilon
    if eta:
        noise = torch.randn(
            clean.shape, device=clean.device, dtype=clean.dtype, generator=generator
        )
        result = result + sigma * noise
    return result


def ddpm_step(
    noisy: Tensor,
    clean: Tensor,
    alpha: Tensor,
    next_alpha: Tensor,
    generator: torch.Generator | None,
    *,
    epsilon: Tensor,
    variance: str,
    mean: str,
) -> Tensor:
    beta = 1 - alpha / next_alpha
    variance = (
        beta if variance == "fixed_large" else beta * (1 - next_alpha) / (1 - alpha)
    )
    if mean == "epsilon":
        reverse_mean = (noisy - beta * epsilon / (1 - alpha).sqrt()) / (
            alpha / next_alpha
        ).sqrt()
    else:
        clean_weight = next_alpha.sqrt() * beta / (1 - alpha)
        noisy_weight = (alpha / next_alpha).sqrt() * (1 - next_alpha) / (1 - alpha)
        reverse_mean = clean_weight * clean + noisy_weight * noisy
    noise = torch.randn(
        noisy.shape, device=noisy.device, dtype=noisy.dtype, generator=generator
    )
    return reverse_mean + variance.sqrt() * noise


class DPMPlusPlus2M:
    def __init__(self) -> None:
        self.previous_clean = None
        self.previous_time = None

    def step(
        self, noisy: Tensor, clean: Tensor, alpha: Tensor, next_alpha: Tensor
    ) -> Tensor:
        time = (alpha.log() - torch.log1p(-alpha)) / 2
        next_time = (next_alpha.log() - torch.log1p(-next_alpha)) / 2
        interval = next_time - time
        estimate = clean
        if self.previous_clean is not None:
            ratio = interval / (time - self.previous_time)
            estimate = clean + 0.5 * ratio * (clean - self.previous_clean)
        self.previous_clean = clean
        self.previous_time = time
        sigma_ratio = ((1 - next_alpha) / (1 - alpha)).sqrt()
        return (
            sigma_ratio * noisy - next_alpha.sqrt() * torch.expm1(-interval) * estimate
        )
