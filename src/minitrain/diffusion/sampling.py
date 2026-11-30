"""Run a discrete reverse diffusion trajectory with an epsilon predictor."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain

import torch
from torch import Tensor, nn

from .schedule import NoiseSchedule
from .steps import DPMPlusPlus2M, ddim_step, ddpm_step


def sampling_times(
    timesteps: int,
    method: str,
    steps: int | None = None,
    spacing: str = "uniform",
    eta: float = 0.0,
    *,
    ddpm_variance: str = "fixed_small",
    ddpm_mean: str = "clean",
) -> list[int]:
    if method not in ("ddpm", "ddim", "dpmpp_2m"):
        raise ValueError("method must be ddpm, ddim, or dpmpp_2m")
    if spacing not in ("uniform", "trailing"):
        raise ValueError("spacing must be uniform or trailing")
    if not 0 <= eta <= 1 or (eta and method != "ddim"):
        raise ValueError("eta must be in [0, 1] and can only be nonzero for DDIM")
    if steps is None:
        steps = timesteps if method == "ddpm" else min(50, timesteps)
    if type(steps) is not int or not 1 <= steps <= timesteps:
        raise ValueError("steps must be an integer between 1 and timesteps")
    if ddpm_variance not in ("fixed_small", "fixed_large"):
        raise ValueError("ddpm_variance must be fixed_small or fixed_large")
    if ddpm_mean not in ("clean", "epsilon"):
        raise ValueError("ddpm_mean must be clean or epsilon")
    if method != "ddpm" and (ddpm_variance != "fixed_small" or ddpm_mean != "clean"):
        raise ValueError("DDPM variance and mean options require method=ddpm")
    if spacing == "trailing":
        return [timesteps - 1 - i * timesteps // steps for i in range(steps)]
    if steps == 1:
        return [timesteps - 1]
    return [round((timesteps - 1) * i / (steps - 1)) for i in reversed(range(steps))]


@torch.inference_mode()
def sample(
    model: nn.Module,
    shape: Sequence[int],
    *,
    schedule: NoiseSchedule = NoiseSchedule(),
    method: str = "ddim",
    steps: int | None = None,
    spacing: str = "uniform",
    eta: float = 0.0,
    clip_denoised: bool = True,
    ddpm_variance: str = "fixed_small",
    ddpm_mean: str = "clean",
    generator: torch.Generator | None = None,
    initial_noise: Tensor | None = None,
) -> Tensor:
    """Generate a float32 sample batch in [0, 1] on the model's device.

    Set ``shape`` to (N, C, H, W) for the U-Net and pass its training
    ``schedule``. Choose DDPM, DDIM, or DPM++ 2M with ``method``, and optionally
    set the number of denoising ``steps``. A generator on the model's device
    controls randomness. ``initial_noise`` must match the requested shape.

    Parameters
    ----------
    model : nn.Module
        Denoiser that takes noisy samples and integer timesteps and
        returns predicted noise with the same shape as the samples.
    shape : Sequence[int]
        Output batch dimensions, typically (N, C, H, W).
    schedule : NoiseSchedule
        Noise schedule used to train the denoiser.
    method : str
        Reverse sampler, "ddpm", "ddim", or "dpmpp_2m".
    steps : int | None
        Number of reverse steps. None uses all steps for DDPM and up to
        50 steps for DDIM and DPM++ 2M.
    spacing : str
        Timestep spacing, "uniform" or "trailing".
    eta : float
        DDIM stochasticity in [0, 1]. Use zero for other samplers.
    clip_denoised : bool
        Clamp clean-image estimates to [-1, 1] when true.
    ddpm_variance : str
        DDPM variance, "fixed_small" or "fixed_large".
    ddpm_mean : str
        DDPM reverse mean computed from "clean" or "epsilon".
    generator : torch.Generator | None
        Optional random generator on the model device.
    initial_noise : Tensor | None
        Optional starting noise tensor with the requested shape.

    Returns
    -------
    Tensor
        Float32 samples in [0, 1] with the requested shape on the model
        device.
    """
    if len(shape) < 2 or any(type(size) is not int or size < 1 for size in shape):
        raise ValueError(
            "shape must contain a batch dimension and positive feature dimensions"
        )
    shape = tuple(shape)
    times = sampling_times(
        schedule.timesteps,
        method,
        steps,
        spacing,
        eta,
        ddpm_variance=ddpm_variance,
        ddpm_mean=ddpm_mean,
    )
    alpha = schedule.alpha_bar()
    if not (torch.all((alpha > 0) & (alpha < 1)) and torch.all(alpha[1:] < alpha[:-1])):
        raise ValueError(
            "The schedule must yield strictly decreasing alpha_bar values in (0, 1)"
        )
    parameter = next(chain(model.parameters(), model.buffers()), None)
    if parameter is not None:
        device = parameter.device
    else:
        device = initial_noise.device if initial_noise is not None else "cpu"
    dtype = (
        parameter.dtype
        if parameter is not None and parameter.is_floating_point()
        else torch.float32
    )
    alpha = alpha.to(device)
    if initial_noise is None:
        noisy = torch.randn(
            shape, device=device, dtype=torch.float32, generator=generator
        )
    else:
        if initial_noise.shape != shape:
            raise ValueError("initial_noise must match shape")
        noisy = initial_noise.to(device=device, dtype=torch.float32)

    solver = DPMPlusPlus2M() if method == "dpmpp_2m" else None
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        for index, time in enumerate(times):
            batch_times = torch.full((shape[0],), time, device=device, dtype=torch.long)
            epsilon = model(noisy.to(dtype), batch_times).float()
            if epsilon.shape != shape:
                raise ValueError("The denoiser output must match the sample shape")
            current = alpha[time]
            clean = (noisy - (1 - current).sqrt() * epsilon) / current.sqrt()
            if clip_denoised:
                clean = clean.clamp(-1, 1)
            if index + 1 == len(times):
                return clean.clamp(-1, 1).add(1).mul(0.5)
            following = alpha[times[index + 1]]
            if method == "ddpm":
                noisy = ddpm_step(
                    noisy,
                    clean,
                    current,
                    following,
                    generator,
                    epsilon=epsilon,
                    variance=ddpm_variance,
                    mean=ddpm_mean,
                )
            elif method == "ddim":
                if clip_denoised:
                    epsilon = (noisy - current.sqrt() * clean) / (1 - current).sqrt()
                noisy = ddim_step(clean, epsilon, current, following, eta, generator)
            else:
                noisy = solver.step(noisy, clean, current, following)
    finally:
        for module, training in modes:
            module.training = training
