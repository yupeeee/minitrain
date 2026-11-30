"""Verify noise schedules, samplers, and denoiser shapes."""

from __future__ import annotations

import unittest

import torch
from torch import Tensor, nn

from minitrain.diffusion import NoiseSchedule, sample
from minitrain.models.unet import DiffusionUNet


class RecordingDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.times = []
        self.inputs = []

    def forward(self, images: Tensor, timesteps: Tensor) -> Tensor:
        self.times.append(timesteps[0].item())
        self.inputs.append(images.clone())
        return images * 0.1


class SamplerTests(unittest.TestCase):
    def test_ddpm_matches_unit_eta_ddim_on_consecutive_steps(self) -> None:
        schedule = NoiseSchedule(timesteps=6)
        noise = torch.tensor([[[[0.2, -0.3]]]])
        traces = []
        for method, eta in (("ddpm", 0), ("ddim", 1)):
            model = RecordingDenoiser()
            images = sample(
                model,
                noise.shape,
                schedule=schedule,
                method=method,
                steps=6,
                eta=eta,
                clip_denoised=False,
                initial_noise=noise,
                generator=torch.Generator().manual_seed(7),
            )
            self.assertEqual(model.times, [5, 4, 3, 2, 1, 0])
            self.assertTrue(model.training)
            traces.append(torch.stack([*model.inputs, images]))
        torch.testing.assert_close(traces[0], traces[1], atol=1e-5, rtol=1e-5)

    def test_reduced_step_samplers_keep_shape_and_call_budget(self) -> None:
        schedule = NoiseSchedule(timesteps=12)
        noise = torch.randn(2, 3, 2, 2, generator=torch.Generator().manual_seed(4))
        for method in ("ddim", "dpmpp_2m"):
            for spacing, times in (("uniform", [11, 6, 0]), ("trailing", [11, 7, 3])):
                with self.subTest(method=method, spacing=spacing):
                    model = RecordingDenoiser()
                    options = dict(
                        schedule=schedule,
                        method=method,
                        steps=3,
                        spacing=spacing,
                        initial_noise=noise,
                    )
                    result = sample(model, noise.shape, **options)
                    self.assertEqual(model.times, times)
                    self.assertEqual(result.shape, noise.shape)
                    self.assertTrue(torch.all((result >= 0) & (result <= 1)))
                    torch.testing.assert_close(
                        sample(model, noise.shape, **options), result
                    )

    def test_dpm_multistep_tracks_the_previous_prediction(self) -> None:
        from minitrain.diffusion.steps import DPMPlusPlus2M

        solver = DPMPlusPlus2M()
        first, current, target = (torch.tensor(value) for value in (0.2, 0.5, 0.8))
        noisy, previous, clean = (torch.tensor(value) for value in (0.3, 0.4, 0.7))
        solver.step(noisy, previous, first, current)
        # Odds are 1/4, 1, 4, so the two log-SNR intervals are equal.
        ratio = (torch.tensor(0.2) / 0.5).sqrt()
        expected = ratio * noisy + target.sqrt() * 0.5 * (1.5 * clean - 0.5 * previous)
        torch.testing.assert_close(solver.step(noisy, clean, current, target), expected)

    def test_respaced_ddpm_variance_and_mean(self) -> None:
        schedule = NoiseSchedule(timesteps=6, beta_schedule="cosine")
        alpha, previous = schedule.alpha_bar()[[5, 0]]
        initial = torch.full((1, 1, 2, 2), 2.0)
        beta = 1 - alpha / previous
        random_noise = torch.randn(
            initial.shape, generator=torch.Generator().manual_seed(5)
        )
        for variance in ("fixed_small", "fixed_large"):
            with self.subTest(variance=variance):
                model = RecordingDenoiser()
                sample(
                    model,
                    initial.shape,
                    schedule=schedule,
                    method="ddpm",
                    ddpm_mean="epsilon",
                    ddpm_variance=variance,
                    steps=2,
                    initial_noise=initial,
                    generator=torch.Generator().manual_seed(5),
                )
                spread = (
                    beta
                    if variance == "fixed_large"
                    else beta * (1 - previous) / (1 - alpha)
                )
                mean = (initial - beta * initial * 0.1 / (1 - alpha).sqrt()) / (
                    alpha / previous
                ).sqrt()
                torch.testing.assert_close(
                    model.inputs[1], mean + spread.sqrt() * random_noise
                )
                self.assertEqual(model.times, [5, 0])


class UNetTests(unittest.TestCase):
    def test_block_depth_attention_and_rectangular_inputs(self) -> None:
        model = DiffusionUNet(
            1,
            width=8,
            channel_mult=(1, 2, 2),
            res_blocks=(1, 2, 1),
            attention_levels=(1,),
            attention_heads=2,
            resample_conv=False,
        )
        images = torch.randn(2, 1, 15, 19)
        output = model(images, torch.tensor([0, 12]))
        self.assertEqual(output.shape, images.shape)
        self.assertEqual([len(stage) for stage in model.encoder], [1, 2, 1])
        self.assertEqual([len(stage) for stage in model.decoder], [2, 3, 2])
        self.assertTrue(hasattr(model.encoder[1][0][1], "qkv"))
        output.square().mean().backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in model.parameters())
        )
