# Generation recipes

Use the names below with the `generation/` prefix. See the
[parent reference](../../README.md) for shared trainer settings.

## Example usage

```bash
minitrain generation/mnist-unet
```

## Presets

| Preset | Epochs | What it trains |
| --- | --- | --- |
| [`mnist-unet`](mnist-unet.yaml) | 20 | Compact grayscale baseline with AdamW, linear warmup, and EMA. |
| [`fashionmnist-unet`](fashionmnist-unet.yaml) | 30 | Grayscale U-Net with AdamW, cosine decay, and DDIM previews every five epochs. |
| [`cifar10-unet`](cifar10-unet.yaml) | 100 | RGB U-Net with horizontal flips, Adam, EMA, and DDIM previews every ten epochs. |

The Fashion-MNIST update schedule assumes one process. The CIFAR-10 preset
adapts DDPM’s linear beta schedule, learning rate, and EMA decay to a
smaller U-Net and shorter run. [DDPM](https://arxiv.org/abs/2006.11239) · [DDIM](https://arxiv.org/abs/2010.02502)

## Inputs and metrics

Each item can be an image `Tensor[C,H,W]` or a tuple whose first item is
that tensor. The task takes floating-point batches `(N,C,H,W)` with
pixels in `[0,1]`, scales them to `[-1,1]`, and adds noise at sampled
timesteps. The model receives the noisy tensor and integer timesteps
`Tensor[N]`, and predicts noise with shape `(N,C,H,W)`. Keep pixel values
in range when choosing [loader transforms](../../README.md#loader-options).

## Task options

| Parameter in `trainer.task_options` | Type | Default | Meaning |
| --- | --- | --- | --- |
| `beta_schedule` | `str` | `linear` | Use `linear` or the Improved DDPM `cosine` schedule. |
| `timestep_sampling` | `str` | `independent` | Use `paired` for the mirrored timestep draws in the DDIM reference objective. |
| `loss_reduction` | `str` | `mean` | Use `sum_per_example` to sum squared error over features before averaging examples. |
| `timesteps` | `int` | `1000` | Number of noise schedule steps. |
| `beta_start` | `float` | `0.0001` | Initial beta for the linear schedule. |
| `beta_end` | `float` | `0.02` | Final beta for the linear schedule. Use `0 < beta_start <= beta_end < 1`. |
| `sampling` | `Mapping \| None` | `null` | Optional sample grids in the run directory. |
| `fid` | `Mapping \| None` | `null` | Optional Fréchet Inception Distance evaluation. |

The optimizer defaults to AdamW at `lr=0.0002`. Override it under `trainer.optimizer`.

[Improved DDPM](https://proceedings.mlr.press/v139/nichol21a.html)

## Sampling during training

Put `sampling` under `trainer.task_options`. Only `shape` is required when the block is
present. For example, save a CIFAR-10 preview every five epochs.

```yaml
trainer:
  task_options:
    sampling:
      shape: [3, 32, 32]
      method: ddim
      steps: 25
      every: 5
```

| Sampling parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `shape` | `Sequence[int]` | Required | Image shape as `[channels, height, width]`. Use one or three channels for grids. |
| `every` | `int` | `1` | Number of epochs between previews. |
| `count` | `int` | `16` | Number of images generated in each preview. |
| `seed` | `int` | `0` | Seed reused for comparable grids across epochs. |
| `method` | `str` | `ddim` | `ddpm`, `ddim`, or `dpmpp_2m`. |
| `steps` | `int \| None` | `null` | DDPM defaults to all training timesteps. DDIM and DPM++ 2M default to up to 50. Pass a smaller count for a respaced trajectory. |
| `spacing` | `str` | `uniform` | `uniform` spans the discrete schedule through timestep zero. `trailing` starts at the noisiest step and spaces calls backward by the inference stride. |
| `ddpm_variance` | `str` | `fixed_small` | Use the posterior variance or set `fixed_large` for the effective beta at each reverse step. |
| `ddpm_mean` | `str` | `clean` | Use the clean estimate, clipped when enabled, or set `epsilon` to compute the mean from predicted noise. |
| `eta` | `float` | `0.0` | DDIM stochasticity in `[0, 1]`. |
| `clip_denoised` | `bool` | `true` | Clip the intermediate clean-image estimates to `[-1, 1]`. |

Rank zero writes `samples-epoch-XXXX.png` using EMA weights when available.
Every sampling step costs one denoiser call. Reduce `steps` or `count`, or
preview less often to reduce training overhead.

## FID evaluation

Install the optional dependencies with `pip install 'minitrain[fid]'`, or
`pip install -e '.[fid]'` from the checkout. The Inception weights are fetched
and cached on first use.

```yaml
trainer:
  task_options:
    fid:
      every: 5
      samples: 1000
      batch_size: 64
      method: ddim
      steps: 25
```

An empty `fid: {}` enables evaluation with the defaults. The trainer evaluates
every five epochs using 1,000 generated samples, a batch size of 64, and
EMA weights when available. Real features come from the unaugmented holdout
and are reused for later evaluations. Under DDP, ranks split real and
generated batches. Rank zero computes the score from their combined
feature statistics. FID uses 2,048-dimensional Inception
features and repeats grayscale images across RGB channels.
[FID paper](https://arxiv.org/abs/1706.08500) · [TorchMetrics FID](https://code.lightning.ai/docs/torchmetrics/stable/image/frechet_inception_distance.html)

FID uses `every: int = 5`, `samples: int = 1000`, and
`batch_size: int = 64`. It shares `method`, `spacing`, `eta`,
`clip_denoised`, `ddpm_variance`, and `ddpm_mean` with the preview sampler.
`steps` uses the sampler’s default, and `seed` defaults to 0. Hold the reference split,
sampler, and sample count fixed when comparing runs.

`trainer.evaluate(...) -> dict[str, float]` returns `{"fid": score}` when
FID is configured and an empty mapping otherwise. During training, scores
are logged as `metrics.fid` in validation records in `metrics.jsonl`
and returned as `val_fid` in the training history. View them with
`minitrain logs <folder>`. The default best checkpoint metric is
`val_fid`, with lower scores preferred. Python callers can pass an
unaugmented holdout as `evaluation` to `trainer.run`.
[Training policy](../../README.md#training-policy)
