# Models and sampling

Build a model, load a checkpoint, or sample from a trained denoiser.

## Example usage

```python
import minitrain as mt

model = mt.make_model("resnet", in_channels=3, num_classes=10)
```

After training, load the model from its checkpoint with
`mt.load_model("outputs/mnist-classifier/last.ckpt")`.

## Python API

```python
make_model(name: str, *, weights: str | PathLike | None = None,
           use_ema: bool = True, **architecture) -> nn.Module
load_model(name: str | PathLike, *, weights: str | PathLike | None = ...,
           device: str | torch.device = "cpu", use_ema: bool = ...,
           **architecture) -> nn.Module
load_weights(model: nn.Module, weights: str | PathLike, *,
             use_ema: bool = True) -> nn.Module
```

| Call | Result |
| --- | --- |
| `make_model("resnet", in_channels=3)` | Fresh model in training mode. |
| `make_model("resnet", in_channels=3, weights="weights.pt")` | Initialized model in training mode. |
| `load_model("resnet", in_channels=3)` | Fresh model on the requested device, in training mode. |
| `load_model("resnet", in_channels=3, weights="weights.pt")` | Initialized model in evaluation mode. |
| `load_model("outputs/cifar10/last.ckpt")` | Reconstructs the saved architecture and returns it in evaluation mode. Uses EMA when available. Pass `use_ema=False` for the raw weights. |
| `load_model("classification/cifar10-resnet20")` | Loads the model section of a preset. YAML/JSON model recipes work too. Explicit keywords override recipe values. Pass `weights=None` for fresh initialization. |
| `load_weights(model, "weights.pt")` | Updates the same module and preserves its device and mode. Built-ins also offer `model.load_weights(weights, use_ema=True)`. |

Use `.pt` and `.pth` for plain PyTorch state dictionaries and `.ckpt` for
minitrain checkpoints. Explicit HTTPS URLs use these suffixes too. To load
a checkpoint saved from an unregistered module, construct that module and
call `load_weights`. Import a model's registration module before reconstructing
a checkpoint from an extension. `weights="default"` requires an entry for
the exact model configuration in the published catalogue. The catalogue is currently empty.

In a recipe, put constructor parameters beside `model.name`. The experiment
runner can infer image channels, classifier class count, and ViT size from
dataset metadata. Provide the missing dimensions for custom datasets or
transforms that change image shape.

## Architecture guides

- [Small CNN](#small_cnn)
- [ConvNet](#convnet)
- [ResNet](#resnet)
- [Vision Transformer](#vit)
- [Diffusion U-Net](#unet)

## Tensor notation

`N` is batch size, `C` input channels, `H,W` spatial dimensions, and `K`
class count. All classifiers take a floating-point tensor `(N,C,H,W)`
and return floating-point logits `(N,K)`. The classifier task expects
integer labels and applies cross-entropy to the logits.

### `small_cnn`

`SmallCNN(in_channels: int, num_classes: int = 10)` is a compact
LeNet-style model. Each convolution is followed by ReLU. Each pooling
stage halves the spatial dimensions, rounding down. Both input dimensions
must be at least 16.

| Layer | Example shape for 28×28 grayscale inputs |
| --- | --- |
| Input | `(N,1,28,28)` |
| 5×5 convolution, 6 channels | `(N,6,24,24)` |
| 2×2 average pool | `(N,6,12,12)` |
| 5×5 convolution, 16 channels | `(N,16,8,8)` |
| 2×2 average pool | `(N,16,4,4)` |
| Adaptive average pool to 4×4 and flatten | `(N,256)` |
| Linear + ReLU, linear + ReLU, logits | `(N,120) → (N,84) → (N,K)` |

### `convnet`

A configurable stack of stride-one convolutions followed by an adaptive
pool and an MLP. Each convolution maps a spatial size `S` to
`S + 2 * padding - kernel_size + 1`. Each selected 2×2 max pool maps it
to `floor(S / 2)`.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `in_channels` | `int` | Required | Input channels. |
| `num_classes` | `int` | `10` | Output logits per image. |
| `channels` | `Sequence[int]` | `(32, 64)` | Output channels of each convolution. |
| `kernel_size`, `padding` | `int` | `3`, `1` | Shared convolution kernel and padding. |
| `pool_after` | `Sequence[int]` | `(0, 1)` | Zero-based convolution indices that get max pooling. |
| `feature_dropout` | `float` | `0.0` | Dropout after the last convolution or pool. |
| `head_grid` | `int` | `1` | Square adaptive average pooling grid. |
| `hidden` | `Sequence[int]` | `()` | Hidden linear widths in the classifier. |
| `head_dropout` | `float` | `0.0` | Dropout after each hidden ReLU. |

| Stage | Default example for 32×32 RGB inputs |
| --- | --- |
| Input | `(N,3,32,32)` |
| Conv + ReLU + max pool 1 | `(N,32,32,32) → (N,32,16,16)` |
| Conv + ReLU + max pool 2 | `(N,64,16,16) → (N,64,8,8)` |
| Adaptive pool and flatten | `(N,64,1,1) → (N,64)` |
| Optional hidden widths, then logits | `(N,hidden[i]) → (N,K)` |

For an MNIST-style head with 9,216 input features, use `padding=0`,
`pool_after=(1,)`, `head_grid=12`, and `hidden=(128,)`. The spatial
path becomes `28 → 26 → 24 → 12`.

### `resnet`

A convolutional stem feeds residual stages. Each block has two 3×3
convolutions and adds a shortcut. The first block of a stage uses its
configured stride. A 1×1 shortcut projection matches changes in width or
resolution. The default block uses post-activation. Pre-activation blocks
apply normalization and ReLU before the first convolution and support
dropout inside the residual branch.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `in_channels`, `num_classes` | `int` | Required, `10` | Input channels and output logits. |
| `width` | `int` | `16` | Stem channels and base stage width. |
| `blocks` | `Sequence[int]` | `(3, 3, 3)` | Residual blocks per stage. |
| `widen_factor` | `int` | `1` | Stage width is `width * widen_factor * 2**i` for zero-based stage `i`. |
| `stage_widths` | `Sequence[int] \| None` | `None` | Explicit widths. Keep `widen_factor=1` when set. |
| `stage_strides` | `Sequence[int] \| None` | `None` | First-block strides. Defaults to 1 then 2 for every later stage. |
| `preactivation`, `dropout` | `bool`, `float` | `False`, `0.0` | Block type and residual dropout. Nonzero dropout requires pre-activation. |
| `stem_kernel`, `stem_stride`, `stem_pool` | `int`, `int`, `bool` | `3`, `1`, `False` | Odd stem kernel, stem stride, and optional stride-two 3×3 max pool. |

| Stage | Default example for 32×32 RGB inputs |
| --- | --- |
| Stem | `(N,3,32,32) → (N,16,32,32)` |
| Stages 0–2 | `(N,16,32,32) → (N,32,16,16) → (N,64,8,8)` |
| Global average pool and flatten | `(N,64,1,1) → (N,64)` |
| Linear | `(N,K)` |

Each stride `s` maps a spatial dimension `S` to `ceil(S / s)`.
Use `blocks=(4,4,4), widen_factor=10, preactivation=True` for a WRN-28-10
layout. For a four-stage ResNet-18 layout, use `width=64`, `blocks=(2,2,2,2)`
and `stage_widths=(64,128,256,512)`. The default stride-one stem suits small
images.

### `vit`

Patch or convolutional tokenization feeds a stack of pre-norm transformer
blocks with self-attention and a GELU MLP. Every block preserves the shape
of the token sequence.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `in_channels`, `num_classes` | `int` | Required, `10` | Input channels and output logits. |
| `image_size` | `int` | `32` | Required square input side length. |
| `patch_size` | `int` | `4` | Side length of nonoverlapping patches. Must divide `image_size` when `conv_layers=0`. |
| `dim`, `depth`, `heads`, `mlp_dim` | `int` | `128`, `4`, `4`, `256` | Token width, block count, attention heads, and feed-forward width. `heads` must divide `dim`. |
| `dropout` | `float` | `0.1` | Token and transformer dropout. |
| `conv_layers` | `int` | `0` | If positive, use this many padded 3×3 convolution, ReLU, and stride-two max-pool stages. |
| `pooling` | `Literal["cls", "attention"]` | `"cls"` | Read a learned class token or pool spatial tokens with learned softmax weights. |
| `positional_embedding` | `bool` | `True` | Add learned position embeddings. |

| Stage | Default patch + CLS | Example with `conv_layers=1, pooling="attention"` |
| --- | --- | --- |
| Input | `(N,3,32,32)` | `(N,3,32,32)` |
| Token grid | `(N,128,8,8)` | `(N,128,16,16)` |
| Flatten grid, optional CLS | `(N,64,128) → (N,65,128)` | `(N,256,128)` |
| Transformer blocks | `(N,65,128)` | `(N,256,128)` |
| Pool and linear | `(N,128) → (N,K)` | `(N,128) → (N,K)` |

The patch grid side is `image_size // patch_size`. Each convolutional
tokenizer stage maps its grid side `G` to `ceil(G / 2)`. Set
`image_size=28` when constructing a ViT for MNIST by hand.

### `unet`

`DiffusionUNet.forward(images: Tensor, timesteps: Tensor) -> Tensor`
takes noisy images of shape `(N,C,H,W)` and integer timesteps of shape
`(N,)`. It returns predicted noise with the same shape as the images.
A sinusoidal timestep embedding passes through an MLP to shape
`(N,4*width)`. Each residual block projects this embedding to its output
channels and broadcasts it across the spatial grid.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `in_channels` | `int` | Required | Both input and output channels. |
| `width` | `int` | `32` | Base and stem width, at least 4. |
| `channel_mult` | `Sequence[int]` | `(1, 2, 4)` | Multipliers of `width`, from highest to lowest resolution. |
| `res_blocks` | `int \| Sequence[int]` | `2` | Encoder blocks per level. Decoder uses one additional block per level. |
| `attention_levels` | `Sequence[int]` | `()` | Zero-based encoder and decoder levels with spatial attention. |
| `attention_heads` | `int` | `4` | Must divide attended widths. Zero disables attention, including at the bottleneck. |
| `dropout`, `norm_groups` | `float`, `int` | `0.0`, `32` | Residual block dropout and requested GroupNorm groups. Each layer uses the greatest common divisor with its channel count. |
| `resample_conv` | `bool` | `True` | Learned stride-two downsampling and nearest-neighbor upsampling with convolution. False uses average pooling and nearest-neighbor upsampling. |
| `initialization` | `Literal["ddpm", "default"]` | `"ddpm"` | DDPM-style initialization with small residual/output projections, or PyTorch defaults. |

| Stage | Default example for 28×28 grayscale inputs |
| --- | --- |
| Pad and stem | `(N,1,28,28) → (N,32,28,28)` |
| Encoder level 0 and downsample | `(N,32,28,28) → (N,32,14,14)` |
| Encoder level 1 and downsample | `(N,64,14,14) → (N,64,7,7)` |
| Encoder level 2 and bottleneck | `(N,128,7,7)` |
| Decoder level 2 and upsample | `(N,128,7,7) → (N,128,14,14)` |
| Decoder level 1 and upsample | `(N,64,14,14) → (N,64,28,28)` |
| Decoder level 0 and output projection | `(N,32,28,28) → (N,1,28,28)` |

Before each decoder block, concatenate a saved encoder, downsample, or stem
activation along the channel axis. For example, the first default decoder
block consumes `(N,256,7,7)` and produces `(N,128,7,7)`. The bottleneck
has two residual blocks with attention between them when enabled.
Attention works over `H_i * W_i` spatial tokens and preserves the feature
shape. Other spatial sizes are padded on entry to multiples of
`2**(len(channel_mult)-1)` with a value of `-1` and cropped back at the output.

## Sample a diffusion checkpoint

```python
import torch
import minitrain as mt
from minitrain.diffusion import NoiseSchedule, sample

path = "outputs/cifar10-unet/last.ckpt"
model = mt.load_model(path)
checkpoint = torch.load(path, map_location="cpu", weights_only=True)
schedule = NoiseSchedule(**checkpoint["task_spec"]["metadata"]["schedule"])
images = sample(
    model, (16, 3, 32, 32), schedule=schedule,
    method="ddim", steps=25, generator=torch.Generator().manual_seed(7),
)
```

`NoiseSchedule(timesteps: int = 1000, beta_start: float = 1e-4,
beta_end: float = 0.02, beta_schedule: str = "linear")` supports linear
and cosine schedules. `schedule.alpha_bar() -> Tensor` returns the
length-`timesteps` cumulative alpha values.

| `sample` parameter | Type | Default |
| --- | --- | --- |
| `model`, `shape` | `nn.Module`, `Sequence[int]` | Required. Use `(N,C,H,W)` for the U-Net. |
| `schedule` | `NoiseSchedule` | Default linear schedule. Use the training schedule for a trained model. |
| `method` | `Literal["ddpm", "ddim", "dpmpp_2m"]` | `"ddim"` |
| `steps` | `int \| None` | `None`. All timesteps for DDPM, at most 50 for DDIM and DPM++ 2M. |
| `spacing` | `Literal["uniform", "trailing"]` | `"uniform"` |
| `eta`, `clip_denoised` | `float`, `bool` | `0.0`, `True`. Nonzero `eta` is DDIM-only. |
| `ddpm_variance`, `ddpm_mean` | `str`, `str` | `"fixed_small"`, `"clean"`. DDPM alternatives are `"fixed_large"` and `"epsilon"`. |
| `generator`, `initial_noise` | `torch.Generator \| None`, `Tensor \| None` | `None`, `None`. Match the generator device to the model and the noise tensor to `shape`. |

Returns a float32 tensor with the requested shape, on the model device, with
pixel values in `[0, 1]`. For CUDA use a CUDA generator. For recipe settings
and preview grids, see [Generation recipes](../recipes/presets/generation/README.md).
