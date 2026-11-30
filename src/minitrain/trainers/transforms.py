"""Build image transforms for recipe-driven preprocessing."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset

from .._registry import Registry
from .._types import OptionMapping, Transform


@dataclass(frozen=True)
class ImageTransform:
    crop_padding: int
    horizontal_flip: bool
    mean: tuple[float, ...] | None
    std: tuple[float, ...] | None

    def __call__(self, image: Tensor) -> Tensor:
        if self.crop_padding:
            height, width = image.shape[-2:]
            image = F.pad(image, (self.crop_padding,) * 4)
            row, column = torch.randint(2 * self.crop_padding + 1, (2,)).tolist()
            image = image[..., row : row + height, column : column + width]
        if self.horizontal_flip and torch.rand(()) < 0.5:
            image = image.flip(-1)
        if self.mean is not None:
            if len(self.mean) != image.shape[-3]:
                raise ValueError("Normalization requires one mean and std per channel")
            mean = image.new_tensor(self.mean)[:, None, None]
            std = image.new_tensor(self.std)[:, None, None]
            image = (image - mean) / std
        return image


def image_transform(
    *,
    crop_padding: int = 0,
    horizontal_flip: bool = False,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
    training: bool = True,
) -> ImageTransform:
    """Build an image transform for a floating-point CHW tensor.

    Cropping and flipping are available in training mode. Pass both ``mean``
    and ``std`` to normalize channels. The transform preserves image shape.

    Parameters
    ----------
    crop_padding : int
        Pixels padded on each side before a random crop.
    horizontal_flip : bool
        Enable random horizontal flipping during training.
    mean : Sequence[float] | None
        Per-channel means for normalization, paired with std.
    std : Sequence[float] | None
        Per-channel standard deviations, paired with mean.
    training : bool
        Enable training-only augmentation when true.

    Returns
    -------
    ImageTransform
        Callable that takes and returns a CHW image tensor.
    """
    if not isinstance(crop_padding, int) or crop_padding < 0:
        raise ValueError("crop_padding must be a nonnegative integer")
    if not training and (crop_padding or horizontal_flip):
        raise ValueError("Evaluation transforms must be deterministic")
    if (mean is None) != (std is None):
        raise ValueError("Provide both mean and std for normalization")
    if mean is not None:
        mean, std = tuple(mean), tuple(std)
        if not mean or len(mean) != len(std) or any(value <= 0 for value in std):
            raise ValueError("Provide one positive standard deviation per mean")
    return ImageTransform(crop_padding, horizontal_flip, mean, std)


class TransformedDataset(Dataset):
    def __init__(self, dataset: Dataset[Any], transform: Transform) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Any:
        sample = self.dataset[index]
        if isinstance(sample, (tuple, list)):
            return self.transform(sample[0]), *sample[1:]
        return self.transform(sample)


def make_transform(
    config: OptionMapping | Transform | None, *, training: bool
) -> Transform | None:
    if callable(config):
        return config
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("Transform must be a mapping or callable")
    if "name" in config:
        for key in config.keys() - {"name", "options"}:
            raise ValueError(f"Unknown transform option {key}")
        if not isinstance(config.get("options", {}), Mapping):
            raise ValueError("Transform options must be a mapping")
        name = config["name"]
        return _TRANSFORMS.get(name)(**config.get("options", {}))
    return image_transform(training=training, **config)


_TRANSFORMS = Registry("transform")


def register_transform(name: str, factory: Callable[..., Transform]) -> None:
    """Register a factory that returns a callable image transform.

    Use ``{name: transform_name, options: {...}}`` in a recipe's loader settings.

    Parameters
    ----------
    name : str
        Registered name.
    factory : Callable[..., Transform]
        Callable that constructs the registered component.
    """
    _TRANSFORMS.add(name, factory)
