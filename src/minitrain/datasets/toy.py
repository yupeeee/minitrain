"""Generate finite tensor-backed datasets for small experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite, pi

import torch
from numpy.typing import ArrayLike
from torch import Tensor
from torch.utils.data import Dataset

from .info import DatasetInfo


class Samples(Dataset):
    def __init__(
        self,
        inputs: Tensor,
        targets: Tensor | None = None,
        *,
        num_classes: int | None = None,
    ) -> None:
        self.inputs, self.targets = inputs, targets
        self.info = DatasetInfo(tuple(inputs.shape[1:]), num_classes=num_classes)

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> Tensor | tuple[Tensor, Tensor | int]:
        if self.targets is None:
            return self.inputs[index]
        target = self.targets[index]
        return self.inputs[index], int(target) if self.info.num_classes else target


def _positive(*values: int) -> None:
    if any(type(value) is not int or value < 1 for value in values):
        raise ValueError("Counts and dimensions must be positive integers")


def _generator(seed: int | None) -> torch.Generator:
    generator = torch.Generator()
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator


def sphere(
    *, num_samples: int, dim: int, radius: float = 1.0, seed: int | None = None
) -> Samples:
    _positive(num_samples, dim)
    if not isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    points = torch.randn(
        num_samples, dim, dtype=torch.float32, generator=_generator(seed)
    )
    return Samples(radius * torch.nn.functional.normalize(points, dim=1))


def ellipse(
    *, num_samples: int, axes: Sequence[float], dim: int = 2, seed: int | None = None
) -> Samples:
    _positive(num_samples, dim)
    if dim < 2 or len(axes) != 2 or any(not isfinite(a) or a <= 0 for a in axes):
        raise ValueError("An ellipse needs two positive axes and dim >= 2")
    angle = (
        2
        * pi
        * torch.rand(num_samples, dtype=torch.float32, generator=_generator(seed))
    )
    points = torch.zeros(num_samples, dim, dtype=torch.float32)
    points[:, 0], points[:, 1] = axes[0] * angle.cos(), axes[1] * angle.sin()
    return Samples(points)


def gaussian(
    *,
    num_samples: int,
    dim: int,
    mean: ArrayLike | Tensor | None = None,
    cov: ArrayLike | Tensor | None = None,
    seed: int | None = None,
) -> Samples:
    _positive(num_samples, dim)
    points = torch.randn(
        num_samples, dim, dtype=torch.float32, generator=_generator(seed)
    )
    if cov is not None:
        cov = torch.as_tensor(cov, dtype=torch.float64)
        if (
            cov.shape != (dim, dim)
            or not cov.isfinite().all()
            or not torch.allclose(cov, cov.T)
        ):
            raise ValueError("cov must be a finite symmetric (dim, dim) matrix")
        values, vectors = torch.linalg.eigh(cov)
        if (values < -1e-12 * max(1, cov.abs().max())).any():
            raise ValueError("cov must be positive semidefinite")
        points = points @ (vectors * values.clamp_min(0).sqrt()).T.float()
    if mean is not None:
        mean = torch.as_tensor(mean, dtype=points.dtype)
        if mean.shape != (dim,) or not mean.isfinite().all():
            raise ValueError("mean must be a finite vector of length dim")
        points += mean
    return Samples(points)


def grid(
    *, bounds: Sequence[tuple[float, float]], points_per_axis: int | Sequence[int]
) -> Samples:
    counts = (
        [points_per_axis] * len(bounds)
        if isinstance(points_per_axis, int)
        else points_per_axis
    )
    if not bounds or len(counts) != len(bounds):
        raise ValueError("Provide bounds and a count for each axis")
    _positive(*counts)
    axes = []
    for (low, high), count in zip(bounds, counts):
        if not isfinite(low) or not isfinite(high) or low > high:
            raise ValueError("Grid bounds must be finite and ordered")
        axes.append(torch.linspace(low, high, count, dtype=torch.float32))
    return Samples(torch.cartesian_prod(*axes).reshape(-1, len(axes)))


def dummy(
    *,
    num_samples: int,
    shape: Sequence[int],
    targets: Mapping[str, int | Sequence[int]] | None = None,
    seed: int | None = None,
) -> Samples:
    _positive(num_samples, *shape)
    generator = _generator(seed)
    inputs = torch.randn(num_samples, *shape, dtype=torch.float32, generator=generator)
    if targets is None:
        return Samples(inputs)
    if set(targets) == {"num_classes"}:
        classes = targets["num_classes"]
        _positive(classes)
        return Samples(
            inputs,
            torch.randint(classes, (num_samples,), generator=generator),
            num_classes=classes,
        )
    if set(targets) == {"shape"}:
        _positive(*targets["shape"])
        return Samples(
            inputs,
            torch.randn(
                num_samples, *targets["shape"], dtype=torch.float32, generator=generator
            ),
        )
    raise ValueError("targets must specify num_classes or shape")
