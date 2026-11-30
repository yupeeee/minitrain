"""Describe optional dataset metadata without reading samples."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetInfo:
    """Describe a dataset's sample shape and optional class vocabulary.

    ``input_shape`` excludes the batch axis. Use ``None`` for unknown dimensions
    or metadata. The order of ``class_names`` matches the integer labels.

    Parameters
    ----------
    input_shape : tuple[int | None, ...] | None
        Shape of one sample, excluding the batch dimension.
    num_classes : int | None
        Number of classes, if known.
    class_names : tuple[str, ...] | None
        Names in integer label order, if known.
    """

    input_shape: tuple[int | None, ...] | None = None
    num_classes: int | None = field(default=None, kw_only=True)
    class_names: tuple[str, ...] | None = field(default=None, kw_only=True)


def dataset_info(dataset: Dataset[Any]) -> DatasetInfo | None:
    """Return a dataset's metadata, or None if it exposes no metadata.

    Parameters
    ----------
    dataset : Dataset[Any]
        PyTorch dataset to inspect.

    Returns
    -------
    DatasetInfo | None
        Dataset metadata, or None if unavailable.
    """
    return getattr(dataset, "info", None)
