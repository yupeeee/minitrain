"""Define shared types for configuration, paths, and extension hooks."""

from collections.abc import Callable, Mapping
from os import PathLike
from typing import Any, TypeAlias

from torch import Tensor, device
from torch.utils.data import DataLoader, Dataset

PathInput: TypeAlias = str | PathLike[str]
DeviceInput: TypeAlias = str | device
Options: TypeAlias = dict[str, Any]
OptionMapping: TypeAlias = Mapping[str, Any]
Metrics: TypeAlias = dict[str, float]
DataInput: TypeAlias = Dataset[Any] | DataLoader[Any]
EvaluationInput: TypeAlias = DataInput | Mapping[str, DataInput]
EvaluationLoaders: TypeAlias = Mapping[str, DataLoader[Any]]
LoaderGroup: TypeAlias = tuple[
    DataLoader[Any], DataLoader[Any] | None, dict[str, DataLoader[Any]]
]
Transform: TypeAlias = Callable[[Tensor], Tensor]
