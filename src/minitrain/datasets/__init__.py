"""Expose dataset factories and metadata."""

from .api import load_dataset, make_dataset, register_dataset
from .info import DatasetInfo, dataset_info

__all__ = [
    "DatasetInfo",
    "dataset_info",
    "load_dataset",
    "make_dataset",
    "register_dataset",
]
