"""Create native and synthetic datasets through one public API."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from inspect import signature
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from .._registry import Registry
from .._types import OptionMapping, PathInput
from . import toy, vision
from .folder import image_folder

DATASETS = Registry("dataset")
SPLITS = {}
for _factory in (vision.mnist, vision.fashionmnist, vision.cifar10):
    DATASETS.add(_factory.__name__, _factory)
    SPLITS[_factory.__name__] = ("train", "test")
for _factory in (
    toy.sphere,
    toy.ellipse,
    toy.gaussian,
    toy.grid,
    toy.dummy,
    image_folder,
):
    DATASETS.add(_factory.__name__, _factory)
    SPLITS[_factory.__name__] = None


def data_root(root: PathInput | None = None) -> Path:
    if root is None:
        root = (
            Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            / "minitrain"
            / "data"
        )
    return Path(root).expanduser()


def register_dataset(
    name: str,
    factory: Callable[..., Dataset[Any]],
    *,
    splits: Sequence[str] | None = None,
) -> None:
    """Register a dataset factory for Python calls and recipes.

    With ``splits``, the factory receives ``split`` and ``root`` as keywords.
    Without ``splits``, it receives only the source options.

    Parameters
    ----------
    name : str
        Registered name.
    factory : Callable[..., Dataset[Any]]
        Callable that constructs the registered component.
    splits : Sequence[str] | None
        Supported split names, if the factory is split-aware.
    """
    if splits is not None:
        if isinstance(splits, str):
            raise ValueError("splits must contain partition names")
        splits = tuple(splits)
        if (
            not splits
            or len(set(splits)) != len(splits)
            or any(not isinstance(split, str) or not split for split in splits)
        ):
            raise ValueError("splits must contain unique nonempty names")
    DATASETS.add(name, factory)
    SPLITS[name] = splits


def load_dataset(
    name: str,
    *,
    split: str = "train",
    root: PathInput | None = None,
    **source_options: Any,
) -> Dataset[Any]:
    """Load a named dataset with the requested split and cache root.

    MNIST, Fashion-MNIST, and CIFAR-10 return (float32 CHW image, int label)
    pairs. They download missing files by default. Pass ``download=False``
    among the source options to require local files. The default root is
    the minitrain data directory under the user's cache.

    Parameters
    ----------
    name : str
        Registered name.
    split : str
        Dataset split to load.
    root : PathInput | None
        Optional cache root. None uses the minitrain cache.
    source_options : Any
        Additional keyword arguments for the dataset factory.

    Returns
    -------
    Dataset[Any]
        Dataset for the requested split.
    """
    factory = DATASETS.get(name)
    if SPLITS[name] is None:
        if split != "train" or root is not None:
            raise ValueError(f"{name!r} does not accept split or root")
        return factory(**source_options)
    if split not in SPLITS[name]:
        raise ValueError(f"{name!r} supports splits {SPLITS[name]}")
    root = data_root(root)
    return factory(split=split, root=root, **source_options)


def make_dataset(name: str, **options: Any) -> Dataset[Any]:
    """Build a native dataset, image folder, or synthetic dataset.

    Pass the builder's keyword arguments in ``options``. Each result is a
    PyTorch dataset whose items follow the selected builder's format.
    Built-in builders also include ``sphere``, ``ellipse``, ``gaussian``,
    ``grid``, ``dummy``, and ``image_folder``.

    Parameters
    ----------
    name : str
        Registered name.
    options : Any
        Keyword arguments for the selected dataset builder.

    Returns
    -------
    Dataset[Any]
        Dataset whose item format depends on the selected builder.
    """
    factory = DATASETS.get(name)
    return factory(**options) if SPLITS[name] is None else load_dataset(name, **options)


def validate_dataset_options(
    spec: OptionMapping, *, field: str, require_split: bool = False
) -> None:
    options = dict(spec)
    name = options.pop("name")
    factory = DATASETS.get(name)
    partitions = SPLITS[name]
    if partitions:
        if require_split and "split" not in options:
            raise ValueError(f"{field}.split is required for {name}")
        split = options.setdefault("split", "train")
        if split not in partitions:
            raise ValueError(f"{field}.split must be one of {partitions}")
        options.setdefault("root", None)
    try:
        signature(factory).bind(**options)
    except TypeError as error:
        raise ValueError(f"{field}: {error}") from error
