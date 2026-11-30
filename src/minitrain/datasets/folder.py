"""Read a sorted folder of JPEG, PNG, BMP, GIF, TIFF, or WebP images."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from .._types import PathInput
from .info import DatasetInfo


class ImageFolder(Dataset):
    def __init__(
        self,
        path: PathInput,
        targets: Literal["subfolders"] | None,
        class_names: Sequence[str] | None,
        mode: Literal["L", "RGB", "RGBA"],
    ) -> None:
        root = Path(path).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(root)
        formats = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
        self.paths = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in formats
        )
        if not self.paths:
            raise ValueError(f"No supported images in {root}")
        if mode not in ("L", "RGB", "RGBA"):
            raise ValueError("mode must be L, RGB, or RGBA")
        self.mode = mode
        self.targets = None
        if targets == "subfolders":
            relative = [p.relative_to(root).parts for p in self.paths]
            if any(len(parts) < 2 for parts in relative):
                raise ValueError("Labeled images must be inside class subfolders")
            observed = {parts[0] for parts in relative}
            vocabulary = tuple(sorted(observed) if class_names is None else class_names)
            if len(set(vocabulary)) != len(vocabulary) or observed.difference(
                vocabulary
            ):
                raise ValueError("Folder labels must match the class vocabulary")
            self.targets = [vocabulary.index(parts[0]) for parts in relative]
        elif targets is None and class_names is None:
            vocabulary = None
        else:
            raise ValueError("Use targets='subfolders' to declare classes")
        channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
        self.info = DatasetInfo(
            (channels, None, None),
            num_classes=len(vocabulary) if vocabulary else None,
            class_names=vocabulary,
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tensor | tuple[Tensor, int]:
        with Image.open(self.paths[index]) as source:
            array = np.array(source.convert(self.mode))
        if array.ndim == 2:
            array = array[..., None]
        image = torch.from_numpy(array).permute(2, 0, 1).float().div_(255)
        return image if self.targets is None else (image, self.targets[index])


def image_folder(
    *,
    path: PathInput,
    targets: Literal["subfolders"] | None = None,
    class_names: Sequence[str] | None = None,
    mode: Literal["L", "RGB", "RGBA"] = "RGB",
) -> ImageFolder:
    return ImageFolder(path, targets, class_names, mode)
