"""Read native image datasets and their metadata."""

from __future__ import annotations

import gzip
import tarfile
from pathlib import Path
from struct import unpack

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from .._download import fetch_file
from .._types import PathInput, Transform
from .info import DatasetInfo


def download_file(url: str, path: PathInput, md5: str) -> Path:
    return fetch_file(url, path, digest=f"md5:{md5}")


class ImageDataset(Dataset):
    def __init__(
        self,
        images: NDArray[np.uint8],
        labels: NDArray[np.uint8],
        transform: Transform | None = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        image = torch.from_numpy(self.images[index]).to(torch.float32).div_(255)
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])


def read_idx(path: PathInput, shape: tuple[int | None, ...]) -> NDArray[np.uint8]:
    with gzip.open(path, "rb") as source:
        header = source.read(4 + 4 * len(shape))
        if len(header) != 4 + 4 * len(shape):
            raise ValueError(f"Incomplete IDX header in {path}")
        magic, *dimensions = unpack(f">{len(shape) + 1}I", header)
        if magic != 0x0800 + len(shape) or any(
            expected is not None and expected != actual
            for expected, actual in zip(shape, dimensions)
        ):
            raise ValueError(f"Unexpected IDX header in {path}")
        return np.frombuffer(source.read(), dtype=np.uint8).reshape(dimensions).copy()


class IDXDataset(ImageDataset):
    @classmethod
    def _split_files(cls, root: PathInput, train: bool) -> tuple[Path, Path]:
        directory = Path(root) / cls.directory
        prefix = "train" if train else "t10k"
        return (
            directory / f"{prefix}-images-idx3-ubyte.gz",
            directory / f"{prefix}-labels-idx1-ubyte.gz",
        )

    @classmethod
    def download_files(cls, root: PathInput, train: bool | None = None) -> None:
        splits = (True, False) if train is None else (train,)
        for split in splits:
            for path in cls._split_files(root, split):
                download_file(f"{cls.url}/{path.name}", path, cls.checksums[path.name])

    def __init__(
        self,
        root: PathInput,
        train: bool = True,
        download: bool = False,
        transform: Transform | None = None,
    ) -> None:
        if download:
            self.download_files(root, train)
        images, labels = self._split_files(root, train)
        pixels = read_idx(images, (None, 28, 28))
        super().__init__(pixels[:, None], read_idx(labels, (len(pixels),)), transform)


class MNIST(IDXDataset):
    """Handwritten digits from the CVDF mirror.

    Parameters
    ----------
    root : PathInput
        Directory where dataset files are stored.
    train : bool
        Select the training split when true and the test split
        otherwise.
    download : bool
        Fetch missing dataset files when true.
    transform : Transform | None
        Optional callable applied to each image tensor.
    """

    directory = "mnist"
    url = "https://storage.googleapis.com/cvdf-datasets/mnist"
    checksums = {
        "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
        "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
        "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
    }

    @classmethod
    def prepare(cls, root: PathInput) -> None:
        cls.download_files(root)
        for train in (True, False):
            cls(root, train=train)


class FashionMNIST(IDXDataset):
    """Fashion images from Zalando Research.

    Parameters
    ----------
    root : PathInput
        Directory where dataset files are stored.
    train : bool
        Select the training split when true and the test split
        otherwise.
    download : bool
        Fetch missing dataset files when true.
    transform : Transform | None
        Optional callable applied to each image tensor.
    """

    directory = "fashionmnist"
    url = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
    checksums = {
        "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
        "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
        "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
    }

    @classmethod
    def prepare(cls, root: PathInput) -> None:
        cls.download_files(root)
        for train in (True, False):
            cls(root, train=train)


class CIFAR10(ImageDataset):
    """Color images from the official CIFAR-10 binary archive.

    Parameters
    ----------
    root : PathInput
        Directory where dataset files are stored.
    train : bool
        Select the training split when true and the test split
        otherwise.
    download : bool
        Fetch missing dataset files when true.
    transform : Transform | None
        Optional callable applied to each image tensor.
    """

    url = "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz"
    checksum = "c32a1d4ab5d03f1284b67883e8d87530"
    archive_path = Path("cifar10/cifar-10-binary.tar.gz")

    @classmethod
    def download_files(cls, root: PathInput) -> None:
        download_file(cls.url, Path(root) / cls.archive_path, cls.checksum)

    @classmethod
    def prepare(cls, root: PathInput) -> None:
        cls.download_files(root)
        for train in (True, False):
            cls(root, train=train)

    def __init__(
        self,
        root: PathInput,
        train: bool = True,
        download: bool = False,
        transform: Transform | None = None,
    ) -> None:
        if download:
            self.download_files(root)
        path = Path(root) / self.archive_path

        names = (
            [f"data_batch_{i}.bin" for i in range(1, 6)]
            if train
            else ["test_batch.bin"]
        )
        batches = []
        with tarfile.open(path, "r:gz") as archive:
            for name in names:
                member = archive.getmember(f"cifar-10-batches-bin/{name}")
                if not member.isfile() or not member.size or member.size % 3073:
                    raise ValueError(f"Unexpected CIFAR-10 batch: {name}")
                with archive.extractfile(member) as batch:
                    batches.append(
                        np.frombuffer(batch.read(), dtype=np.uint8).reshape(-1, 3073)
                    )
        records = np.concatenate(batches)
        super().__init__(
            records[:, 1:].reshape(-1, 3, 32, 32), records[:, 0], transform
        )


DATASETS = {"mnist": MNIST, "fashionmnist": FashionMNIST, "cifar10": CIFAR10}

IMAGE_SHAPES = {
    "mnist": (1, 28, 28),
    "fashionmnist": (1, 28, 28),
    "cifar10": (3, 32, 32),
}


def native_info(name: str) -> DatasetInfo:
    return DatasetInfo(IMAGE_SHAPES[name], num_classes=10)


def _vision(name: str, *, split: str, root: PathInput, download: bool) -> ImageDataset:
    if split not in ("train", "test"):
        raise ValueError(f"{name} supports train and test splits")
    dataset = DATASETS[name](root, train=split == "train", download=download)
    dataset.info = native_info(name)
    return dataset


def mnist(
    *, split: str = "train", root: PathInput | None = None, download: bool = True
) -> ImageDataset:
    from .api import data_root

    return _vision("mnist", split=split, root=data_root(root), download=download)


def fashionmnist(
    *, split: str = "train", root: PathInput | None = None, download: bool = True
) -> ImageDataset:
    from .api import data_root

    return _vision("fashionmnist", split=split, root=data_root(root), download=download)


def cifar10(
    *, split: str = "train", root: PathInput | None = None, download: bool = True
) -> ImageDataset:
    from .api import data_root

    return _vision("cifar10", split=split, root=data_root(root), download=download)
