"""Verify dataset decoding, cache behavior, and sample types."""

from __future__ import annotations

import gzip
import io
import struct
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from minitrain import load_dataset
from minitrain.datasets.vision import CIFAR10, read_idx


class DatasetTests(unittest.TestCase):
    def test_idx_checks_header_and_preserves_unsigned_pixels(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "images.gz"
            header = struct.pack(">4I", 2051, 1, 2, 2)
            path.write_bytes(gzip.compress(header + bytes([0, 1, 128, 255])))

            self.assertEqual(read_idx(path, (1, 2, 2)).tolist(), [[[0, 1], [128, 255]]])
            with self.assertRaisesRegex(ValueError, "Unexpected IDX header"):
                read_idx(path, (1, 1, 4))

    def test_cifar10_reads_labels_and_rgb_planes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / CIFAR10.archive_path
            path.parent.mkdir()
            record = bytes([7]) + bytes(1024) + bytes([255]) * 1024 + bytes(1024)
            data = record * 2
            member = tarfile.TarInfo("cifar-10-batches-bin/test_batch.bin")
            member.size = len(data)
            with tarfile.open(path, "w:gz") as archive:
                archive.addfile(member, io.BytesIO(data))

            dataset = load_dataset("cifar10", root=root, split="test", download=False)
            image, label = dataset[0]
            self.assertEqual(len(dataset), 2)
            self.assertEqual(label, 7)
            self.assertEqual(tuple(image.shape), (3, 32, 32))
            self.assertEqual(image[:, 0, 0].tolist(), [0.0, 1.0, 0.0])

    def test_cache_replaces_invalid_content_and_cleans_failed_downloads(self) -> None:
        import hashlib
        from unittest.mock import patch

        from minitrain._download import fetch_file

        with TemporaryDirectory() as directory:
            path = Path(directory) / "cached"
            path.write_bytes(b"stale")
            digest = "sha256:" + hashlib.sha256(b"fresh").hexdigest()
            response = io.BytesIO(b"fresh")
            response.headers = {"Content-Length": "6"}
            with patch("minitrain._download.urlopen", return_value=response):
                with self.assertRaisesRegex(OSError, "Incomplete download"):
                    fetch_file("https://example.test/test", path, digest=digest)
            self.assertEqual(path.read_bytes(), b"stale")
            response = io.BytesIO(b"fresh")
            response.headers = {"Content-Length": "5"}
            with patch(
                "minitrain._download.urlopen", return_value=response
            ) as download:
                self.assertEqual(
                    fetch_file(
                        "https://example.test/test", path, digest=digest
                    ).read_bytes(),
                    b"fresh",
                )
                fetch_file("https://example.test/test", path, digest=digest)
                download.assert_called_once()
            self.assertLessEqual(
                {item.name for item in path.parent.iterdir()}, {"cached", "cached.lock"}
            )

    def test_official_sources_download_only_missing_local_splits(self) -> None:
        from unittest.mock import patch

        from minitrain import Recipe, run_recipe
        from minitrain.datasets.vision import MNIST, FashionMNIST

        def write_idx_splits(root: Path, *, family: str) -> None:
            folder = root / family
            folder.mkdir(parents=True)
            for prefix in ("train", "t10k"):
                images = struct.pack(">4I", 2051, 4, 28, 28) + bytes(4 * 28 * 28)
                labels = struct.pack(">2I", 2049, 4) + bytes((0, 1, 0, 1))
                (folder / f"{prefix}-images-idx3-ubyte.gz").write_bytes(
                    gzip.compress(images)
                )
                (folder / f"{prefix}-labels-idx1-ubyte.gz").write_bytes(
                    gzip.compress(labels)
                )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(
                MNIST,
                "download_files",
                side_effect=lambda root: write_idx_splits(root, family="mnist"),
            ) as download:
                recipe = Recipe(
                    dataset={"name": "mnist", "root": root},
                    model="small_cnn",
                    trainer={"task": "classification", "batch_size": 2},
                    evaluation={
                        "test": {"name": "mnist", "root": root, "split": "test"}
                    },
                )
                run = run_recipe(recipe, device="cpu")
                download.assert_called_once_with(root)
                self.assertEqual(run.batches, 2)
                self.assertIn("test_accuracy", run.history[-1])

            write_idx_splits(root, family="fashionmnist")
            with patch.object(FashionMNIST, "download_files") as download:
                for split in ("train", "test"):
                    dataset = load_dataset(
                        "fashionmnist", root=root, split=split, download=False
                    )
                    self.assertEqual(len(dataset), 4)
                    self.assertEqual(dataset[1][1], 1)
                download.assert_not_called()

    def test_image_folder_modes_and_bad_vocabularies(self) -> None:
        from PIL import Image

        from minitrain import make_dataset

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No supported images"):
                make_dataset("image_folder", path=root)
            image_path = root / "image.png"
            Image.new("RGBA", (3, 2), (0, 128, 255, 255)).save(image_path)
            for mode, channels in (("L", 1), ("RGB", 3), ("RGBA", 4)):
                with self.subTest(mode=mode):
                    dataset = make_dataset("image_folder", path=root, mode=mode)
                    self.assertEqual(dataset[0].shape, (channels, 2, 3))
            with self.assertRaisesRegex(ValueError, "subfolders"):
                make_dataset("image_folder", path=root, targets="subfolders")
            folder = root / "class"
            folder.mkdir()
            image_path.rename(folder / "image.png")
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                make_dataset(
                    "image_folder",
                    path=root,
                    targets="subfolders",
                    class_names=["other"],
                )
