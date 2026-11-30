# Datasets

Load image datasets or build generated data for a PyTorch experiment.

## Example usage

```python
import minitrain as mt

train = mt.load_dataset("mnist", split="train")
points = mt.make_dataset("sphere", num_samples=512, dim=3, seed=42)
images = mt.make_dataset(
    "dummy",
    num_samples=128,
    shape=(1, 28, 28),
    targets={"num_classes": 10},
    seed=7,
)
```

## Python API

```python
load_dataset(name: str, *, split: str = "train",
             root: str | PathLike | None = None, **source_options) -> Dataset
make_dataset(name: str, **options) -> Dataset
dataset_info(dataset: Dataset) -> DatasetInfo | None
```

Import the factories from `minitrain` and `dataset_info` from
`minitrain.datasets`. Both factories accept native dataset names. For
generated datasets and folders, use `make_dataset`.

## Native image sources

`mnist`, `fashionmnist`, and `cifar10` support `split="train"` and
`split="test"`. Each item is `(image: Tensor, label: int)`. Images are
float32 CHW in `[0, 1]` and labels are integers from 0 to 9.

| Name | Image shape |
| --- | --- |
| `mnist`, `fashionmnist` | `(1,28,28)` |
| `cifar10` | `(3,32,32)` |

The default is `download=True`. The data root is
`$XDG_CACHE_HOME/minitrain/data` when `XDG_CACHE_HOME` is set, or
`~/.cache/minitrain/data` otherwise. Set `download=False` (a `bool`) to require
local files. In a recipe, put these options beside `name`. Set an explicit
`split` on native datasets used for validation or testing. For a seeded
holdout from the training data, set `trainer.loader.validation_fraction`.

## Generated datasets

All constructors below return indexable `Dataset` objects. Generated
tensors are float32. Random builders accept `seed: int | None = None`.
A fixed seed reproduces the dataset. Within a dataset, each index gives
the same sample on repeated access.

| Name | Options besides `seed` | Item type and shape |
| --- | --- | --- |
| `sphere` | `num_samples: int`, `dim: int`, `radius: float = 1.0` | `Tensor[dim]`. Uniform on a sphere of the given radius. |
| `ellipse` | `num_samples: int`, `axes: Sequence[float]` of length 2, `dim: int = 2` | `Tensor[dim]`. Uniform angle on an ellipse in the first two coordinates, with zeros in any additional coordinates. |
| `gaussian` | `num_samples: int`, `dim: int`, `mean: array-like \| None = None`, `cov: array-like \| None = None` | `Tensor[dim]`. Defaults to standard normal. An explicit mean has shape `(dim,)`; covariance is symmetric positive semidefinite with shape `(dim,dim)`. |
| `grid` | `bounds: Sequence[tuple[float,float]]`, `points_per_axis: int \| Sequence[int]`. No seed parameter. | `Tensor[len(bounds)]`. Inclusive endpoints, lower endpoint for a singleton axis, last axis varies fastest. |
| `dummy` | `num_samples: int`, `shape: Sequence[int]`, `targets: dict \| None = None` | `Tensor[*shape]`, or a tuple with an integer label for `targets={"num_classes": k}` or a float32 tensor for `targets={"shape": dims}`. Both inputs and tensor targets are standard normal. |

Dummy inputs exercise a pipeline. The diffusion task expects pixels in
`[0, 1]`, so use native image data or supply suitable image tensors.

## Image folders

`make_dataset("image_folder", path=..., targets=None, class_names=None,
mode="RGB") -> Dataset`.

| Parameter | Type | Meaning |
| --- | --- | --- |
| `path` | `str \| PathLike` | Directory containing JPEG, PNG, BMP, GIF, TIFF, or WebP files. |
| `targets` | `Literal["subfolders"] \| None` | Default `None` returns an image tensor. `"subfolders"` returns `(Tensor, int)` and uses the first subfolder as the class. |
| `class_names` | `Sequence[str] \| None` | Optional class vocabulary in label-index order. The default sorts observed class names. |
| `mode` | `Literal["L", "RGB", "RGBA"]` | Pillow conversion mode, with 1, 3, or 4 channels. |

Files are decoded on access in sorted path order. Images are float32 CHW in
`[0, 1]`. Image sizes can vary, so resize or crop before batching or pass a
prepared loader. In recipes, labeled evaluation folders inherit the
training folder's vocabulary. In Python, use
`class_names=train.info.class_names` to keep label IDs consistent.

Built-ins expose `DatasetInfo` through `.info`. Its fields are
`input_shape: tuple[int | None, ...] | None`, `num_classes: int | None`,
and `class_names: tuple[str, ...] | None`. Folder metadata leaves
height and width unknown. Your own PyTorch dataset may expose the same
metadata for recipe inference. To use a dataset by name in a recipe, see
[Extensions](../recipes/README.md#extensions).
