"""Construct fresh models or restore them for inference."""

from __future__ import annotations

import json
from collections.abc import Callable
from inspect import signature
from os import PathLike
from pathlib import Path
from typing import Any

from torch import nn

from .._registry import Registry
from .._types import DeviceInput, OptionMapping, Options, PathInput
from ..datasets.info import DatasetInfo
from ..runtime import UNSET, Unset
from .convnet import ConvNet
from .resnet import ResNet
from .small_cnn import SmallCNN
from .unet import DiffusionUNet
from .vit import VisionTransformer
from .weights import CATALOGUE, apply_weights, load_weights, read_weights

RECIPE_SUFFIXES = {".yaml", ".yml", ".json"}
WEIGHT_SUFFIXES = {".ckpt", ".pt", ".pth"}


TASK_MODELS = {
    "classification": {
        "small_cnn": SmallCNN,
        "convnet": ConvNet,
        "resnet": ResNet,
        "vit": VisionTransformer,
    },
    "generation": {"unet": DiffusionUNet},
}
MODEL_FACTORIES = {
    name: model for models in TASK_MODELS.values() for name, model in models.items()
}


def model_config(model: nn.Module) -> Options | None:
    spec = getattr(model, "_minitrain_spec", None)
    if spec is not None and any(
        spec["name"] in group for group in TASK_MODELS.values()
    ):
        if MODEL_FACTORIES[spec["name"]] is not type(model):
            return None
    return spec


_MODELS = Registry("model", MODEL_FACTORIES)


def register_model(name: str, factory: Callable[..., nn.Module]) -> None:
    """Register a factory that accepts architecture keywords and returns a PyTorch module.

    Parameters
    ----------
    name : str
        Registered name.
    factory : Callable[..., nn.Module]
        Callable that constructs the registered component.
    """
    _MODELS.add(name, factory)


def validate_architecture(
    spec: OptionMapping, *, partial: bool = False
) -> Callable[..., nn.Module]:
    name = spec["name"]
    factory = _MODELS.get(name)
    constructor = signature(factory)
    kwargs = {
        key: value
        for key, value in spec.items()
        if key not in {"name", "weights", "use_ema"}
    }
    try:
        if partial:
            constructor.bind_partial(**kwargs)
        else:
            constructor.bind(**kwargs)
    except TypeError as error:
        raise ValueError(f"model.{name}: {error}") from error
    return factory


def _construct(name: str, **options: Any) -> nn.Module:
    factory = validate_architecture({"name": name, **options})
    model = factory(**options)
    if model_config(model) is None or not any(
        name in group for group in TASK_MODELS.values()
    ):
        model._minitrain_spec = {
            "name": name,
            **json.loads(json.dumps(options, allow_nan=False)),
        }
    return model


def make_model(
    name: str,
    *,
    weights: PathInput | None = None,
    use_ema: bool = True,
    **architecture: Any,
) -> nn.Module:
    """Construct a registered model in training mode.

    Pass architecture options such as ``in_channels`` and ``num_classes`` after
    the model name. Optional ``weights`` initializes the model from a state
    dict or checkpoint. It uses EMA weights when present and ``use_ema`` is true.

    Parameters
    ----------
    name : str
        Registered name.
    weights : PathInput | None
        Path to a checkpoint or a PyTorch state dict.
    use_ema : bool
        Prefer exponential moving average weights when available.
    architecture : Any
        Keyword arguments forwarded to the model constructor.

    Returns
    -------
    nn.Module
        Initialized model in training mode.
    """
    model = _construct(name, **architecture)
    if weights is not None:
        load_weights(model, weights, use_ema=use_ema)
    return model.train()


def is_weight_reference(name: PathInput) -> bool:
    from .weights import artifact_suffix

    suffix = artifact_suffix(name)
    return (
        suffix in WEIGHT_SUFFIXES
        or str(name).startswith("https://")
        or (isinstance(name, PathLike) and suffix not in RECIPE_SUFFIXES)
    )


def infer_dimensions(spec: OptionMapping, info: DatasetInfo | None) -> Options:
    spec = dict(spec)
    name = spec["name"]
    if info is None or not any(name in group for group in TASK_MODELS.values()):
        return spec
    shape = info.input_shape
    defaults = {}
    if shape and len(shape) == 3:
        defaults["in_channels"] = shape[0]
        if name == "vit":
            if shape[1] is not None and shape[1] == shape[2]:
                defaults["image_size"] = shape[1]
            elif "image_size" not in spec:
                raise ValueError(
                    "model.image_size is required for unknown or non-square images"
                )
    if name in TASK_MODELS["classification"]:
        defaults["num_classes"] = info.num_classes
    for key, value in defaults.items():
        if value is not None and spec.setdefault(key, value) != value:
            raise ValueError(f"model.{key} disagrees with dataset metadata ({value})")
    return spec


def resolve_model_reference(
    name: PathInput,
    *,
    architecture: OptionMapping | None = None,
    info: DatasetInfo | None = None,
    chain: tuple[str, ...] = (),
) -> Options | PathInput:
    from ..datasets.vision import IMAGE_SHAPES, native_info
    from ..recipes.io import is_preset, load_recipe, merge_options

    architecture = architecture or {}
    if is_weight_reference(name) or str(name) in CATALOGUE:
        if architecture:
            raise ValueError(
                "A checkpoint reference already specifies its architecture"
            )
        return name
    if Path(str(name)).suffix.lower() not in RECIPE_SUFFIXES and not is_preset(name):
        return infer_dimensions({"name": name, **architecture}, info)
    key = str(name) if is_preset(name) else str(Path(name).expanduser().resolve())
    if key in chain:
        raise ValueError("Cyclic model reference: " + " -> ".join((*chain, key)))
    recipe = load_recipe(name, _section="model")
    spec = recipe.get("model")
    dataset = recipe.get("dataset")
    if isinstance(dataset, dict):
        dataset = dataset["name"]
    if info is None and dataset in IMAGE_SHAPES:
        info = native_info(dataset)
    if isinstance(spec, (str, PathLike)):
        return resolve_model_reference(
            spec, architecture=architecture, info=info, chain=(*chain, key)
        )
    if not isinstance(spec, dict):
        raise ValueError(f"{name} has no model description")
    return infer_dimensions(merge_options(spec, architecture), info)


def load_model(
    name: PathInput,
    *,
    weights: PathInput | None | Unset = UNSET,
    device: DeviceInput = "cpu",
    use_ema: bool | Unset = UNSET,
    **architecture: Any,
) -> nn.Module:
    """Load a model by name, recipe reference, or minitrain checkpoint.

    A checkpoint supplies its architecture and returns a model in evaluation
    mode, on CPU by default. Use ``use_ema=False`` to select raw checkpoint
    weights. For a plain state dict, specify the architecture and pass the
    file as ``weights``. Omitted weights inherit the recipe's setting.
    For a model name or recipe, pass ``weights=None`` for a fresh model.

    Parameters
    ----------
    name : PathInput
        Registered model name, recipe reference, or checkpoint path.
    weights : PathInput | None | Unset
        Weight file override for a model name or recipe. None requests
        fresh weights.
    device : DeviceInput
        Device selector, such as "cpu", "cuda", or "auto".
    use_ema : bool | Unset
        Prefer exponential moving average weights when available.
    architecture : Any
        Keyword arguments forwarded to the model constructor.

    Returns
    -------
    nn.Module
        Model on the requested device, in evaluation mode when weights
        are loaded.
    """
    spec = resolve_model_reference(name, architecture=architecture)
    if not isinstance(spec, dict):
        if weights is not UNSET:
            raise ValueError("A checkpoint reference already specifies weights")
        state, saved = read_weights(spec, use_ema=True if use_ema is UNSET else use_ema)
        if saved is None:
            raise ValueError(
                "Weights have no model_spec. Supply an architecture and weights separately."
            )
        return apply_weights(make_model(**saved), state, saved).to(device).eval()
    if weights is not UNSET:
        spec["weights"] = weights
    if use_ema is not UNSET:
        spec["use_ema"] = use_ema
    instance = make_model(**spec).to(device)
    return instance if spec.get("weights") is None else instance.eval()
