"""Resolve YAML, JSON, and bundled experiment references."""

from __future__ import annotations

import json
from collections.abc import Iterable
from importlib.resources import files
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml

from .._types import OptionMapping, Options, PathInput
from .schema import Recipe, plain

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable

_ROOT = files(__package__) / "presets"
PRESETS = {
    task: tuple(
        sorted(
            item.name.removesuffix(".yaml")
            for item in (_ROOT / task).iterdir()
            if item.name.endswith(".yaml")
        )
    )
    for task in ("classification", "generation")
}


def preset_path(task: str, name: str) -> Traversable | None:
    if name in PRESETS.get(task, ()):
        return _ROOT / task / f"{name}.yaml"
    return None


def list_presets() -> tuple[str, ...]:
    """Return the qualified names of all bundled presets.

    Returns
    -------
    tuple[str, ...]
        Qualified IDs of the bundled presets.
    """
    return tuple(f"{task}/{name}" for task, names in PRESETS.items() for name in names)


def _preset(reference: PathInput) -> Traversable | None:
    if isinstance(reference, PathLike):
        return None
    task, _, name = str(reference).partition("/")
    return preset_path(task, name)


def is_preset(reference: PathInput) -> bool:
    return _preset(reference) is not None


def resolve_path(value: PathInput | None, origin: Path) -> str | None:
    if value is None or "://" in str(value):
        return value
    return str((origin / Path(value).expanduser()).resolve())


def resolve_reference(value: PathInput | None, origin: Path) -> PathInput | None:
    if value is None or is_preset(value) or "://" in str(value):
        return value
    if isinstance(value, PathLike):
        return Path(resolve_path(value, origin))
    if Path(str(value)).suffix.lower() in {
        ".yaml",
        ".yml",
        ".json",
        ".pt",
        ".pth",
        ".ckpt",
    }:
        return resolve_path(value, origin)
    return value


def resolve_paths(recipe: Recipe, origin: Path) -> Recipe:
    runtime = recipe.get("runtime") or {}
    for key in ("run_dir", "resume_from"):
        if key in runtime:
            runtime[key] = resolve_path(runtime[key], origin)
    for source in (recipe.get("dataset"), *(recipe.get("evaluation") or {}).values()):
        if isinstance(source, dict):
            for key in ("root", "path"):
                if key in source:
                    source[key] = resolve_path(source[key], origin)
    model = recipe.get("model")
    if isinstance(model, (str, PathLike)):
        recipe["model"] = resolve_reference(model, origin)
    elif isinstance(model, dict) and "weights" in model:
        from ..models.weights import CATALOGUE

        weights = model["weights"]
        if weights is not None and str(weights) not in ({"default"} | CATALOGUE.keys()):
            model["weights"] = resolve_path(weights, origin)
    if isinstance(recipe.get("trainer"), (str, PathLike)):
        recipe["trainer"] = resolve_reference(recipe.trainer, origin)
    return recipe


def load_recipe(
    reference: PathInput, *, _section: Literal["model", "trainer"] | None = None
) -> Recipe:
    """Read an editable recipe from YAML, JSON, or a bundled preset ID.

    Relative data, weights, and output paths are resolved from the recipe file
    or the working directory for a bundled preset.

    Parameters
    ----------
    reference : PathInput
        Path to the input file or a bundled preset ID.

    Returns
    -------
    Recipe
        Editable recipe with resolved file paths.
    """
    preset = _preset(reference)
    path = preset if preset is not None else Path(reference).expanduser().resolve()
    if (
        preset is None
        and not path.is_file()
        and not isinstance(reference, PathLike)
        and not path.suffix
    ):
        raise ValueError(f"Unknown recipe {reference!r}")
    mapping = read_recipe(path)
    if not isinstance(mapping, dict):
        raise ValueError("Recipe must be a mapping")
    original_fields = mapping.keys()
    if _section is not None:
        fields = {_section, "dataset"} if _section == "model" else {_section}
        mapping = {key: value for key, value in mapping.items() if key in fields}
    unknown = original_fields - {"dataset", "model", "trainer", "evaluation", "runtime"}
    if unknown:
        raise ValueError(f"Unknown recipe option {min(unknown)}")
    recipe = Recipe.from_dict(mapping)
    return resolve_paths(recipe, Path.cwd() if preset is not None else path.parent)


def merge_options(base: OptionMapping, overrides: OptionMapping) -> Options:
    result = plain(base)
    for key, value in overrides.items():
        previous = result.get(key)
        if (
            isinstance(previous, dict)
            and isinstance(value, dict)
            and not ("name" in value and value["name"] != previous.get("name"))
        ):
            result[key] = merge_options(previous, value)
        else:
            result[key] = plain(value)
    return result


def _unique_mapping(pairs: Iterable[tuple[str, Any]]) -> Options:
    mapping = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError(f"Recipe keys must be strings, got {key!r}")
        if key in mapping:
            raise ValueError(f"Duplicate recipe key {key!r}")
        mapping[key] = value
    return mapping


class RecipeLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: RecipeLoader, node: yaml.MappingNode) -> Options:
    return _unique_mapping(loader.construct_pairs(node))


RecipeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
)


def read_recipe(path: Path | Traversable) -> Any:
    suffix = Path(path.name).suffix.lower()
    with path.open(encoding="utf-8") as source:
        if suffix not in (".yaml", ".yml", ".json"):
            raise ValueError(
                f"Expected a .yaml, .yml, or .json recipe file, got {path}"
            )
        try:
            if suffix == ".json":
                return json.load(source, object_pairs_hook=_unique_mapping)
            return yaml.load(source, Loader=RecipeLoader)
        except (ValueError, yaml.YAMLError) as error:
            raise ValueError(f"Invalid recipe {path}: {error}") from error
