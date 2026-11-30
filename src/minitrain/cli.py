"""Train, evaluate checkpoints, or view training logs."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from importlib import import_module

from .evaluation import evaluate_recipe
from .experiment import run_recipe
from .recipes.io import list_presets, load_recipe
from .runtime import is_primary, launch_cli


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list[:1] == ["logs"]:
        from .viewer.server import main as view_logs

        return view_logs(args_list[1:])
    evaluate = args_list[:1] == ["evaluate"]
    parser = argparse.ArgumentParser(
        prog="minitrain evaluate" if evaluate else "minitrain",
        description=(
            "Evaluate existing checkpoints from a recipe."
            if evaluate
            else "Train from a recipe."
        ),
        epilog=(
            None
            if evaluate
            else "View metrics with minitrain logs <folder>. Bundled presets: "
            + ", ".join(list_presets())
        ),
    )
    parser.add_argument(
        "recipe",
        help=(
            "YAML/JSON evaluation file"
            if evaluate
            else "Bundled preset or YAML/JSON file"
        ),
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        metavar="MODULE",
        help="Import a module that registers custom components. Can be repeated.",
    )
    try:
        options = parser.parse_args(args_list[1:] if evaluate else args_list)
    except SystemExit as error:
        return error.code
    try:
        for module in options.extension:
            import_module(module)
        if evaluate:
            evaluate_recipe(options.recipe, _cli_args=args_list)
        else:
            recipe = load_recipe(options.recipe)
            launch_cli(
                args_list, processes=(recipe.get("runtime") or {}).get("processes", 1)
            )
            result = run_recipe(recipe)
            if is_primary() and os.environ.get("RANK", "0") == "0":
                print(f"Completed epoch {result.epoch} ({result.updates} updates).")
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 2
    return 0
