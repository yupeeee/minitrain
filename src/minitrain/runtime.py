"""Set up devices and process groups for single-process and distributed runs."""

from __future__ import annotations

import os
import random
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import distributed as dist

from ._types import DeviceInput, OptionMapping, PathInput


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def is_primary() -> bool:
    return not is_distributed() or dist.get_rank() == 0


def seed_training(seed: int) -> None:
    seed += dist.get_rank() if is_distributed() else 0
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _cuda_device(index: int | None) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable in this PyTorch environment. Check PyTorch and the GPU allocation."
        )

    index = torch.cuda.current_device() if index is None else index
    count = torch.cuda.device_count()
    if not 0 <= index < count:
        raise RuntimeError(
            f"CUDA device {index} is unavailable with {count} visible GPU(s). Check runtime.processes."
        )

    device = torch.device("cuda", index)
    torch.cuda.set_device(device)
    try:
        torch.zeros(1, device=device)
        torch.cuda.synchronize(device)
    except RuntimeError as error:
        name = torch.cuda.get_device_name(device)
        major, minor = torch.cuda.get_device_capability(device)
        raise RuntimeError(
            f"CUDA could not execute on {name} (sm_{major}{minor}) with PyTorch. "
            "Check the CUDA build and driver, or set runtime.device to cpu."
        ) from error
    return device


@contextmanager
def distributed(device: DeviceInput = "auto") -> Iterator[torch.device]:
    """Yield the local device and manage the process group when needed."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    launched = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if device.type == "cuda":
        index = int(os.environ["LOCAL_RANK"]) if launched else device.index
        device = _cuda_device(index)

    owns_group = launched and not is_distributed()
    if owns_group:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    try:
        yield device
    finally:
        if owns_group:
            dist.destroy_process_group()


class Unset:
    """Mark an omitted runtime override."""


UNSET = Unset()


@dataclass(frozen=True)
class Runtime:
    device: DeviceInput = "auto"
    seed: int = 0
    run_dir: PathInput | None = None
    resume_from: PathInput | None = None
    processes: int = 1

    @classmethod
    def resolve(cls, settings: OptionMapping, **overrides: Any) -> Runtime:
        return cls(
            **{
                **settings,
                **{
                    key: value for key, value in overrides.items() if value is not UNSET
                },
            }
        )

    def __post_init__(self) -> None:
        if (
            type(self.seed) is not int
            or type(self.processes) is not int
            or self.processes < 1
        ):
            raise ValueError(
                "runtime requires an integer seed and positive process count"
            )


def launch_cli(argv: Sequence[str], *, processes: int) -> None:
    if processes > 1 and "LOCAL_RANK" not in os.environ:
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc-per-node={processes}",
                "-m",
                "minitrain",
                *argv,
            ],
        )


def require_python_workers(runtime: Runtime) -> None:
    if (
        runtime.processes > 1
        and not is_distributed()
        and int(os.environ.get("WORLD_SIZE", "1")) < 2
    ):
        raise ValueError("Launch Python DDP training with torchrun")
