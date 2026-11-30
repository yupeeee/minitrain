"""Apply autocast and gradient scaling to training updates."""

from __future__ import annotations

from contextlib import nullcontext
from typing import ContextManager

import torch
from torch import Tensor
from torch import distributed as dist
from torch import nn
from torch.optim import Optimizer

from .._types import OptionMapping, Options
from ..runtime import is_distributed

PRECISIONS = ("auto", "fp32", "bf16", "fp16")


def resolve_precision(precision: str, device: torch.device) -> str:
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {', '.join(PRECISIONS)}")
    if device.type == "cuda" and precision in ("auto", "bf16"):
        with torch.cuda.device(device):
            supported = torch.cuda.is_bf16_supported(including_emulation=False)
        if is_distributed():
            support = torch.tensor(int(supported), device=device)
            dist.all_reduce(support, op=dist.ReduceOp.MIN)
            supported = bool(support.item())
        if supported:
            return "bf16"
        if precision == "bf16":
            raise ValueError("BF16 requires native support on every CUDA rank")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("FP16 training requires CUDA")
    if precision == "bf16" and device.type != "cpu":
        raise ValueError("BF16 training requires CPU or CUDA")
    return "fp32" if precision == "auto" else precision


class MixedPrecision:
    def __init__(self, precision: str, device: torch.device) -> None:
        self.device = device
        self.name = resolve_precision(precision, device)
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.name)
        self.scaler = torch.amp.GradScaler("cuda") if self.name == "fp16" else None

    def autocast(self) -> ContextManager[None]:
        if self.dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def update(
        self,
        loss: Tensor,
        optimizer: Optimizer,
        model: nn.Module,
        grad_clip: float | None,
    ) -> tuple[bool, Tensor | None]:
        scaler = self.scaler
        if scaler is None:
            loss.backward()
        else:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)

        norm = None
        if grad_clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if scaler is None:
            optimizer.step()
            return True, norm

        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        return scaler.get_scale() >= scale, norm

    def state_dict(self) -> Options | None:
        return self.scaler.state_dict() if self.scaler is not None else None

    def load_state_dict(self, state: OptionMapping | None) -> None:
        if self.scaler is not None:
            self.scaler.load_state_dict(state)
