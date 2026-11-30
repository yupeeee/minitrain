"""Maintain an exponential moving average of model parameters."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .._types import OptionMapping, Options


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.decay = decay

    def state_dict(self) -> Options:
        return self.model.state_dict()

    def load_state_dict(self, state: OptionMapping) -> tuple[list[str], list[str]]:
        return self.model.load_state_dict(state)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for average, parameter in zip(self.model.parameters(), model.parameters()):
            average.lerp_(parameter, 1 - self.decay)
        for average, buffer in zip(self.model.buffers(), model.buffers()):
            average.copy_(buffer)
