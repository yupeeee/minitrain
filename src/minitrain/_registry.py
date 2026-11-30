"""Register and retrieve factories by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

Factory = TypeVar("Factory", bound=Callable[..., object])


class Registry(Generic[Factory]):
    def __init__(self, kind: str, entries: dict[str, Factory] | None = None) -> None:
        self.kind = kind
        self.entries = {} if entries is None else entries

    def add(self, name: str, factory: Factory) -> None:
        if not isinstance(name, str) or not name or not callable(factory):
            raise ValueError(
                f"Provide a nonempty {self.kind} name and callable factory"
            )
        if name in self.entries:
            raise ValueError(f"{self.kind.capitalize()} {name!r} is already registered")
        self.entries[name] = factory

    def get(self, name: str) -> Factory:
        if not isinstance(name, str) or name not in self.entries:
            raise ValueError(
                f"Unknown {self.kind} {name!r}. Available: {', '.join(self.names())}"
            )
        return self.entries[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.entries))
