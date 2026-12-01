"""CLI package exporting lazy entrypoint facade (`cli_entrypoint`, `main`)."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import cli_entrypoint, main

_PUBLIC_API: dict[str, str] = {
    "cli_entrypoint": ".app",
    "main": ".app",
}

__all__ = ["cli_entrypoint", "main"]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
