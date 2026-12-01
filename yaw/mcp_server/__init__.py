"""MCP server package exporting lazy Streamable HTTP adapter facade (`create_mcp_app`, `serve_http`)."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .server import create_mcp_app, serve_http

_PUBLIC_API: dict[str, str] = {
    "create_mcp_app": ".server",
    "serve_http": ".server",
}

__all__ = ["create_mcp_app", "serve_http"]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
