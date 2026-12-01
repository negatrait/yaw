"""Offline 4-stage DSPy GEPA optimization over the canonical YawRuntime engine."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from yaw.optimize.overlay import Pass2DeltaReport, evaluate_scout_pass2_delta
    from yaw.optimize.qa_metrics import qa_gepa_metric
    from yaw.optimize.runner import optimize_dspy
    from yaw.optimize.scout_metrics import scout_gepa_metric

_PUBLIC_API: dict[str, str] = {
    "Pass2DeltaReport": ".overlay",
    "evaluate_scout_pass2_delta": ".overlay",
    "optimize_dspy": ".runner",
    "qa_gepa_metric": ".qa_metrics",
    "scout_gepa_metric": ".scout_metrics",
}

__all__ = [
    "Pass2DeltaReport",
    "evaluate_scout_pass2_delta",
    "optimize_dspy",
    "qa_gepa_metric",
    "scout_gepa_metric",
]


def __getattr__(name: str) -> Any:
    if (mod_name := _PUBLIC_API.get(name)) is not None:
        val = getattr(importlib.import_module(mod_name, __name__), name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
