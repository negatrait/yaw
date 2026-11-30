"""Thin stdlib plugin hook wrapper delegating to `yaw.runtime.session_hook`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def main() -> int:
    """Ensure `yaw` is importable and delegate to `yaw.runtime.session_hook.main`."""
    if importlib.util.find_spec("yaw") is None:
        repo_root = str(Path(__file__).resolve().parents[4])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
    from yaw.runtime.session_hook import main as run_session_hook

    return run_session_hook(default_mcp_config_path=Path(__file__).resolve().parent.parent / "mcp_config.json")


if __name__ == "__main__":
    raise SystemExit(main())
