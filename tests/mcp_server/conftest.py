"""Session-scoped pre-indexed real-substrate snapshot fixtures for MCP server tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.mcp_server.mcp_support import _build_apollo_snapshot


@pytest.fixture(scope="session")
def apollo_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one closed real CocoIndex + SQLite WAL snapshot shared read-only for cloning."""
    return _build_apollo_snapshot(tmp_path_factory.mktemp("mcp_apollo_snapshot"))
