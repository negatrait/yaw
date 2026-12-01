"""Session-scoped pre-indexed real-substrate snapshot fixtures for CLI integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.cli.cli_support import _build_cli_alpha_snapshot, _prepare_sample_bundle


@pytest.fixture(scope="session")
def cli_alpha_snapshot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one closed real CocoIndex + SQLite WAL snapshot shared for cloning across CLI tests."""
    return _build_cli_alpha_snapshot(tmp_path_factory.mktemp("cli_alpha_snapshot"))


@pytest.fixture(scope="session")
def cli_sample_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build one reusable 6-doc sample dataset bundle for CLI optimization tests."""
    return _prepare_sample_bundle(tmp_path_factory.mktemp("cli_sample_bundle"), dataset_name="sample")
