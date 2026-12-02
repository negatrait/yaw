"""Shared verification settings; opt-in --live tests are skipped by default."""

import os

import pytest

# Python 3.14's default sysmon core cannot retain testmon's per-test contexts.
os.environ.setdefault("COVERAGE_CORE", "ctrace")

# Prevent LiteLLM from making outbound network calls to GitHub for model prices
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_TELEMETRY", "False")

_HOST_ENV_KEYS = (
    "YAW_API_KEY",
    "OPENAI_API_KEY",
    "YAW_AUTH_TOKEN",
    "YAW_BASE_URL",
    "YAW_EMBEDDING_MODEL",
    "YAW_QA_MODEL",
    "YAW_HTTP_HOST",
    "YAW_HTTP_PORT",
    "YAW_HTTP_PATH",
    "YAW_ALLOWED_HOSTS",
    "YAW_MCP_URL",
)


@pytest.fixture(autouse=True)
def _isolate_host_yaw_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("live") is not None:
        return
    for key in _HOST_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--live",
        action="store_true",
        default=False,
        help="Run opt-in live wire-contract tests against a resident inference service.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--live"):
        return
    skip_live = pytest.mark.skip(reason="need --live option to run")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(skip_live)
