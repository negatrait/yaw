"""Watchdog throughput comes from the llama.cpp Prometheus endpoint of the configured inference server."""

import pytest

import scripts.watchdog as watchdog
from tests.wire_replay import start_wire_replay_server


@pytest.fixture
def metrics_server():
    server, state = start_wire_replay_server(metrics_tps=151.37)
    try:
        yield str(state["base_url"]), state["requests"]
    finally:
        server.shutdown()
        server.server_close()


def test_generation_throughput_is_read_from_the_server_root_metrics_route(metrics_server):
    base_url, seen = metrics_server
    metrics = watchdog.get_llm_server_metrics(base_url, "secret")
    assert metrics == {"server_up": True, "llm_tps": 151.4}
    assert [(path, auth) for path, auth, _ in seen] == [("/metrics", "Bearer secret")]


def test_unreachable_server_reports_down_not_zero():
    assert watchdog.get_llm_server_metrics("http://127.0.0.1:9/v1", "k") == {"server_up": False}


def test_server_without_the_generation_gauge_reports_up_without_throughput(monkeypatch, metrics_server):
    base_url, _ = metrics_server
    monkeypatch.setattr(watchdog, "_PROMETHEUS_TPS", "llamacpp:absent")
    assert watchdog.get_llm_server_metrics(base_url, "k") == {"server_up": True, "llm_tps": None}
