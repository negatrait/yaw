# YAW

[![CI](https://github.com/negatrait/yaw/actions/workflows/ci.yml/badge.svg)](https://github.com/negatrait/yaw/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A local search index and Markdown wiki for coding and research agents.

YAW indexes your files into a single SQLite database alongside optional Markdown notes (`.yaw/raw`) and summaries (`.yaw/wiki`). It keeps pointers instead of duplicating your files, checks disk hashes on every read, and serves results over CLI or MCP.

## Quickstart

Requires Python 3.12–3.14 and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync --locked
uv run --locked yaw init --corpus .
uv run --locked yaw daemon start
uv run --locked yaw doctor
```

Query the index, check note freshness, or stop the daemon:

```powershell
uv run --locked yaw recall "how does config loading work" --top-k 5
uv run --locked yaw lint
uv run --locked yaw daemon stop
```

`yaw init` auto-detects local Ollama or `llama.cpp` endpoints (or `OPENAI_API_KEY` / `YAW_API_KEY`) and writes `yaw.toml`. Leave `qa_model = ""` to run search and MCP without a chat model. For container deployments, see [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml).

## Connecting an Agent

The daemon exposes a Streamable HTTP MCP server at `http://127.0.0.1:13306/mcp`:

```json
{
  "mcpServers": {
    "yaw": {
      "type": "http",
      "url": "http://127.0.0.1:13306/mcp"
    }
  }
}
```

Available MCP tools and resources:

- **Tools:** `recall`, `expand_neighbors`, `read_chunk`, `write`
- **Resources:** `yaw://status`, `yaw://wiki`, `yaw://wiki/{slug*}`, `yaw://chunk/{chunk_id}`

For workspace plugin integration (including the self-contained stdlib MCP session hook under `.agents/plugins/yaw/hooks/`), see [plugin.json](.agents/plugins/yaw/plugin.json) and [hooks.json](.agents/plugins/yaw/hooks.json).

## Notes, Wiki & QA

- **Raw notes:** `yaw ingest <file-or-url>` saves external files or pages as Markdown under `.yaw/raw`.
- **Wiki cards:** Notes under `.yaw/wiki` record the file paths, line ranges, and hashes they cite. `yaw lint` reports cards whose source files have changed; `yaw lint --fix` queues updates when a chat model is configured.
- **Question answering:** With `qa_model` configured in `yaw.toml`, `yaw qa "<question>"` runs multi-step search with inline source citations.

## How Retrieval Works

Conventional search reduces semantic similarity, keyword matches, and links into one scalar score and truncates at a fixed `top-k`. When a question requires two steps (for instance, *"What is the place of birth of the performer of song Changed It?"*), the target biography (*"Born in Saint James, Port of Spain"*) often shares zero literal words with *"place of birth"*, while sharing many words with the song chunk that names the artist.

YAW keeps the full geometry instead of collapsing it early:

1. **Concatenated coordinate blocks ($\oplus$):** Each candidate passage is lifted into four equal-energy coordinate blocks—dense `embeddinggemma-2` directions, intra-orthant `Dense − RaBitQ` offsets, `FTS5` lexical axes, and the steered citation/PMI graph resolvent $K_q = (I - \tfrac{1}{2} W_q)^{-1}(\tfrac{1}{2} W_q)$.
2. **Spherical tangent steering:** Along a graph edge $u \to v$, YAW projects onto the tangent plane orthogonal to $u$ to test whether the step moves toward the query rather than riding $u$'s coattails.
3. **Conical `NNLS` halting:** A random forest of subspace trees solves positive-overlap `NNLS`, setting redundant duplicates and unlinked distractors to exact `0` weight so the returned set stops at the smallest connected explanation.

Open the interactive [3D retrieval geometry visualization](docs/assets/planetarium_tangent_viz.html) in a browser to inspect real embeddings, tangent planes, and block ablations on both `2wikimultihopqa` and `yaw/` code queries.

## Documentation

- [FOUNDATIONAL.md](FOUNDATIONAL.md) — Core design principles
- [docs/architecture.md](docs/architecture.md) — Code layout, SQLite schema, and indexing pipeline
- [docs/retrieval-math.md](docs/retrieval-math.md) — Ranking and graph retrieval details
- [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md) — MCP schema, wiki format, and hooks
- [docs/benchmarks.md](docs/benchmarks.md) — Evaluation harness and benchmark results
- [docs/roadmap.md](docs/roadmap.md) — Upcoming work
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

Built with SQLite FTS5, [CocoIndex](https://cocoindex.io/), [FastMCP](https://gofastmcp.com/), [DSPy](https://dspy.ai/), NumPy, and SciPy.
