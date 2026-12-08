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

YAW uses **adaptive graph retrieval**—returning only the evidence chunks needed per query instead of a flat fixed-`k` cutoff, with low-connectivity queries queuing a wiki slip to disambiguate the evidence trails. When a question requires multiple steps (for instance, *"What is the place of birth of the performer of song Changed It?"*), the target biography (*"Born in Saint James, Port of Spain"*) often shares zero literal words with *"place of birth"*, while sharing terms with the song chunk that names the artist.

YAW preserves that multi-hop geometry instead of collapsing it into one scalar score:

1. **Stage I — Calibrated Nats, `F1a`, & `H0a64` Frontier:** Coarse 4-bit `.ivf` sidecars scan the corpus alongside FTS5 lexical backfill, mapping cosines to exact Beta-tail surprisal nats (`eval_pos_beta_nats_lut`). `F1a` phrase/`NEAR/8` excess-IDF spans enrich Stage-I lexical nats, and `H0a64` hydrates the top $\le 64$ `<f2>` candidates to score pool-centered frontier corroboration (`cor_nats`) in exact Gram effective dimension $d_{\text{eff}}$.
2. **Stage II — $T_u \mathbb{S}^{D-1}$ Tangent Steering & `L4c` Noisy-OR:** Along static citation and PMI edges $u \to v$, `apply_tangent_steer_ops` evaluates `P3a` probed-support query cosines $c_{qd}$ and signed Beta-tail tangent weights on $T_u \mathbb{S}^{D-1}$, diffusing probabilities via `diffuse_citation` and fusing multi-title reference graphs with `L4c` Noisy-OR in a single SQLite snapshot.
3. **Stage III — `D1` Residual, `H_hyper`, `G3` Sheaf Forest, & `E1e` Tail:** When diffusion shifts probability mass away from rank-0 (`tv_scale`), `D1` casts an orthogonal residual ray $q_\perp$ across 4-bit `.ivf` to catch disconnected bridge chunks and `H_hyper` injects dynamic multi-document hyperedges. The `G3` Cellular Sheaf explanatory forest (`sheaf_forest.py`) solves `G_sheaf w = G_raw t_vec` across a 14-plane `AG(3,2)` biplane over `Z_chunk`, Pythagorean-resolvent `Walk`, and `Lex` channels to pin consensus multi-hop bridge paths (`prefix_pos`), seeding `E1e` Boolean-lattice greedy set cover over rotated `<f2>` orthant signs and `uint64` lexical bitmasks—stopping at the `lat_full` coverage cutoff when `top_k=None`, or filling to `top_k=K`.

Open the interactive [retrieval planetarium](docs/assets/planetarium_tangent_viz.html) in a browser. It is a snapshot trace of two real queries, one on a `2wikimultihopqa` index and one on the `yaw/` code index, shown stage by stage.

## Documentation

- [FOUNDATIONAL.md](FOUNDATIONAL.md) — Core design principles
- [docs/architecture.md](docs/architecture.md) — Code layout, SQLite schema, and indexing pipeline
- [docs/retrieval-math.md](docs/retrieval-math.md) — Ranking and graph retrieval details
- [docs/mcp-and-wiki.md](docs/mcp-and-wiki.md) — MCP schema, wiki format, and hooks
- [docs/benchmarks.md](docs/benchmarks.md) — Evaluation harness and benchmark results
- [docs/roadmap.md](docs/roadmap.md) — Upcoming work
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

Built with SQLite FTS5, [CocoIndex](https://cocoindex.io/), [FastMCP](https://gofastmcp.com/), [DSPy](https://dspy.ai/), NumPy, and SciPy.
