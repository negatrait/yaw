# Security Policy

## Threat Model & Built-In Controls

YAW is designed strictly as a **local-first** retrieval and MCP daemon:

- **Loopback HTTP Isolation:** `yaw daemon` rejects non-loopback `http_host` binds (`INVALID_INPUT`) and runs `_LoopbackGuardMiddleware` to reject missing, non-loopback, or duplicate `Host` and `Origin` headers with HTTP `403` before FastMCP dispatch.
- **Authenticated Control Endpoints:** Local daemon shutdown (`/_internal/stop`) requires `X-Yaw-Control-Token` matching a per-runtime secret stored in `.yaw/control.token` (`0o600` POSIX permissions).
- **Path Traversal Prevention:** All corpus and `wiki:` reads/writes validate normalized relative paths via `resolve_corpus_path` and `resolve_source_path`, rejecting absolute paths, `..` traversal, and symlink escapes outside configured roots.
- **Zero Code/Shell Execution on Corpus Data:** Corpus and wiki files are never executed or eval'd; JSON slip emission rejects `NaN`/`Infinity` (`allow_nan=False`).
- **Secret Redaction:** `yaw config show` / `get` / `set` and CLI/runtime error serialization redact `api_key` values before writing to terminal output or `.yaw/status.json`. Pass API keys via `YAW_API_KEY` or `OPENAI_API_KEY` environment variables—never commit secrets to `yaw.toml`.

## Reporting a Vulnerability

Please open a private security advisory on GitHub at <https://github.com/negatrait/yaw/security/advisories/new> with reproduction details and affected `yaw --version`. Avoid posting unpatched exploit details in public issues.
