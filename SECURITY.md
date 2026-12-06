# Security Policy

## Threat Model & Built-In Controls

YAW is designed strictly as a **local-first** retrieval and MCP daemon:

- **Loopback Isolation & Non-Loopback Auth:** `yaw daemon` binds loopback by default and permits non-loopback `http_host` binds only when both `auth_token` (`YAW_AUTH_TOKEN`) and `allowed_hosts` are configured; `HttpSecurityMiddleware` rejects unknown, missing, or duplicate `Host` and `Origin` headers with HTTP `403` before FastMCP dispatch and enforces constant-time `Authorization: Bearer` auth (`401`) on `/mcp` (when `auth_token` is set) and non-loopback `/status`.
- **Authenticated Control Endpoints:** Local daemon internal routes (`/_internal/{stop,recall,qa,heal,consolidate}`) require `X-Yaw-Control-Token` matching a per-runtime secret stored in `.yaw/control.token` (`0o600` POSIX permissions) via `hmac.compare_digest`.
- **Path Traversal Prevention:** All corpus and `wiki:` reads/writes validate normalized relative paths via `resolve_corpus_path` and `resolve_source_path`, rejecting absolute paths, `..` traversal, and symlink escapes outside configured roots.
- **Zero Code/Shell Execution on Corpus Data:** Corpus and wiki files are never executed or eval'd; JSON slip emission rejects `NaN`/`Infinity` (`allow_nan=False`).
- **Secret Redaction:** `yaw config show` / `get` / `set` and CLI/runtime error serialization redact `api_key` and `auth_token` values before writing to terminal output or `.yaw/status.json`. Pass API keys via `YAW_API_KEY` or `OPENAI_API_KEY` environment variables—never commit secrets to `yaw.toml`.

## Reporting a Vulnerability

Please open a private security advisory on GitHub at <https://github.com/negatrait/yaw/security/advisories/new> with reproduction details and affected `yaw --version`. Avoid posting unpatched exploit details in public issues.
