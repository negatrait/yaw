FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

WORKDIR /build

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY yaw ./yaw

RUN uv sync --locked --no-dev --no-editable


FROM python:3.13-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 yaw \
    && useradd --system --uid 10001 --gid yaw --create-home --home-dir /var/lib/yaw yaw

COPY --from=builder /opt/venv /opt/venv

WORKDIR /workspace

RUN mkdir -p /workspace/.yaw /workspace/corpus \
    && chown -R yaw:yaw /workspace

COPY --chown=yaw:yaw yaw.toml /workspace/yaw.toml

USER yaw

EXPOSE 13306

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:13306/healthz', timeout=3).read()"]

ENTRYPOINT ["yaw", "daemon", "run"]
