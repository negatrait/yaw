"""FIFO log rotation and noise-suppression configuration for YAW."""

import contextlib
import logging
import os
from collections import deque
from pathlib import Path
from typing import override

from yaw.core.toml_io import write_via_temp_atomic

_QUIET_PREFIXES = ("httpx", "httpx2", "httpcore", "openai", "urllib3", "litellm", "LiteLLM")
_QUIET_EXACT = frozenset(_QUIET_PREFIXES)
_QUIET_DOT_PREFIXES = tuple([f"{prefix}." for prefix in _QUIET_PREFIXES])
_QUIET_LOGGERS = (*_QUIET_PREFIXES, "LiteLLM Router", "LiteLLM Proxy")


_EMIT_ERRORS = (OSError, ValueError, TypeError, LookupError, ArithmeticError, UnicodeError)


class FIFOLineRotatingHandler(logging.Handler):
    """A logging handler that maintains at most `max_lines` in a FIFO ring buffer on disk."""

    def __init__(
        self, filename: str | Path, max_lines: int = 500, encoding: str = "utf-8", flush_interval: int = 50
    ) -> None:
        super().__init__()
        self.filename = Path(filename)
        self.max_lines = max(1, max_lines)
        self.encoding = encoding
        self.flush_interval = max(1, flush_interval)
        self._buffer: deque[str] = deque(maxlen=self.max_lines)
        self._unflushed: int = 0
        with contextlib.suppress(OSError):
            self.filename.parent.mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_existing(self) -> None:
        with contextlib.suppress(OSError):
            lines = self.filename.read_text(encoding=self.encoding).splitlines()
            self._buffer.extend(lines[-self.max_lines :])

    @override
    def emit(self, record: logging.LogRecord) -> None:
        self.acquire()
        try:
            for line in self.format(record).splitlines():
                self._buffer.append(line)
            self._unflushed += 1
            if self._unflushed >= self.flush_interval or record.levelno >= logging.ERROR:
                self.flush()
        except RecursionError:
            raise
        # logging.Handler.emit delegates format/flush failures to handleError without crashing callers.
        except _EMIT_ERRORS:
            self.handleError(record)
        finally:
            self.release()

    @override
    def flush(self) -> None:
        self.acquire()
        try:
            exists = self.filename.exists()
            if (self._unflushed == 0 and exists) or (not self._buffer and not exists):
                return
            try:
                content = "\n".join(self._buffer) + ("\n" if self._buffer else "")
                write_via_temp_atomic(
                    self.filename,
                    lambda t: t.write_text(content, encoding=self.encoding),
                )
                self._unflushed = 0
            except OSError:
                pass
        finally:
            self.release()

    @override
    def close(self) -> None:
        self.acquire()
        try:
            if self._unflushed > 0:
                self.flush()
        finally:
            self.release()
        super().close()


class SuppressThirdPartyInfoFilter(logging.Filter):
    """Filter to suppress noisy INFO chatter from upstream litellm, httpx, httpx2, and openai."""

    @override
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING or not (
            record.name in _QUIET_EXACT or record.name.startswith(_QUIET_DOT_PREFIXES)
        )


def get_logger(name: str = "yaw") -> logging.Logger:
    """Return a named logger under the YAW logging hierarchy."""
    return logging.getLogger(name)


def configure_logging(
    log_file: str | Path | None = None,
    level: int | str = logging.INFO,
    max_lines: int = 500,
    quiet_third_party: bool = True,
    disable_tqdm: bool = True,
) -> list[logging.Handler]:
    """Configure stream and FIFO-rotating file handlers, silencing chatty third-party loggers."""
    if disable_tqdm:
        os.environ.setdefault("TQDM_DISABLE", "1")

    os.environ.setdefault("LITELLM_LOG", "WARNING")
    os.environ.setdefault("LITELLM_SUPPRESS_DEBUG_INFO", "True")
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    os.environ.setdefault("LITELLM_TELEMETRY", "False")

    if quiet_third_party:
        for name in _QUIET_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)

    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        handlers.append(FIFOLineRotatingHandler(log_file, max_lines=max_lines))
    if quiet_third_party:
        flt = SuppressThirdPartyInfoFilter()
        for h in handlers:
            h.addFilter(flt)

    # force=True reconfigures any previously installed handlers
    logging.basicConfig(level=level, handlers=handlers, force=True)
    return handlers
