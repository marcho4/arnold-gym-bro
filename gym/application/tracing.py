"""Trace and span logging: how long every step of one update took.

Every update gets a trace ID. A ``span`` logs one line when its step ends, with its parent
and its offset from the start of the trace, so the lines of one trace form a tree. The
current span lives in a context variable: tasks and threads started inside a span inherit
it, and nothing has to be passed through call signatures. Outside a trace spans do nothing.

Attributes must be technical metadata only: never user text, names or Telegram IDs.
``python -m gym.tracelog`` turns these lines into a report.
"""

import asyncio
import itertools
import logging
import secrets
import time
from contextvars import ContextVar
from typing import Any

log = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s trace=%(trace)s %(message)s"
NO_TRACE = "-"

_current: ContextVar["Span | None"] = ContextVar("current_span", default=None)


class _Trace:
    def __init__(self) -> None:
        self.id = secrets.token_hex(6)
        self.started = time.perf_counter()
        self.span_ids = itertools.count(1)


class Span:
    """A timed step. Use as ``with span("name"):``; the line is logged on exit."""

    def __init__(self, name: str, attrs: dict[str, Any], *, new_trace: bool = False):
        self.name, self.attrs, self._new_trace = name, attrs, new_trace
        self._trace: _Trace | None = None

    def __enter__(self) -> "Span":
        parent = _current.get()
        if self._new_trace:
            if parent is not None:
                self.attrs["link"] = parent._trace.id
            self._trace, self._parent_id = _Trace(), 0
        elif parent is not None:
            self._trace, self._parent_id = parent._trace, parent._id
        else:
            return self  # outside a trace
        self._id = next(self._trace.span_ids)
        self._token = _current.set(self)
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._trace is None:
            return
        ended = time.perf_counter()
        if exc_type is None:
            status = "ok"
        elif issubclass(exc_type, asyncio.CancelledError):
            status = "cancelled"
        else:
            status = exc_type.__name__
        try:
            log.info(
                "span id=%d parent=%d name=%s start_ms=%d ms=%d status=%s%s",
                self._id, self._parent_id, self.name,
                round((self._started - self._trace.started) * 1000),
                round((ended - self._started) * 1000),
                status,
                "".join(f" {key}={_plain(value)}" for key, value in self.attrs.items()),
            )
        finally:
            _current.reset(self._token)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def mark(self, name: str) -> None:
        """Record the time since the span started, the first time only."""
        if self._trace is not None and name not in self.attrs:
            self.attrs[name] = round((time.perf_counter() - self._started) * 1000)


def _plain(value: Any) -> str:
    return "_".join(str(value).split()) or NO_TRACE


def span(name: str, **attrs: Any) -> Span:
    return Span(name, attrs)


def start_trace(name: str, **attrs: Any) -> Span:
    """The root span of a new trace. Started inside another trace, it logs a ``link`` to it."""
    return Span(name, attrs, new_trace=True)


def annotate(**attrs: Any) -> None:
    """Add attributes to the current span, if there is one."""
    current = _current.get()
    if current is not None:
        current.set(**attrs)


def current_trace_id() -> str | None:
    current = _current.get()
    return current._trace.id if current is not None else None


class TraceFilter(logging.Filter):
    """Puts the trace ID on every record, so older log lines join their trace too."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace = current_trace_id() or NO_TRACE
        return True


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.addFilter(TraceFilter())
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)
