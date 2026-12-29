from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import time

from .tracing import span


@dataclass
class RequestTrace:
    """Safe per-request latency and routing telemetry. Never holds user text or PII."""

    update_id: int
    source: str
    path: str = "unknown"
    intent: str | None = None
    certainty: str | None = None
    confidence: float | None = None
    stages: dict[str, int] = field(default_factory=dict)
    _started: float = field(default_factory=time.perf_counter, repr=False, compare=False)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            with span(name):
                yield
        finally:
            self.mark(name, round((time.perf_counter() - start) * 1000))

    def mark(self, name: str, ms: int) -> None:
        self.stages[name] = self.stages.get(name, 0) + max(0, int(ms))

    def total_ms(self) -> int:
        return round((time.perf_counter() - self._started) * 1000)

    def format_line(self) -> str:
        parts = [
            f"handled update_id={self.update_id}",
            f"source={self.source}",
            f"path={self.path}",
            f"intent={self.intent or 'none'}",
        ]
        if self.certainty is not None:
            parts.append(f"certainty={self.certainty}")
        if self.confidence is not None:
            parts.append(f"conf={self.confidence:.2f}")
        parts.append(f"total_ms={self.total_ms()}")
        for name, ms in self.stages.items():
            parts.append(f"{name}_ms={ms}")
        return " ".join(parts)

    def emit(self, logger: logging.Logger) -> None:
        logger.info("%s", self.format_line())
