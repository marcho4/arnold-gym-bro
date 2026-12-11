"""Interfaces the Telegram layer depends on, so handlers do not import concrete services."""

from datetime import date, datetime
from typing import Any, Callable, Protocol

Result = dict[str, Any]
Clock = Callable[[], datetime]


class Dialog(Protocol):
    async def replay(self, update_id: int, owner_id: int) -> Result | None: ...

    async def handle_input(
        self, update_id: int, owner_id: int, day: date, text: str, input_type: str = "text"
    ) -> Result: ...

    async def handle_callback(
        self, update_id: int, owner_id: int, day: date, data: str
    ) -> Result: ...

    async def handle_failure(
        self, update_id: int, owner_id: int, day: date, reason: str
    ) -> Result: ...


class Transcriber(Protocol):
    async def transcribe(self, audio: bytes) -> str: ...
