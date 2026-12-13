import json
from dataclasses import asdict
from typing import Any

import httpx

from ...application.ports import ProgramContext, ProgramError
from .client import ChatCompletions, GatewayError
from .prompts import PROGRAM_PROMPT

# The answer is long and the model reasons at length before it: allow minutes.
PROGRAM_TIMEOUT = httpx.Timeout(connect=10, read=900, write=30, pool=10)
EFFORT = "xhigh"
MAX_TOKENS = 64000
MAX_PROGRAM = 12000


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


class LlmProgramWriter:
    def __init__(self, completions: ChatCompletions, effort: str | None = EFFORT):
        self.completions = completions
        self.model = completions.model
        self.effort = effort

    async def write(self, context: ProgramContext) -> str:
        messages = [
            {"role": "system", "content": PROGRAM_PROMPT},
            {"role": "user", "content": _dump(asdict(context))},
        ]
        options: dict[str, Any] = {"max_tokens": MAX_TOKENS}
        if self.effort is not None:
            options["reasoning"] = {"effort": self.effort}
        try:
            choice = await self.completions.create(messages, **options)
        except GatewayError as error:
            raise ProgramError("program generation failed") from error
        text = choice["message"].get("content")
        if choice.get("finish_reason") == "length" or not isinstance(text, str) or not text.strip():
            raise ProgramError("incomplete program")
        text = text.strip()
        return text if len(text) <= MAX_PROGRAM else text[: MAX_PROGRAM - 1] + "…"
