import json
import re
from dataclasses import asdict

import httpx
from pydantic import BaseModel, ValidationError

from ...application.ports import HypeContext, HypeError
from .client import ChatCompletions, GatewayError
from .prompts import HYPE_PROMPT
from .schemas import strict_schema

# The user waits for the picture: a short answer or none.
HYPE_TIMEOUT = httpx.Timeout(connect=5, read=12, write=10, pool=5)
MAX_PHRASE = 70
MAX_TOKENS = 200
# What the picture fonts draw. Anything else (emoji, other scripts) is dropped.
UNSUPPORTED = re.compile(r"[^A-Za-zА-Яа-яЁё0-9 .,!?:;%+\-—–«»\"'()№×/]")
EDGES = " \t\"'«»“”„-—–"


class HypeModel(BaseModel):
    phrase: str


SCHEMA = strict_schema(HypeModel)


def clean_phrase(text: str) -> str:
    """The phrase as the picture can draw it; raises ``HypeError`` when nothing usable is left."""
    text = UNSUPPORTED.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(EDGES).strip()
    if not re.search(r"[A-Za-zА-Яа-яЁё]", text) or len(text) > MAX_PHRASE:
        raise HypeError("unusable phrase")
    return text


class LlmHypeWriter:
    def __init__(self, completions: ChatCompletions):
        self.completions = completions

    async def phrase(self, context: HypeContext) -> str:
        payload = json.dumps(asdict(context), ensure_ascii=False, allow_nan=False, default=str)
        try:
            choice = await self.completions.create(
                [
                    {"role": "system", "content": HYPE_PROMPT},
                    {"role": "user", "content": payload},
                ],
                temperature=1,
                max_tokens=MAX_TOKENS,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "share_phrase_v1", "strict": True, "schema": SCHEMA},
                },
            )
            if choice.get("finish_reason") not in (None, "stop"):
                raise ValueError("incomplete generation")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
            parsed = HypeModel.model_validate_json(content)
        except (GatewayError, ValidationError, ValueError, KeyError, TypeError) as exc:
            raise HypeError("could not write the phrase") from exc
        return clean_phrase(parsed.phrase)
