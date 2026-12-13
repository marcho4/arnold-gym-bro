import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

HTTP_TIMEOUT = httpx.Timeout(connect=10, read=60, write=30, pool=10)
MAX_RETRY_DELAY = 2.0


class GatewayError(Exception):
    """The request failed or the response was unusable."""


def retry_delay(value: str | None) -> float:
    """Seconds to wait from a Retry-After header, bounded and never NaN."""
    if not value:
        return 0.25
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            seconds = 0.25
    if seconds != seconds:
        seconds = 0.25
    return max(0.0, min(seconds, MAX_RETRY_DELAY))


async def post(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    *,
    timeout: httpx.Timeout = HTTP_TIMEOUT,
    **kwargs: Any,
) -> httpx.Response:
    """POST with one bounded retry after 429, 5xx, or transient connection/protocol errors."""
    for attempt in range(2):
        try:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                timeout=timeout,
                **kwargs,
            )
        except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            if attempt == 0:
                await asyncio.sleep(0.25)
                continue
            raise GatewayError("gateway request failed") from exc
        except httpx.HTTPError as exc:
            raise GatewayError("gateway request failed") from exc
        if attempt == 0 and (response.status_code == 429 or 500 <= response.status_code <= 599):
            delay = retry_delay(response.headers.get("Retry-After"))
            await response.aclose()
            await asyncio.sleep(delay)
            continue
        if not response.is_success:
            raise GatewayError(f"gateway HTTP {response.status_code}")
        return response
    raise AssertionError("unreachable")


class ChatCompletions:
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str,
        timeout: httpx.Timeout = HTTP_TIMEOUT,
    ):
        self.client, self.url = client, base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.timeout = api_key, model, timeout

    async def create(self, messages: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
        """The first choice of a completion; refusals and provider errors raise."""
        response = await post(
            self.client,
            self.url,
            self.api_key,
            timeout=self.timeout,
            json={"model": self.model, "stream": False, "messages": messages, **options},
        )
        try:
            choice = response.json()["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict) or choice.get("error") or message.get("refusal"):
                raise ValueError("refused or failed generation")
            return choice
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GatewayError("gateway returned an unusable completion") from exc
