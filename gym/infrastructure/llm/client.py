import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import time
from typing import Any

import httpx

from ...application.tracing import Span, span

log = logging.getLogger(__name__)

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


def reasoning_param(effort: str | None) -> dict[str, Any] | None:
    """Convert a reasoning effort setting into the gateway request payload."""
    if effort is None:
        return None
    cleaned = effort.strip()
    if not cleaned:
        return None
    if cleaned.lower() == "disable":
        return {"enabled": False}
    return {"effort": cleaned}


def _extract_usage(usage: Any) -> tuple[Any, Any, Any, Any]:
    if not isinstance(usage, dict):
        return None, None, None, None
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = usage.get("output_tokens")
    prompt_details = usage.get("prompt_tokens_details")
    cached_tokens = (
        prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    )
    if cached_tokens is None:
        cached_tokens = usage.get("prompt_cache_hit_tokens")
    completion_details = usage.get("completion_tokens_details")
    reasoning_tokens = (
        completion_details.get("reasoning_tokens")
        if isinstance(completion_details, dict)
        else None
    )
    return prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens


def _auth_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


async def post(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    *,
    timeout: httpx.Timeout = HTTP_TIMEOUT,
    extra_headers: dict[str, str] | None = None,
    **kwargs: Any,
) -> httpx.Response:
    """POST with one bounded retry after 429, 5xx, or transient connection/protocol errors."""
    for attempt in range(2):
        try:
            with span("http", attempt=attempt + 1) as request:
                response = await client.post(
                    url,
                    headers={**_auth_headers(api_key), **(extra_headers or {})},
                    timeout=timeout,
                    **kwargs,
                )
                request.set(code=response.status_code)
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
        reasoning_effort: str | None = None,
    ):
        self.client, self.url = client, base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model, self.timeout = api_key, model, timeout
        self.reasoning_effort = reasoning_effort

    def _build_body(
        self, messages: list[dict[str, Any]], *, stream: bool, options: dict[str, Any]
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "stream": stream, "messages": messages}
        default_reasoning = reasoning_param(self.reasoning_effort)
        if default_reasoning is not None:
            body["reasoning"] = default_reasoning
        body.update(options)
        if "reasoning" in options and options["reasoning"] is None:
            body.pop("reasoning", None)
        return body

    def _log_call(self, call: Span, started: float, usage: Any, *, stream: bool) -> None:
        ms = round((time.perf_counter() - started) * 1000)
        prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens = _extract_usage(usage)
        call.set(
            tokens_in=prompt_tokens,
            tokens_out=completion_tokens,
            cached=cached_tokens,
            reasoning=reasoning_tokens,
        )
        log.info(
            "llm_call model=%s ms=%d prompt_tokens=%s completion_tokens=%s "
            "cached_tokens=%s reasoning_tokens=%s stream=%s",
            self.model,
            ms,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
            stream,
        )

    async def create(self, messages: list[dict[str, Any]], **options: Any) -> dict[str, Any]:
        """The first choice of a completion; refusals and provider errors raise."""
        with span("llm", model=self.model) as call:
            return await self._create(call, messages, options)

    async def _create(
        self, call: Span, messages: list[dict[str, Any]], options: dict[str, Any]
    ) -> dict[str, Any]:
        started = time.perf_counter()
        response = await post(
            self.client,
            self.url,
            self.api_key,
            timeout=self.timeout,
            json=self._build_body(messages, stream=False, options=options),
        )
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict) or choice.get("error") or message.get("refusal"):
                raise ValueError("refused or failed generation")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise GatewayError("gateway returned an unusable completion") from exc
        usage = body.get("usage") if isinstance(body, dict) else None
        self._log_call(call, started, usage, stream=False)
        return choice

    async def create_stream(
        self,
        messages: list[dict[str, Any]],
        *,
        on_text_delta: Callable[[str], Awaitable[None]] | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Stream a completion over SSE, returning the same choice shape as ``create``."""
        with span("llm", model=self.model, stream=True) as call:
            return await self._create_stream(call, messages, on_text_delta, options)

    async def _create_stream(
        self,
        call: Span,
        messages: list[dict[str, Any]],
        on_text_delta: Callable[[str], Awaitable[None]] | None,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        started = time.perf_counter()
        payload = self._build_body(messages, stream=True, options=options)
        headers = _auth_headers(self.api_key)

        for attempt in range(2):
            yielded = False
            saw_choice = False
            saw_content = False
            text_parts: list[str] = []
            tool_calls_by_index: dict[int, dict[str, Any]] = {}
            finish_reason: str | None = None
            usage: Any = None
            retry_wait: float | None = None

            try:
                async with self.client.stream(
                    "POST",
                    self.url,
                    headers=headers,
                    timeout=self.timeout,
                    json=payload,
                ) as response:
                    call.set(attempts=attempt + 1, code=response.status_code)
                    if attempt == 0 and (
                        response.status_code == 429 or 500 <= response.status_code <= 599
                    ):
                        retry_wait = retry_delay(response.headers.get("Retry-After"))
                    elif not response.is_success:
                        raise GatewayError(f"gateway HTTP {response.status_code}")
                    else:
                        async for line in response.aiter_lines():
                            if not line or line.startswith(":"):
                                continue
                            if not line.startswith("data:"):
                                continue
                            data = line[5:].strip()
                            if not data:
                                continue
                            if data == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                if not isinstance(chunk, dict) or chunk.get("error"):
                                    raise ValueError("stream error chunk")
                                chunk_usage = chunk.get("usage")
                                if isinstance(chunk_usage, dict):
                                    usage = chunk_usage
                                choices = chunk.get("choices")
                                text_piece: str | None = None
                                if choices is not None:
                                    if not isinstance(choices, list):
                                        raise ValueError("invalid choices")
                                    if choices:
                                        choice = choices[0]
                                        if not isinstance(choice, dict) or choice.get("error"):
                                            raise ValueError("stream choice error")
                                        saw_choice = True
                                        fr = choice.get("finish_reason")
                                        if fr is not None:
                                            finish_reason = fr
                                        delta = choice.get("delta")
                                        if delta is not None:
                                            if not isinstance(delta, dict) or delta.get("refusal"):
                                                raise ValueError("refused or invalid delta")
                                            content_piece = delta.get("content")
                                            if content_piece is not None:
                                                if not isinstance(content_piece, str):
                                                    raise ValueError("invalid delta content")
                                                saw_content = True
                                                if content_piece:
                                                    text_piece = content_piece
                                            delta_tools = delta.get("tool_calls")
                                            if delta_tools is not None:
                                                if not isinstance(delta_tools, list):
                                                    raise ValueError("invalid delta tool_calls")
                                                for tc in delta_tools:
                                                    if not isinstance(tc, dict):
                                                        raise ValueError("invalid tool_call chunk")
                                                    idx = tc.get("index", 0)
                                                    if not isinstance(idx, int) or isinstance(idx, bool):
                                                        raise ValueError("invalid tool_call index")
                                                    entry = tool_calls_by_index.setdefault(
                                                        idx,
                                                        {
                                                            "id": "",
                                                            "type": "function",
                                                            "function": {"name": "", "arguments": ""},
                                                        },
                                                    )
                                                    tc_id = tc.get("id")
                                                    if isinstance(tc_id, str) and tc_id:
                                                        entry["id"] = tc_id
                                                    tc_type = tc.get("type")
                                                    if isinstance(tc_type, str) and tc_type:
                                                        entry["type"] = tc_type
                                                    fn = tc.get("function")
                                                    if fn is not None:
                                                        if not isinstance(fn, dict):
                                                            raise ValueError("invalid tool_call function")
                                                        fn_name = fn.get("name")
                                                        if isinstance(fn_name, str) and fn_name:
                                                            entry["function"]["name"] += fn_name
                                                        fn_args = fn.get("arguments")
                                                        if isinstance(fn_args, str):
                                                            entry["function"]["arguments"] += fn_args
                            except (ValueError, KeyError, IndexError, TypeError) as exc:
                                raise GatewayError(
                                    "gateway returned an unusable completion"
                                ) from exc

                            yielded = True
                            if text_piece is not None:
                                call.mark("first_text_ms")
                                text_parts.append(text_piece)
                                if on_text_delta is not None:
                                    await on_text_delta("".join(text_parts))
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                if attempt == 0 and not yielded:
                    await asyncio.sleep(0.25)
                    continue
                raise GatewayError("gateway request failed") from exc
            except httpx.HTTPError as exc:
                raise GatewayError("gateway request failed") from exc

            if retry_wait is not None:
                await asyncio.sleep(retry_wait)
                continue

            if not saw_choice:
                raise GatewayError("gateway returned an unusable completion")

            content: str | None
            if text_parts:
                content = "".join(text_parts)
            elif saw_content and not tool_calls_by_index:
                content = ""
            else:
                content = None
            message: dict[str, Any] = {"content": content}
            if tool_calls_by_index:
                message["tool_calls"] = [
                    tool_calls_by_index[idx] for idx in sorted(tool_calls_by_index)
                ]
            self._log_call(call, started, usage, stream=True)
            return {"message": message, "finish_reason": finish_reason}

        raise AssertionError("unreachable")
