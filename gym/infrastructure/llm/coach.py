import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
import json
from typing import Any

from pydantic import ValidationError

from ...application.ports import CoachContext, CoachError, CoachReply, HistoryQuery, HistorySearch
from ...application.routing import MessageIntent
from ...domain.errors import DomainError
from ...domain.profile import ProfilePatch, patched
from .client import ChatCompletions, GatewayError
from .interpreter import stated
from .prompts import COACH_LIGHT_PROMPT, COACH_NO_PROGRAM_NOTE, COACH_PROGRAM_NOTE, COACH_PROMPT
from .schemas import HistoryQueryArgs, ProfileArgs, strict_schema

MAX_TOOL_CALLS = 6
MAX_ANSWER = 16000
PARTIAL = (
    "\n\nАнализ частичный: часть записей или подробностей не вошла в выборку, "
    "цифры относятся к полученным данным."
)

FAST_COACH_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.COACH_GENERAL,
    MessageIntent.COACH_PROFILE,
    MessageIntent.COACH_TECHNIQUE,
    MessageIntent.COACH_NUTRITION,
})
LIGHT_PROMPT_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.COACH_GENERAL,
    MessageIntent.COACH_PROFILE,
})
PROFILE_ONLY_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.COACH_PROFILE,
    MessageIntent.COACH_TECHNIQUE,
    MessageIntent.COACH_NUTRITION,
})
PRUNABLE_CONTEXT_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.COACH_TECHNIQUE,
    MessageIntent.COACH_NUTRITION,
})

QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_workouts",
        "description": (
            "Read saved workouts for an inclusive date range (at most 367 days). exercise is an "
            "exact name or null for all. Start with offset=0 and follow next_offset while "
            "has_more is true. Returns sets (including warmup flag), RIR, notes and plans; "
            "deleted entries are excluded."
        ),
        "strict": True,
        "parameters": strict_schema(HistoryQueryArgs),
    },
}
PROFILE_TOOL = {
    "type": "function",
    "function": {
        "name": "update_profile",
        "description": (
            "Remember facts the user explicitly stated about themselves in the new message. "
            "Use null for every field that was not stated. A text field replaces the stored one: "
            "include what is still true in it."
        ),
        "strict": True,
        "parameters": strict_schema(ProfileArgs),
    },
}


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str)


def _tools_for(intent: MessageIntent | None) -> list[dict[str, Any]]:
    if intent is MessageIntent.COACH_GENERAL:
        return []
    if intent in PROFILE_ONLY_INTENTS:
        return [PROFILE_TOOL]
    return [QUERY_TOOL, PROFILE_TOOL]


def _build_messages(
    text: str, context: CoachContext, intent: MessageIntent | None
) -> list[dict[str, Any]]:
    if intent in LIGHT_PROMPT_INTENTS:
        payload: dict[str, Any] = {
            "message": text,
            "context": {
                "today": context.today,
                "profile": context.profile,
                "conversation": context.conversation,
            },
        }
        return [
            {"role": "system", "content": COACH_LIGHT_PROMPT},
            {"role": "user", "content": _dump(payload)},
        ]
    if intent in PRUNABLE_CONTEXT_INTENTS:
        ctx = asdict(context)
        if not ctx.get("history"):
            ctx.pop("history", None)
            ctx.pop("history_scope", None)
        if not ctx.get("metrics"):
            ctx.pop("metrics", None)
        if ctx.get("program") is None:
            ctx.pop("program", None)
        payload = {"message": text, "context": ctx}
        if context.program is not None:
            payload["program_note"] = COACH_PROGRAM_NOTE
        return [
            {"role": "system", "content": COACH_PROMPT},
            {"role": "user", "content": _dump(payload)},
        ]
    return [
        {"role": "system", "content": COACH_PROMPT},
        {"role": "user", "content": _dump({
            "message": text,
            "program_note": COACH_PROGRAM_NOTE if context.program else COACH_NO_PROGRAM_NOTE,
            "context": asdict(context),
        })},
    ]


class LlmCoach:
    def __init__(
        self,
        completions: ChatCompletions,
        *,
        fast_completions: ChatCompletions | None = None,
        intent_completions: Mapping[MessageIntent, ChatCompletions] | None = None,
    ):
        self.completions = completions
        self.fast_completions = fast_completions
        self.intent_completions = dict(intent_completions) if intent_completions else {}

    def _completions_for(self, intent: MessageIntent | None) -> ChatCompletions:
        if intent is not None and intent in self.intent_completions:
            return self.intent_completions[intent]
        if intent in FAST_COACH_INTENTS and self.fast_completions is not None:
            return self.fast_completions
        return self.completions

    async def reply(
        self,
        text: str,
        context: CoachContext,
        search: HistorySearch,
        *,
        intent: MessageIntent | None = None,
        on_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> CoachReply:
        completions = self._completions_for(intent)
        tools = _tools_for(intent)
        allowed_tools = {tool["function"]["name"] for tool in tools}
        messages = _build_messages(text, context, intent)
        calls, unread_pages, clipped = 0, set(), False
        profile: dict[str, Any] = {}
        notes: list[str] = []
        try:
            while True:
                options: dict[str, Any] = {}
                if tools:
                    options["tools"] = tools
                    options["tool_choice"] = "auto" if calls < MAX_TOOL_CALLS else "none"
                    if calls < MAX_TOOL_CALLS:
                        options["parallel_tool_calls"] = True
                if on_chunk is not None:
                    choice = await completions.create_stream(
                        messages, on_text_delta=on_chunk, **options
                    )
                else:
                    choice = await completions.create(messages, **options)
                message = choice["message"]
                tool_calls = message.get("tool_calls")
                if not tool_calls:
                    answer = message.get("content")
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError("empty answer")
                    answer = answer.strip()[:MAX_ANSWER]
                    if unread_pages or clipped:
                        answer += PARTIAL
                    return CoachReply(answer, profile, tuple(notes))
                if (
                    not tools
                    or not isinstance(tool_calls, list)
                    or calls + len(tool_calls) > MAX_TOOL_CALLS
                ):
                    raise ValueError("tool budget exceeded")

                parsed_calls: list[tuple[str, str, Any]] = []
                for call in tool_calls:
                    if not isinstance(call, dict):
                        raise ValueError("invalid tool call")
                    function = call["function"]
                    if (
                        not isinstance(function, dict)
                        or call.get("type", "function") != "function"
                        or not call.get("id")
                    ):
                        raise ValueError("invalid tool call")
                    name = function["name"]
                    if name not in allowed_tools:
                        raise ValueError("unknown tool")
                    if name == "query_workouts":
                        args = HistoryQueryArgs.model_validate_json(function["arguments"])
                        parsed_calls.append((
                            call["id"],
                            name,
                            HistoryQuery(args.start_date, args.end_date, args.exercise, args.offset),
                        ))
                    elif name == "update_profile":
                        patch_args = ProfileArgs.model_validate_json(function["arguments"])
                        parsed_calls.append((call["id"], name, patch_args))
                    else:
                        raise ValueError("unknown tool")

                calls += len(parsed_calls)
                messages.append(
                    {"role": "assistant", "content": message.get("content"), "tool_calls": tool_calls}
                )

                query_items = [
                    (idx, payload)
                    for idx, (_, name, payload) in enumerate(parsed_calls)
                    if name == "query_workouts"
                ]
                query_results: dict[int, dict[str, Any]] = {}
                if query_items:
                    fetched = await asyncio.gather(*(search(query) for _, query in query_items))
                    fetched_pages: set[tuple[Any, ...]] = set()
                    for (idx, query), result in zip(query_items, fetched):
                        query_results[idx] = result
                        scope = (query.start, query.end, query.exercise)
                        fetched_pages.add((*scope, query.offset))
                        if result.get("has_more"):
                            unread_pages.add((*scope, result["next_offset"]))
                        clipped = clipped or any(
                            entry.get("details_truncated") for entry in result.get("entries", [])
                        )
                    unread_pages.difference_update(fetched_pages)

                for idx, (call_id, name, payload) in enumerate(parsed_calls):
                    if name == "query_workouts":
                        result = query_results[idx]
                    else:
                        known = stated(payload)
                        note = (payload.note or "").strip()
                        try:
                            patched({}, ProfilePatch(
                                set=known, add_notes=(note,) if note else ()
                            ), context.today)
                        except DomainError as error:
                            result = {"error": str(error)}
                        else:
                            profile.update(known)
                            if note:
                                notes.append(note)
                            result = {"remembered": sorted(known) + ["note"] * bool(note)}
                    messages.append(
                        {"role": "tool", "tool_call_id": call_id, "content": _dump(result)}
                    )
        except (GatewayError, ValidationError, ValueError, KeyError, TypeError) as exc:
            raise CoachError("coach could not answer") from exc
