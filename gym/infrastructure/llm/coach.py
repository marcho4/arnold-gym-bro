import json
from dataclasses import asdict
from typing import Any

from pydantic import ValidationError

from ...application.ports import CoachContext, CoachError, CoachReply, HistoryQuery, HistorySearch
from ...domain.errors import DomainError
from ...domain.profile import ProfilePatch, patched
from .client import ChatCompletions, GatewayError
from .interpreter import stated
from .prompts import COACH_NO_PROGRAM_NOTE, COACH_PROGRAM_NOTE, COACH_PROMPT
from .schemas import HistoryQueryArgs, ProfileArgs, strict_schema

MAX_TOOL_CALLS = 6
MAX_ANSWER = 16000
PARTIAL = (
    "\n\nАнализ частичный: часть записей или подробностей не вошла в выборку, "
    "цифры относятся к полученным данным."
)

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


class LlmCoach:
    def __init__(self, completions: ChatCompletions):
        self.completions = completions

    async def reply(self, text: str, context: CoachContext, search: HistorySearch) -> CoachReply:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": COACH_PROMPT},
            {"role": "user", "content": _dump({
                "message": text,
                "program_note": COACH_PROGRAM_NOTE if context.program else COACH_NO_PROGRAM_NOTE,
                "context": asdict(context),
            })},
        ]
        calls, unread_pages, clipped = 0, set(), False
        profile: dict[str, Any] = {}
        notes: list[str] = []
        try:
            while True:
                options: dict[str, Any] = {
                    "tools": [QUERY_TOOL, PROFILE_TOOL],
                    "tool_choice": "auto" if calls < MAX_TOOL_CALLS else "none",
                }
                if calls < MAX_TOOL_CALLS:
                    options["parallel_tool_calls"] = False
                choice = await self.completions.create(messages, **options)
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
                if not isinstance(tool_calls, list) or calls + len(tool_calls) > MAX_TOOL_CALLS:
                    raise ValueError("tool budget exceeded")
                messages.append(
                    {"role": "assistant", "content": message.get("content"), "tool_calls": tool_calls}
                )
                for call in tool_calls:
                    calls += 1
                    function = call["function"]
                    if call.get("type", "function") != "function" or not call.get("id"):
                        raise ValueError("invalid tool call")
                    if function["name"] == "query_workouts":
                        args = HistoryQueryArgs.model_validate_json(function["arguments"])
                        query = HistoryQuery(args.start_date, args.end_date, args.exercise,
                                             args.offset)
                        result = await search(query)
                        scope = (query.start, query.end, query.exercise)
                        unread_pages.discard((*scope, query.offset))
                        if result.get("has_more"):
                            unread_pages.add((*scope, result["next_offset"]))
                        clipped = clipped or any(
                            entry.get("details_truncated") for entry in result.get("entries", [])
                        )
                    elif function["name"] == "update_profile":
                        args = ProfileArgs.model_validate_json(function["arguments"])
                        known = stated(args)
                        note = (args.note or "").strip()
                        try:
                            patched({}, ProfilePatch(
                                set=known, add_notes=(note,) if note else ()
                            ), context.today)
                        except DomainError as error:
                            result = {"error": str(error)}
                        else:
                            profile.update(known)
                            notes += [note] if note else []
                            result = {"remembered": sorted(known) + ["note"] * bool(note)}
                    else:
                        raise ValueError("unknown tool")
                    messages.append(
                        {"role": "tool", "tool_call_id": call["id"], "content": _dump(result)}
                    )
        except (GatewayError, ValidationError, ValueError, KeyError, TypeError) as exc:
            raise CoachError("coach could not answer") from exc
