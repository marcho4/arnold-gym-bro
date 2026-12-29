from dataclasses import dataclass
import inspect
import json
from datetime import date, tzinfo
from typing import Any

from ..domain.errors import DomainError
from ..domain.metrics import summarize_workouts
from ..domain.profile import ProfilePatch, facts
from ..domain.workout import Entry
from .ports import (
    Coach,
    CoachContext,
    CoachReply,
    HistoryQuery,
    StreamCallback,
    UnitOfWork,
    UnitOfWorkFactory,
)
from .profile import ProfileChanged, ProfileService
from .routing import MessageIntent
from .tracing import span

HISTORY_LIMIT = 100
DETAIL_LIMIT = 40
SET_DETAIL_LIMIT = 20
MEMORY_TURNS = 12
MAX_QUERY_DAYS = 367
PAGE_SIZE = 25
MAX_PAGE_CHARS = 24000
MAX_SETS = 50
MAX_NOTE = 200


@dataclass(frozen=True)
class CoachDataProfile:
    """Data-loading budget for one coach intent."""

    load_history: bool
    history_limit: int = 0
    detail_limit: int = 0
    load_program: bool = False


_FULL_PROFILE = CoachDataProfile(
    load_history=True,
    history_limit=HISTORY_LIMIT,
    detail_limit=DETAIL_LIMIT,
    load_program=True,
)
_MEMORY_ONLY_PROFILE = CoachDataProfile(load_history=False, load_program=False)

COACH_DATA_PROFILES: dict[MessageIntent, CoachDataProfile] = {
    MessageIntent.COACH_GENERAL: _MEMORY_ONLY_PROFILE,
    MessageIntent.COACH_PROFILE: _MEMORY_ONLY_PROFILE,
    MessageIntent.COACH_TECHNIQUE: _MEMORY_ONLY_PROFILE,
    MessageIntent.COACH_NUTRITION: CoachDataProfile(
        load_history=True, history_limit=30, detail_limit=0, load_program=False
    ),
    MessageIntent.COACH_RECOVERY: CoachDataProfile(
        load_history=True, history_limit=40, detail_limit=20, load_program=False
    ),
    MessageIntent.COACH_PROGRESS: _FULL_PROFILE,
    MessageIntent.COACH_PROGRAM: _FULL_PROFILE,
}


def data_profile_for(intent: MessageIntent | None) -> CoachDataProfile:
    if intent is None:
        return _FULL_PROFILE
    return COACH_DATA_PROFILES.get(intent, _FULL_PROFILE)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (
            p.name == name
            and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        )
        for p in params
    )


def _records(entry: Entry) -> list[dict[str, Any]]:
    return [item.record(number) for number, item in enumerate(entry.sets, 1)]


class CoachService:
    def __init__(self, uow: UnitOfWorkFactory, coach: Coach, zone: tzinfo):
        self.uow, self.coach, self.zone = uow, coach, zone
        self.profile = ProfileService()
        self._coach_accepts_intent = _accepts_kwarg(coach.reply, "intent")
        self._coach_accepts_stream = _accepts_kwarg(coach.reply, "on_chunk")

    async def reply(
        self,
        user_id: int,
        text: str,
        today: date,
        *,
        intent: MessageIntent | None = None,
        on_chunk: StreamCallback | None = None,
    ) -> CoachReply:
        profile = data_profile_for(intent)
        raw_entries: list[Entry] = []
        ready = None
        with span("coach.context"):
            async with self.uow(read_only=True) as uow:
                memory = await uow.coach.get(user_id)
                if profile.load_history:
                    raw_entries = await uow.journal.history(
                        user_id, limit=profile.history_limit + 1, until=today
                    )
                if profile.load_program:
                    ready = await uow.programs.latest(user_id, "ready")
        program = None
        if ready is not None and ready.text:
            made = ready.created_at.astimezone(self.zone).date()  # stored in UTC
            program = {
                "created_on": made.isoformat(),
                "age_days": (today - made).days,
                "goal": ready.goal,
                "days_per_week": ready.days_per_week,
                "text": ready.text,
            }
        details: list[dict[str, Any]] = []
        if profile.load_history:
            history_is_complete = len(raw_entries) <= profile.history_limit
            entries = raw_entries[:profile.history_limit]
            for entry in entries[:profile.detail_limit]:
                records = _records(entry)
                details.append({
                    "exercise": entry.exercise.name,
                    "date": entry.date.isoformat(),
                    "sets": records[-SET_DETAIL_LIMIT:],
                    "total_sets": len(records),
                    "session_note": entry.session_note,
                    "plan": entry.plan,
                })
            history_scope: dict[str, Any] = {
                "max_records": profile.history_limit,
                "analyzed_records": len(entries),
                "details_records": len(details),
                "sets_per_detail_limit": SET_DETAIL_LIMIT,
                "history_is_complete": history_is_complete,
            }
            summary = summarize_workouts(entries, today)
            if profile.detail_limit == 0:
                metrics: dict[str, Any] = {
                    "scope": summary["scope"],
                    "totals": summary["totals"],
                    "last_7_days": summary["last_7_days"],
                    "last_28_days": summary["last_28_days"],
                }
            else:
                metrics = summary
        else:
            history_scope = {
                "max_records": 0,
                "analyzed_records": 0,
                "details_records": 0,
                "sets_per_detail_limit": SET_DETAIL_LIMIT,
                "history_is_complete": False,
            }
            metrics = {}
        context = CoachContext(
            today=today,
            profile=facts(memory.profile, today),
            conversation=memory.turns,
            history=details,
            history_scope=history_scope,
            metrics=metrics,
            program=program,
        )

        async def search(query: HistoryQuery) -> dict[str, Any]:
            with span("coach.search"):
                return await self.search(user_id, today, query)

        kwargs: dict[str, Any] = {}
        if self._coach_accepts_intent:
            kwargs["intent"] = intent
        if self._coach_accepts_stream:
            kwargs["on_chunk"] = on_chunk
        return await self.coach.reply(text, context, search, **kwargs)

    async def remember(
        self, uow: UnitOfWork, user_id: int, text: str, reply: CoachReply, today: date
    ) -> ProfileChanged | None:
        """Keep the turn and the facts the coach picked up; returns what changed in the profile."""
        memory = await uow.coach.get(user_id)
        changed = None
        patch = ProfilePatch(set=reply.profile_updates, add_notes=reply.notes)
        if patch.changes:
            try:
                changed = await self.profile.change_in(uow, user_id, memory, patch, today)
            except DomainError:
                pass  # an unusable fact must not cost the user the answer
        memory.turns = [
            *memory.turns,
            {"role": "user", "content": text[:6000]},
            {"role": "assistant", "content": reply.answer[:12000]},
        ][-MEMORY_TURNS:]
        await uow.coach.save(user_id, memory)
        return changed if changed and changed.fields else None

    async def search(self, user_id: int, today: date, query: HistoryQuery) -> dict[str, Any]:
        """One page of the owner's active entries. The owner never comes from the model."""
        if query.end < query.start:
            return {"error": "end_date must not be before start_date"}
        if (query.end - query.start).days >= MAX_QUERY_DAYS:
            return {"error": f"query at most {MAX_QUERY_DAYS} days at a time"}
        if query.end > today:
            return {"error": "end_date cannot be after today"}
        async with self.uow(read_only=True) as uow:
            rows = await uow.journal.search(user_id, query, PAGE_SIZE + 1)
        entries, size = [], 0
        for entry in rows[:PAGE_SIZE]:
            truncated = len(entry.sets) > MAX_SETS

            def clip(value: str | None) -> str | None:
                nonlocal truncated
                if value and len(value) > MAX_NOTE:
                    truncated = True
                    return value[:MAX_NOTE]
                return value

            sets = [dict(record, note=clip(record["note"])) for record in _records(entry)[:MAX_SETS]]
            item = {
                "date": entry.date.isoformat(),
                "exercise": entry.exercise.name,
                "sets": sets,
                "session_note": clip(entry.session_note),
                "plan": clip(entry.plan),
                "details_truncated": truncated,
            }
            item_size = len(json.dumps(item, ensure_ascii=False))
            if entries and size + item_size > MAX_PAGE_CHARS:
                break
            entries.append(item)
            size += item_size
        has_more = len(rows) > len(entries)
        return {
            "start_date": query.start.isoformat(),
            "end_date": query.end.isoformat(),
            "exercise": query.exercise,
            "entries": entries,
            "has_more": has_more,
            "next_offset": query.offset + len(entries) if has_more else None,
        }
