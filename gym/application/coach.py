"""The fitness coach: answers grounded in the journal, with a remembered profile.

The model call runs outside any transaction. Its result is saved by the caller
in the same transaction that records the handled update.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any

from ..domain.metrics import summarize_workouts
from ..domain.workout import Entry
from .ports import Coach, CoachContext, CoachReply, HistoryQuery, UnitOfWork, UnitOfWorkFactory

HISTORY_LIMIT = 100
DETAIL_LIMIT = 40
SET_DETAIL_LIMIT = 20
MEMORY_TURNS = 12
MAX_QUERY_DAYS = 367
PAGE_SIZE = 25
MAX_PAGE_CHARS = 24000
MAX_SETS = 50
MAX_NOTE = 200


def _records(entry: Entry) -> list[dict[str, Any]]:
    return [item.record(number) for number, item in enumerate(entry.sets, 1)]


class CoachService:
    def __init__(self, uow: UnitOfWorkFactory, coach: Coach):
        self.uow, self.coach = uow, coach

    async def reply(self, user_id: int, text: str, today: date) -> CoachReply:
        async with self.uow(read_only=True) as uow:
            memory = await uow.coach.get(user_id)
            entries = await uow.journal.history(user_id, limit=HISTORY_LIMIT, until=today)
        details = []
        for entry in entries[:DETAIL_LIMIT]:
            records = _records(entry)
            details.append({
                "exercise": entry.exercise.name,
                "date": entry.date.isoformat(),
                "sets": records[-SET_DETAIL_LIMIT:],
                "total_sets": len(records),
                "session_note": entry.session_note,
                "plan": entry.plan,
            })
        context = CoachContext(
            today=today,
            profile=memory.profile,
            conversation=memory.turns,
            history=details,
            history_scope={
                "max_records": HISTORY_LIMIT,
                "analyzed_records": len(entries),
                "details_records": len(details),
                "sets_per_detail_limit": SET_DETAIL_LIMIT,
                "history_is_complete": False,
            },
            metrics=summarize_workouts(entries, today),
        )

        async def search(query: HistoryQuery) -> dict[str, Any]:
            return await self.search(user_id, today, query)

        return await self.coach.reply(text, context, search)

    async def remember(self, uow: UnitOfWork, user_id: int, text: str, reply: CoachReply) -> None:
        memory = await uow.coach.get(user_id)
        memory.profile = {**memory.profile, **reply.profile_updates}
        memory.turns = [
            *memory.turns,
            {"role": "user", "content": text[:6000]},
            {"role": "assistant", "content": reply.answer[:12000]},
        ][-MEMORY_TURNS:]
        await uow.coach.save(user_id, memory)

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
