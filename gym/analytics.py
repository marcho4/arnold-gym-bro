"""Owner-scoped SELECT tool. Model arguments never contain SQL or an owner ID."""

from datetime import date
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select, text

from .db import Entry, Station

MAX_QUERIES = 6
PAGE_SIZE = 25
MAX_PAGE_CHARS = 24000


class HistoryQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    start_date: date
    end_date: date
    station: str | None = Field(max_length=200)
    offset: int = Field(ge=0, le=10000)

    @model_validator(mode="after")
    def valid_period(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date must follow start_date")
        if (self.end_date - self.start_date).days > 366:
            raise ValueError("query at most 367 days at a time")
        return self


HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_workouts",
        "description": (
            "Read saved workouts for an inclusive date range (up to 367 days). "
            "station is an exact exercise name or null for all exercises. "
            "Start with offset=0; use next_offset until has_more=false. "
            "Returns sets, RIR, notes and plans; deleted entries are excluded."
        ),
        "strict": True,
        "parameters": HistoryQuery.model_json_schema(),
    },
}


class WorkoutReader:
    def __init__(self, sessions, owner: int, today: date):
        self.sessions, self.owner, self.today = sessions, owner, today

    async def query(self, arguments: HistoryQuery) -> dict:
        if arguments.end_date > self.today:
            return {"error": "end_date cannot be after message_date"}
        statement = (
            select(Entry, Station)
            .join(Station, Entry.station_id == Station.id)
            .where(
                Entry.user_id == self.owner,
                Station.user_id == self.owner,
                Entry.deleted_at.is_(None),
                Entry.training_date >= arguments.start_date,
                Entry.training_date <= arguments.end_date,
            )
        )
        if arguments.station is not None:
            statement = statement.where(
                Station.normalized_name == " ".join(arguments.station.casefold().split())
            )
        async with self.sessions() as session, session.begin():
            await session.execute(text("SET TRANSACTION READ ONLY"))
            await session.execute(text("SET LOCAL statement_timeout = '3s'"))
            rows = (await session.execute(
                statement.order_by(Entry.training_date, Entry.id)
                .offset(arguments.offset).limit(PAGE_SIZE + 1)
            )).all()
            entries, size = [], 0
            for entry, station in rows[:PAGE_SIZE]:
                truncated = len(entry.sets) > 50

                def clip(value):
                    nonlocal truncated
                    if value and len(value) > 200:
                        truncated = True
                        return value[:200]
                    return value

                sets = [dict(s, note=clip(s.get("note"))) for s in entry.sets[:50]]
                item = {
                    "date": entry.training_date.isoformat(), "station": station.name,
                    "sets": sets, "session_note": clip(entry.session_note),
                    "next_time": clip(entry.next_time), "details_truncated": truncated,
                }
                item_size = len(json.dumps(item, ensure_ascii=False))
                if entries and size + item_size > MAX_PAGE_CHARS:
                    break
                entries.append(item)
                size += item_size
        has_more = len(rows) > len(entries)
        return {
            "start_date": arguments.start_date.isoformat(),
            "end_date": arguments.end_date.isoformat(),
            "station": arguments.station,
            "entries": entries,
            "has_more": has_more,
            "next_offset": arguments.offset + len(entries) if has_more else None,
        }
