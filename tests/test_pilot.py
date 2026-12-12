"""Exercise the published pilot query against PostgreSQL, including false positives."""

import secrets
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.config import database_url
from gym.infrastructure.db.tables import (
    EntryRow as Entry,
    EventRow as Event,
    StationRow as Station,
    UserRow as User,
)


PILOT_SQL = (Path(__file__).resolve().parents[1] / "sql" / "pilot.sql").read_text()


@pytest.mark.asyncio
async def test_pilot_report_counts_active_cards_and_ordered_return_funnel():
    engine = create_async_engine(database_url())
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with sessions() as session:
            base_owner = 40_000_000_000 + secrets.randbelow(10_000_000_000)
            cases = [
                "never_saved",
                "same_day",
                "converted",
                "before_only",
                "wrong_station",
                "next_day",
                "automatic",
                "undone",
                "notes_only",
                "backdated_same_day",
                "backdated_next_day",
            ]
            owners = {name: base_owner + index for index, name in enumerate(cases)}
            session.add_all(User(id=owner) for owner in owners.values())
            await session.flush()
            stations = {}
            for name, owner in owners.items():
                for station_name in ("Жим", "Тяга"):
                    station = Station(
                        user_id=owner, name=station_name, normalized_name=station_name.casefold()
                    )
                    session.add(station)
                    stations[name, station_name] = station
            await session.flush()

            sequence = 0

            async def event(
                case, kind, day, station="Жим", input_type=None, set_count=1, message_date=None
            ):
                nonlocal sequence
                sequence += 1
                properties = {
                    "training_date": day,
                    "station_id": stations[case, station].id,
                    "input_type": input_type
                    or ("button" if kind == "history_requested" else "text"),
                    "set_count": set_count if kind == "entry_saved" else None,
                }
                if message_date is not None:
                    properties["message_date"] = message_date
                # Deliberately reverse wall-clock order: IDs define causality.
                session.add(
                    Event(
                        user_id=owners[case],
                        event_type=kind,
                        properties=properties,
                        created_at=datetime(2026, 6, 1, tzinfo=timezone.utc)
                        - timedelta(seconds=sequence),
                    )
                )
                await session.flush()

            async def entry(case, day, station="Жим", deleted=False):
                session.add(
                    Entry(
                        user_id=owners[case],
                        station_id=stations[case, station].id,
                        training_date=date.fromisoformat(day),
                        sets=[{"kg": 50, "reps": 10, "load_kind": "kg"}],
                        revision=2 if deleted else 1,
                        deleted_at=datetime(2026, 6, 1, tzinfo=timezone.utc) if deleted else None,
                    )
                )
                await session.flush()

            await event("never_saved", "history_requested", "2026-01-02")
            for case in cases[1:-2]:
                await event(case, "entry_saved", "2026-01-01")
            await event("same_day", "history_requested", "2026-01-01")
            await event("same_day", "entry_saved", "2026-01-01")
            await entry("same_day", "2026-01-01")

            # Multiple saves and stations on the same day count as one active date.
            await event("converted", "history_requested", "2026-01-02", input_type="voice")
            await event("converted", "entry_saved", "2026-01-02")
            await event("converted", "entry_saved", "2026-01-02", station="Тяга")
            await entry("converted", "2026-01-01")
            await entry("converted", "2026-01-02")
            await entry("converted", "2026-01-02", station="Тяга")

            # Saving before history, or correcting afterward, does not complete the funnel.
            await event("before_only", "entry_saved", "2026-01-02")
            await event("before_only", "history_requested", "2026-01-02")
            await event("before_only", "entry_corrected", "2026-01-02")
            await entry("before_only", "2026-01-01")
            await entry("before_only", "2026-01-02")

            await event("wrong_station", "history_requested", "2026-01-02")
            await event("wrong_station", "entry_saved", "2026-01-02", station="Тяга")
            await entry("wrong_station", "2026-01-01")
            await entry("wrong_station", "2026-01-02", station="Тяга")

            await event("next_day", "history_requested", "2026-01-02")
            await event("next_day", "entry_saved", "2026-01-03")
            await entry("next_day", "2026-01-01")
            await entry("next_day", "2026-01-03")

            await event("automatic", "history_shown", "2026-01-02")
            await event("automatic", "history_requested", "2026-01-02", input_type="automatic")
            await event("automatic", "entry_saved", "2026-01-02")
            await entry("automatic", "2026-01-01")
            await entry("automatic", "2026-01-02")

            # Undo removes the active day, while the original save event stays visible.
            await event("undone", "entry_undone", "2026-01-01")
            await entry("undone", "2026-01-01", deleted=True)

            await event("notes_only", "history_requested", "2026-01-02")
            await event("notes_only", "entry_saved", "2026-01-02", set_count=0)
            await entry("notes_only", "2026-01-01")

            # «Вчера …» on Jan 2 saves Jan 1. Opening the station on Jan 2 is the same
            # visit, not a return on a later day; a Jan 3 visit is.
            for case, history_day in (("backdated_same_day", "2026-01-02"),
                                      ("backdated_next_day", "2026-01-03")):
                await event(case, "entry_saved", "2026-01-01", message_date="2026-01-02")
                await entry(case, "2026-01-01")
                await event(case, "history_requested", history_day, message_date=history_day)
                await event(case, "entry_saved", history_day, message_date=history_day)
                await entry(case, history_day)

            all_rows = (await session.execute(text(PILOT_SQL))).mappings().all()
            by_owner = {row["user_id"]: dict(row) for row in all_rows}
            expected = {
                "never_saved": (None, 0, False, False),
                "same_day": (date(2026, 1, 1), 1, False, False),
                "converted": (date(2026, 1, 1), 2, True, True),
                "before_only": (date(2026, 1, 1), 2, True, False),
                "wrong_station": (date(2026, 1, 1), 2, True, False),
                "next_day": (date(2026, 1, 1), 2, True, False),
                "automatic": (date(2026, 1, 1), 2, False, False),
                "undone": (date(2026, 1, 1), 0, False, False),
                "notes_only": (date(2026, 1, 1), 1, True, False),
                "backdated_same_day": (date(2026, 1, 1), 2, False, False),
                "backdated_next_day": (date(2026, 1, 1), 2, True, True),
            }
            fields = (
                "first_save_date",
                "active_training_dates",
                "returned_later_for_history",
                "saved_after_history_same_station",
            )
            for case, values in expected.items():
                assert tuple(by_owner[owners[case]][field] for field in fields) == values, case
            await session.rollback()
    finally:
        await engine.dispose()
