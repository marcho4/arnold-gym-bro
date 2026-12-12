"""Repositories and the coach's read-only search against PostgreSQL."""

from datetime import date

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError

from gym.application.coach import CoachService
from gym.application.ports import HistoryQuery
from gym.domain.workout import Entry, Operation, WorkoutSet
from gym.infrastructure.db.tables import EntryRow, RevisionRow, UserRow
from conftest import D1, D2, D3, new_owner


def ws(kg, reps=10, note=None):
    return WorkoutSet.create(1, reps=reps, kg=kg, note=note)


async def add(uow, owner, name, day, *sets, deleted=False, plan=None):
    async with uow() as unit:
        await unit.lock_user(owner)
        exercise = await unit.journal.create_exercise(owner, name)
        entry = await unit.journal.entry(owner, exercise.id, day) or Entry(exercise, day)
        before = entry.snapshot() if entry.id else None
        entry.add(list(sets), plan=plan)
        if deleted:
            entry.delete()
        await unit.journal.save(owner, entry, Operation.APPEND, before)
        return entry


async def test_save_writes_revisions_in_the_stored_snapshot_format(uow):
    owner = new_owner()
    entry = await add(uow, owner, "Жим", D1, ws(60, 12))
    async with uow(read_only=True) as unit:
        (revision,) = await unit.journal.recent_revisions(owner, 5)
        row = await unit.session.scalar(select(RevisionRow).where(RevisionRow.id == revision.id))
        stored = await unit.session.scalar(select(EntryRow).where(EntryRow.id == entry.id))
    assert revision.before is None and revision.operation is Operation.APPEND
    assert row.after_snapshot["station"] == "Жим" and row.after_snapshot["revision"] == 1
    assert stored.sets == [
        {"position": 1, "kg": 60, "reps": 12, "load_kind": "kg", "rir": None, "note": None}
    ]


async def test_exercise_names_are_unique_per_owner_and_reused(uow):
    owner, other = new_owner(), new_owner()
    async with uow() as unit:
        await unit.lock_user(owner)
        await unit.lock_user(other)
        first = await unit.journal.create_exercise(owner, "Жим у окна")
        again = await unit.journal.create_exercise(owner, "жим  у ОКНА")
        foreign = await unit.journal.create_exercise(other, "Жим у окна")
        assert again == first and foreign.id != first.id
        assert await unit.journal.exercise(other, first.id) is None
        # An exercise without active entries is hidden from the list.
        assert await unit.journal.exercises(owner) == []


async def test_previous_entry_skips_same_day_deleted_and_notes_only(uow):
    owner = new_owner()
    await add(uow, owner, "Жим", D1, ws(50))
    await add(uow, owner, "Жим", D2, ws(70), deleted=True)
    await add(uow, owner, "Жим", D2.replace(day=11), plan="только план")
    await add(uow, owner, "Жим", D3, ws(80))
    async with uow(read_only=True) as unit:
        exercise = (await unit.journal.exercises(owner))[0][0]
        previous = await unit.journal.previous_entry(owner, exercise.id, D3)
        listed = await unit.journal.exercises(owner)
        day = await unit.journal.day_entries(owner, D2)
    assert previous.date == D1 and previous.sets[0].kg == 50
    assert listed[0][1] == D3
    assert [e.plan for e in day] == ["только план"]


async def test_training_days_group_active_entries_by_date_per_owner(uow):
    owner, other = new_owner(), new_owner()
    await add(uow, owner, "Жим", D1, ws(60))
    await add(uow, owner, "Тяга", D1, ws(45))
    await add(uow, owner, "Жим", D2, ws(70), deleted=True)
    await add(uow, owner, "Присед", D3, ws(100))
    await add(uow, other, "Жим", D2, ws(50))
    async with uow(read_only=True) as unit:
        assert await unit.journal.training_days(owner, limit=10) == [D3, D1]
        assert await unit.journal.training_days(owner, limit=1, offset=1) == [D1]
        assert await unit.journal.adjacent_days(owner, D2) == (D1, D3)
        assert await unit.journal.adjacent_days(owner, D1) == (None, D3)
        assert await unit.journal.adjacent_days(other, D2) == (None, None)
        entries = await unit.journal.entries_on(owner, [D1, D2, D3])
        assert await unit.journal.entries_on(owner, []) == []
    assert [(e.date, e.exercise.name) for e in entries] == [
        (D3, "Присед"), (D1, "Жим"), (D1, "Тяга"),
    ]


async def test_read_only_units_cannot_write(uow):
    with pytest.raises(DBAPIError, match="read-only"):
        async with uow(read_only=True) as unit:
            unit.session.add(UserRow(id=new_owner()))
            await unit.session.flush()


async def test_savepoint_discards_only_its_block(uow):
    owner = new_owner()
    async with uow() as unit:
        await unit.lock_user(owner)
        await unit.events.add(owner, "kept", {})
        with pytest.raises(RuntimeError):
            async with unit.savepoint():
                await unit.journal.create_exercise(owner, "Пропадёт")
                raise RuntimeError
    async with uow(read_only=True) as unit:
        count = await unit.session.scalar(
            text("SELECT count(*) FROM stations WHERE user_id = :o"), {"o": owner}
        )
        events = await unit.session.scalar(
            text("SELECT count(*) FROM events WHERE user_id = :o"), {"o": owner}
        )
    assert (count, events) == (0, 1)


class NoCoach:
    async def reply(self, *args):
        raise AssertionError("not used")


async def test_coach_search_is_owner_scoped_bounded_and_paged(uow):
    owner, other = new_owner(), new_owner()
    for day in range(1, 31):
        await add(uow, owner, "Жим", date(2026, 3, day), ws(60, note="н" * 300))
    await add(uow, owner, "Тяга", D1, ws(40))
    await add(uow, owner, "Тяга", D2, ws(45), deleted=True)
    await add(uow, other, "Жим", D1, ws(999))
    coach = CoachService(uow, NoCoach())
    today = date(2026, 3, 31)

    page = await coach.search(owner, today, HistoryQuery(date(2026, 3, 1), today, "ЖИМ"))
    assert len(page["entries"]) == 25 and page["has_more"] and page["next_offset"] == 25
    assert page["entries"][0]["date"] == "2026-03-01"
    assert all(e["details_truncated"] for e in page["entries"])
    assert len(page["entries"][0]["sets"][0]["note"]) == 200
    rest = await coach.search(owner, today, HistoryQuery(date(2026, 3, 1), today, "Жим", 25))
    assert len(rest["entries"]) == 5 and not rest["has_more"]

    pulls = await coach.search(owner, today, HistoryQuery(D1, D3, "тяга"))
    assert [(e["date"], e["sets"][0]["kg"]) for e in pulls["entries"]] == [("2026-03-10", 40)]
    assert (await coach.search(owner, today, HistoryQuery(D2, D1)))["error"]
    assert (await coach.search(owner, today, HistoryQuery(date(2025, 1, 1), today)))["error"]
    assert (await coach.search(owner, D1, HistoryQuery(D1, D2)))["error"]
