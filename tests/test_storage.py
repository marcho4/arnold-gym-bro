from datetime import date, datetime, timedelta, timezone

import pytest
from sqlalchemy import CheckConstraint, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.schema import CreateIndex

from gym.application.coach import CoachService
from gym.application.journal import JournalService
from gym.application.ports import HistoryQuery
from gym.domain.workout import Entry, Operation, WorkoutSet
from gym.infrastructure.db.tables import (
    EntryRow,
    ProcessedUpdateRow,
    ProgramRow,
    RevisionRow,
    UserRow,
)
from conftest import D1, D2, D3, new_owner


def ws(kg, reps=10, note=None, is_warmup=False):
    return WorkoutSet.create(1, reps=reps, kg=kg, note=note, is_warmup=is_warmup)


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
        {
            "position": 1, "kg": 60, "reps": 12, "load_kind": "kg",
            "rir": None, "note": None, "is_warmup": False,
        }
    ]

    warmup_entry = await add(uow, owner, "Жим", D2, ws(40, 12, is_warmup=True), ws(60, 10))
    async with uow(read_only=True) as unit:
        loaded = await unit.journal.entry_by_id(owner, warmup_entry.id)
    assert [item.is_warmup for item in loaded.sets] == [True, False]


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
    coach = CoachService(uow, NoCoach(), timezone.utc)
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


def test_schema_defines_program_status_check_and_partial_indexes():
    checks = {
        c.name: str(c.sqltext)
        for c in ProgramRow.__table__.constraints
        if isinstance(c, CheckConstraint)
    }
    assert checks["ck_programs_status"] == "status IN ('pending', 'ready', 'failed')"

    entry_indexes = {
        idx.name: str(CreateIndex(idx).compile(dialect=postgresql.dialect()))
        for idx in EntryRow.__table__.indexes
    }
    assert entry_indexes["ix_entries_active_user_date"] == (
        "CREATE INDEX ix_entries_active_user_date ON entries "
        "(user_id, training_date DESC) WHERE deleted_at IS NULL"
    )

    revision_indexes = {
        idx.name: str(CreateIndex(idx).compile(dialect=postgresql.dialect()))
        for idx in RevisionRow.__table__.indexes
    }
    assert revision_indexes["ix_entry_revisions_active_user_id"] == (
        "CREATE INDEX ix_entry_revisions_active_user_id ON entry_revisions "
        "(user_id, id DESC) WHERE undone_at IS NULL"
    )


async def test_db_enforces_program_status_check_and_has_partial_indexes(uow):
    owner = new_owner()
    async with uow(read_only=True) as unit:
        names = set(
            await unit.session.scalars(
                text(
                    "SELECT indexname FROM pg_indexes WHERE indexname IN ("
                    "'ix_entries_active_user_date', 'ix_entry_revisions_active_user_id')"
                )
            )
        )
    assert names == {"ix_entries_active_user_date", "ix_entry_revisions_active_user_id"}

    with pytest.raises(IntegrityError):
        async with uow() as unit:
            await unit.lock_user(owner)
            unit.session.add(
                ProgramRow(
                    user_id=owner,
                    status="invalid",
                    goal="сила",
                    model="test",
                    created_at=datetime(2026, 3, 10, tzinfo=timezone.utc),
                )
            )
            await unit.session.flush()


async def test_recent_revisions_with_entries_joins_and_filters(uow):
    owner, other = new_owner(), new_owner()
    first = await add(uow, owner, "Жим", D1, ws(60, 10))
    second = await add(uow, owner, "Тяга", D2, ws(80, 8))
    await add(uow, other, "Присед", D1, ws(100, 5))

    async with uow() as unit:
        revs = await unit.journal.recent_revisions(owner, 10)
        assert len(revs) == 2
        latest_rev_id, older_rev_id = revs[0].id, revs[1].id
        await unit.journal.mark_undone(latest_rev_id)
        before = second.snapshot()
        second.delete()
        await unit.journal.save(owner, second, Operation.UNDO, before)

    async with uow(read_only=True) as unit:
        paired = await unit.journal.recent_revisions_with_entries(owner, 10)
        undoable = await JournalService().latest_undoable(unit, owner)
    assert len(paired) == 1
    revision, entry = paired[0]
    assert revision.id == older_rev_id
    assert entry.id == first.id and entry.exercise.name == "Жим"
    assert entry.sets[0].kg == 60
    assert undoable is not None and undoable.id == older_rev_id


async def test_journal_span_returns_earliest_date_and_distinct_active_days(uow):
    owner, other = new_owner(), new_owner()
    async with uow(read_only=True) as unit:
        assert await unit.journal.journal_span(owner, D3) == (None, 0)

    await add(uow, owner, "Жим", D1, ws(60))
    await add(uow, owner, "Тяга", D1, ws(50))
    await add(uow, owner, "Жим", D2, ws(70), deleted=True)
    await add(uow, owner, "Присед", D3, ws(100))
    await add(uow, other, "Жим", date(2026, 3, 1), ws(40))

    async with uow(read_only=True) as unit:
        assert await unit.journal.journal_span(owner, D1) == (D1, 1)
        assert await unit.journal.journal_span(owner, D2) == (D1, 1)
        assert await unit.journal.journal_span(owner, D3) == (D1, 2)


async def test_cleanup_updates_deletes_only_rows_before_cutoff(uow):
    owner = new_owner()
    cutoff = datetime(2020, 1, 10, 0, 0, tzinfo=timezone.utc)
    old_id_1, old_id_2, boundary_id, newer_id = (
        new_owner(), new_owner(), new_owner(), new_owner()
    )
    async with uow() as unit:
        await unit.lock_user(owner)
        unit.session.add_all([
            ProcessedUpdateRow(
                update_id=old_id_1, user_id=owner, result={"a": 1},
                created_at=cutoff - timedelta(days=5),
            ),
            ProcessedUpdateRow(
                update_id=old_id_2, user_id=owner, result={"a": 2},
                created_at=cutoff - timedelta(seconds=1),
            ),
            ProcessedUpdateRow(
                update_id=boundary_id, user_id=owner, result={"a": 3},
                created_at=cutoff,
            ),
            ProcessedUpdateRow(
                update_id=newer_id, user_id=owner, result={"a": 4},
                created_at=cutoff + timedelta(hours=1),
            ),
        ])
        await unit.session.flush()

    async with uow() as unit:
        deleted = await unit.updates.cleanup_updates(cutoff)
    assert deleted == 2

    async with uow(read_only=True) as unit:
        assert await unit.updates.get(old_id_1, owner) is None
        assert await unit.updates.get(old_id_2, owner) is None
        assert await unit.updates.get(boundary_id, owner) == {"a": 3}
        assert await unit.updates.get(newer_id, owner) == {"a": 4}

    async with uow() as unit:
        assert await unit.updates.cleanup_updates(cutoff) == 0


async def test_program_finish_returns_bool_only_when_pending(uow):
    owner = new_owner()
    now = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
    async with uow() as unit:
        await unit.lock_user(owner)
        program = await unit.programs.create(owner, "сила", 3, "test/model", now)
        assert await unit.programs.finish(program.id, "ready", "план") is True
        assert await unit.programs.finish(program.id, "failed", None) is False
    async with uow(read_only=True) as unit:
        saved = await unit.programs.get(owner, program.id)
    assert saved is not None and saved.status == "ready" and saved.text == "план"
