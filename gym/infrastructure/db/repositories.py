from datetime import date, datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ...application.ports import CoachMemory, HistoryQuery, Program
from ...application.state import ChatState
from ...domain.naming import fold_name, normalize_name
from ...domain.workout import Entry, Exercise, Operation, Rename, Revision, WorkoutSet
from .tables import (
    AllowedUserRow,
    ChatStateRow,
    CoachMemoryRow,
    EntryRow,
    EventRow,
    ExerciseRenameRow,
    ProcessedUpdateRow,
    ProgramRow,
    RevisionRow,
    StationRow,
    utcnow,
)


def _exercise(row: StationRow) -> Exercise:
    return Exercise(id=row.id, name=row.name)


def _entry(row: EntryRow, station: StationRow) -> Entry:
    return Entry(
        exercise=_exercise(station),
        date=row.training_date,
        sets=[WorkoutSet.from_record(record) for record in row.sets or []],
        session_note=row.session_note,
        plan=row.next_time,
        id=row.id,
        revision=row.revision,
        deleted=row.deleted_at is not None,
    )


# Revisions the generic undo never takes back on their own.
NOT_UNDOABLE = (Operation.UNDO.value, Operation.MERGE.value)


def _rename(row: ExerciseRenameRow) -> Rename:
    return Rename(
        id=row.id,
        exercise_id=row.station_id,
        target_id=row.target_station_id,
        old_name=row.old_name,
        new_name=row.new_name,
        moved=tuple(row.moved_entry_ids or ()),
        merged=tuple(row.merge_revision_ids or ()),
        last_revision_id=row.last_revision_id,
        undone=row.undone_at is not None,
    )


def _revision(row: RevisionRow) -> Revision:
    return Revision(
        id=row.id,
        entry_id=row.entry_id,
        operation=Operation(row.operation),
        before=row.before_snapshot,
        after=row.after_snapshot,
        undone=row.undone_at is not None,
    )


class SqlJournalRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    def _entries(self, user_id: int):
        return (
            select(EntryRow, StationRow)
            .join(StationRow, EntryRow.station_id == StationRow.id)
            .where(EntryRow.user_id == user_id, StationRow.user_id == user_id)
            .execution_options(populate_existing=True)
        )

    async def _all(self, query) -> list[Entry]:
        return [_entry(*row) for row in (await self.session.execute(query)).all()]

    async def _one(self, query) -> Entry | None:
        row = (await self.session.execute(query)).first()
        return _entry(*row) if row else None

    async def exercises(self, user_id: int) -> list[tuple[Exercise, date | None]]:
        # Only exercises with an active entry: a name created by mistake and undone
        # does not haunt the list or the model's vocabulary.
        last = (
            select(EntryRow.station_id, func.max(EntryRow.training_date).label("last"))
            .where(EntryRow.user_id == user_id, EntryRow.deleted_at.is_(None))
            .group_by(EntryRow.station_id)
            .subquery()
        )
        rows = await self.session.execute(
            select(StationRow, last.c.last)
            .join(last, last.c.station_id == StationRow.id)
            .where(StationRow.user_id == user_id)
            .order_by(last.c.last.desc(), StationRow.name)
        )
        return [(_exercise(station), last_date) for station, last_date in rows.all()]

    async def exercise(self, user_id: int, exercise_id: int) -> Exercise | None:
        row = await self.session.scalar(
            select(StationRow).where(StationRow.id == exercise_id, StationRow.user_id == user_id)
        )
        return _exercise(row) if row else None

    async def create_exercise(self, user_id: int, name: str) -> Exercise:
        normal = normalize_name(name)
        await self.session.execute(
            pg_insert(StationRow)
            .values(user_id=user_id, name=name, normalized_name=normal)
            .on_conflict_do_nothing(constraint="uq_station_owner_name")
        )
        row = await self.session.scalar(
            select(StationRow).where(
                StationRow.user_id == user_id, StationRow.normalized_name == normal
            )
        )
        return _exercise(row)

    async def find_exercise(self, user_id: int, name: str) -> Exercise | None:
        """Any exercise of the user named like ``name``, hidden ones included.

        Names that differ only by «ё» match; an exact normalized name wins.
        """
        rows = list(await self.session.scalars(
            select(StationRow)
            .where(
                StationRow.user_id == user_id,
                func.replace(StationRow.normalized_name, "ё", "е") == fold_name(name),
            )
            .order_by(StationRow.id)
        ))
        exact = [row for row in rows if row.normalized_name == normalize_name(name)]
        row = (exact or rows or [None])[0]
        return _exercise(row) if row else None

    async def rename_exercise(self, user_id: int, exercise_id: int, name: str) -> None:
        await self.session.execute(
            update(StationRow)
            .where(StationRow.id == exercise_id, StationRow.user_id == user_id)
            .values(name=name, normalized_name=normalize_name(name))
        )

    async def entries_of(self, user_id: int, exercise_id: int) -> list[Entry]:
        return await self._all(
            self._entries(user_id)
            .where(EntryRow.station_id == exercise_id)
            .order_by(EntryRow.training_date, EntryRow.id)
        )

    async def move_entries(self, user_id: int, entry_ids: list[int], exercise_id: int) -> None:
        if not entry_ids:
            return
        await self.session.execute(
            update(EntryRow)
            .where(EntryRow.user_id == user_id, EntryRow.id.in_(entry_ids))
            .values(station_id=exercise_id, updated_at=utcnow())
        )

    async def entry(self, user_id: int, exercise_id: int, day: date) -> Entry | None:
        return await self._one(
            self._entries(user_id).where(
                EntryRow.station_id == exercise_id, EntryRow.training_date == day
            )
        )

    async def entry_by_id(self, user_id: int, entry_id: int) -> Entry | None:
        return await self._one(self._entries(user_id).where(EntryRow.id == entry_id))

    async def previous_entry(self, user_id: int, exercise_id: int, before: date) -> Entry | None:
        return await self._one(
            self._entries(user_id)
            .where(
                EntryRow.station_id == exercise_id,
                EntryRow.training_date < before,
                EntryRow.deleted_at.is_(None),
                func.jsonb_array_length(EntryRow.sets) > 0,
            )
            .order_by(EntryRow.training_date.desc(), EntryRow.id.desc())
            .limit(1)
        )

    async def day_entries(self, user_id: int, day: date) -> list[Entry]:
        return await self.entries_on(user_id, [day])

    async def entries_on(self, user_id: int, days: list[date]) -> list[Entry]:
        if not days:
            return []
        entries = await self._all(
            self._entries(user_id)
            .where(EntryRow.training_date.in_(days), EntryRow.deleted_at.is_(None))
            .order_by(EntryRow.training_date.desc(), EntryRow.created_at, EntryRow.id)
        )
        return [entry for entry in entries if entry.active]

    def _active_dates(self, user_id: int):
        return select(EntryRow.training_date).where(
            EntryRow.user_id == user_id, EntryRow.deleted_at.is_(None)
        )

    async def training_days(self, user_id: int, *, limit: int, offset: int = 0) -> list[date]:
        return list(await self.session.scalars(
            self._active_dates(user_id)
            .group_by(EntryRow.training_date)
            .order_by(EntryRow.training_date.desc())
            .limit(max(1, min(limit, 1000)))
            .offset(max(0, offset))
        ))

    async def adjacent_days(self, user_id: int, day: date) -> tuple[date | None, date | None]:
        dates = self._active_dates(user_id).subquery()
        row = (await self.session.execute(select(
            select(func.max(dates.c.training_date))
            .where(dates.c.training_date < day).scalar_subquery(),
            select(func.min(dates.c.training_date))
            .where(dates.c.training_date > day).scalar_subquery(),
        ))).one()
        return row[0], row[1]

    async def history(
        self,
        user_id: int,
        exercise_id: int | None = None,
        *,
        limit: int,
        offset: int = 0,
        until: date | None = None,
    ) -> list[Entry]:
        query = self._entries(user_id).where(EntryRow.deleted_at.is_(None))
        if exercise_id is not None:
            query = query.where(EntryRow.station_id == exercise_id)
        if until is not None:
            query = query.where(EntryRow.training_date <= until)
        return await self._all(
            query.order_by(EntryRow.training_date.desc(), EntryRow.id.desc())
            .limit(max(1, min(limit, 1000)))
            .offset(max(0, offset))
        )

    async def journal_span(self, user_id: int, until: date) -> tuple[date | None, int]:
        row = (
            await self.session.execute(
                select(
                    func.min(EntryRow.training_date),
                    func.count(func.distinct(EntryRow.training_date)),
                ).where(
                    EntryRow.user_id == user_id,
                    EntryRow.deleted_at.is_(None),
                    EntryRow.training_date <= until,
                )
            )
        ).one()
        return row[0], int(row[1] or 0)

    async def save(
        self, user_id: int, entry: Entry, operation: Operation, before: dict[str, Any] | None
    ) -> int:
        if entry.id is None:
            row = EntryRow(
                user_id=user_id,
                station_id=entry.exercise.id,
                training_date=entry.date,
                revision=0,
                created_at=utcnow(),
            )
            self.session.add(row)
        else:
            row = await self.session.get(EntryRow, entry.id, populate_existing=True)
            if row is None or row.user_id != user_id:
                raise LookupError("entry is not owned by this user")
        row.sets = [item.record(number) for number, item in enumerate(entry.sets, 1)]
        row.session_note, row.next_time = entry.session_note, entry.plan
        row.deleted_at = (row.deleted_at or utcnow()) if entry.deleted else None
        row.revision += 1
        row.updated_at = utcnow()
        await self.session.flush()
        entry.id, entry.revision = row.id, row.revision
        revision = RevisionRow(
            entry_id=row.id,
            user_id=user_id,
            revision=row.revision,
            operation=operation.value,
            before_snapshot=before,
            after_snapshot=entry.snapshot(),
            created_at=utcnow(),
        )
        self.session.add(revision)
        await self.session.flush()
        return revision.id

    async def revision(self, user_id: int, revision_id: int) -> Revision | None:
        row = await self.session.scalar(
            select(RevisionRow)
            .where(RevisionRow.id == revision_id, RevisionRow.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        return _revision(row) if row else None

    async def recent_revisions(self, user_id: int, limit: int) -> list[Revision]:
        rows = await self.session.scalars(
            select(RevisionRow)
            .where(
                RevisionRow.user_id == user_id,
                RevisionRow.undone_at.is_(None),
                RevisionRow.operation.notin_(NOT_UNDOABLE),
            )
            .order_by(RevisionRow.id.desc())
            .limit(limit)
            .execution_options(populate_existing=True)
        )
        return [_revision(row) for row in rows]

    async def recent_revisions_with_entries(
        self, user_id: int, limit: int
    ) -> list[tuple[Revision, Entry]]:
        rows = await self.session.execute(
            select(RevisionRow, EntryRow, StationRow)
            .join(EntryRow, RevisionRow.entry_id == EntryRow.id)
            .join(StationRow, EntryRow.station_id == StationRow.id)
            .where(
                RevisionRow.user_id == user_id,
                EntryRow.user_id == user_id,
                StationRow.user_id == user_id,
                RevisionRow.undone_at.is_(None),
                RevisionRow.operation.notin_(NOT_UNDOABLE),
            )
            .order_by(RevisionRow.id.desc())
            .limit(limit)
            .execution_options(populate_existing=True)
        )
        return [(_revision(rev), _entry(entry, station)) for rev, entry, station in rows.all()]

    async def mark_undone(self, revision_id: int) -> None:
        await self.session.execute(
            update(RevisionRow).where(RevisionRow.id == revision_id).values(undone_at=utcnow())
        )

    async def last_revision_id(self, user_id: int) -> int:
        return await self.session.scalar(
            select(func.coalesce(func.max(RevisionRow.id), 0))
            .where(RevisionRow.user_id == user_id)
        )

    async def changed_since(self, user_id: int, revision_id: int) -> bool:
        """Whether an active change of an entry came after ``revision_id``."""
        return await self.session.scalar(
            select(
                select(RevisionRow.id)
                .where(
                    RevisionRow.user_id == user_id,
                    RevisionRow.id > revision_id,
                    RevisionRow.undone_at.is_(None),
                    RevisionRow.operation.notin_(NOT_UNDOABLE),
                )
                .exists()
            )
        )

    async def add_rename(
        self,
        user_id: int,
        exercise_id: int,
        target_id: int | None,
        old_name: str,
        new_name: str,
        moved: list[int],
        merged: list[int],
        last_revision_id: int,
    ) -> int:
        row = ExerciseRenameRow(
            user_id=user_id,
            station_id=exercise_id,
            target_station_id=target_id,
            old_name=old_name,
            new_name=new_name,
            moved_entry_ids=list(moved),
            merge_revision_ids=list(merged),
            last_revision_id=last_revision_id,
            created_at=utcnow(),
        )
        self.session.add(row)
        await self.session.flush()
        return row.id

    async def latest_rename(self, user_id: int) -> Rename | None:
        row = await self.session.scalar(
            select(ExerciseRenameRow)
            .where(ExerciseRenameRow.user_id == user_id, ExerciseRenameRow.undone_at.is_(None))
            .order_by(ExerciseRenameRow.id.desc())
            .limit(1)
            .execution_options(populate_existing=True)
        )
        return _rename(row) if row else None

    async def rename(self, user_id: int, rename_id: int) -> Rename | None:
        row = await self.session.scalar(
            select(ExerciseRenameRow)
            .where(ExerciseRenameRow.id == rename_id, ExerciseRenameRow.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        return _rename(row) if row else None

    async def mark_rename_undone(self, rename_id: int) -> None:
        await self.session.execute(
            update(ExerciseRenameRow)
            .where(ExerciseRenameRow.id == rename_id)
            .values(undone_at=utcnow())
        )

    async def search(self, user_id: int, query: HistoryQuery, limit: int) -> list[Entry]:
        statement = self._entries(user_id).where(
            EntryRow.deleted_at.is_(None),
            EntryRow.training_date >= query.start,
            EntryRow.training_date <= query.end,
        )
        if query.exercise is not None:
            statement = statement.where(
                StationRow.normalized_name == normalize_name(query.exercise)
            )
        return await self._all(
            statement.order_by(EntryRow.training_date, EntryRow.id)
            .offset(max(0, query.offset))
            .limit(limit)
        )


class SqlChatStateRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, user_id: int) -> ChatState:
        row = await self.session.get(ChatStateRow, user_id, populate_existing=True)
        return ChatState.from_dict(row.state if row else None)

    async def save(self, user_id: int, state: ChatState) -> None:
        values = {"state": state.to_dict(), "updated_at": utcnow()}
        await self.session.execute(
            pg_insert(ChatStateRow)
            .values(user_id=user_id, **values)
            .on_conflict_do_update(index_elements=["user_id"], set_=values)
        )


class SqlCoachMemoryRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, user_id: int) -> CoachMemory:
        row = await self.session.get(CoachMemoryRow, user_id, populate_existing=True)
        if row is None:
            return CoachMemory()
        return CoachMemory(
            profile=dict(row.profile or {}),
            turns=list(row.turns or []),
            profile_undo=list(row.profile_undo or []),
        )

    async def save(self, user_id: int, memory: CoachMemory) -> None:
        values = {
            "profile": memory.profile,
            "turns": memory.turns,
            "profile_undo": memory.profile_undo,
            "updated_at": utcnow(),
        }
        await self.session.execute(
            pg_insert(CoachMemoryRow)
            .values(user_id=user_id, version=1, **values)
            .on_conflict_do_update(
                index_elements=["user_id"],
                set_={**values, "version": CoachMemoryRow.version + 1},
            )
        )


class SqlEventLog:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(self, user_id: int, kind: str, properties: dict[str, Any]) -> None:
        self.session.add(
            EventRow(user_id=user_id, event_type=kind, properties=properties, created_at=utcnow())
        )
        await self.session.flush()


class SqlUpdateLog:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, update_id: int, user_id: int) -> dict[str, Any] | None:
        row = await self.session.get(ProcessedUpdateRow, update_id, populate_existing=True)
        if row is None or row.user_id != user_id:
            return None
        return dict(row.result)

    async def put(self, update_id: int, user_id: int, result: dict[str, Any]) -> None:
        await self.session.execute(
            pg_insert(ProcessedUpdateRow)
            .values(update_id=update_id, user_id=user_id, result=result, created_at=utcnow())
            .on_conflict_do_update(
                index_elements=["update_id"],
                set_={"result": result},
                where=ProcessedUpdateRow.user_id == user_id,
            )
        )

    async def cleanup_updates(self, before: datetime) -> int:
        result = await self.session.execute(
            delete(ProcessedUpdateRow).where(ProcessedUpdateRow.created_at < before)
        )
        return int(result.rowcount or 0)


class SqlAccessRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def contains(self, user_id: int) -> bool:
        return await self.session.get(AllowedUserRow, user_id) is not None

    async def add(self, user_id: int, added_by: int) -> bool:
        result = await self.session.execute(
            pg_insert(AllowedUserRow)
            .values(user_id=user_id, added_by=added_by, created_at=utcnow())
            .on_conflict_do_nothing(index_elements=["user_id"])
        )
        return result.rowcount > 0

    async def remove(self, user_id: int) -> bool:
        result = await self.session.execute(
            delete(AllowedUserRow).where(AllowedUserRow.user_id == user_id)
        )
        return result.rowcount > 0

    async def all(self) -> list[int]:
        return list(
            await self.session.scalars(
                select(AllowedUserRow.user_id).order_by(AllowedUserRow.created_at)
            )
        )


def _program(row: ProgramRow) -> Program:
    return Program(
        id=row.id,
        status=row.status,
        goal=row.goal,
        days_per_week=row.days_per_week,
        text=row.text,
        created_at=row.created_at,
        finished_at=row.finished_at,
    )


class SqlProgramRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def latest(self, user_id: int, status: str | None = None) -> Program | None:
        query = select(ProgramRow).where(ProgramRow.user_id == user_id)
        if status is not None:
            query = query.where(ProgramRow.status == status)
        row = await self.session.scalar(
            query.order_by(ProgramRow.created_at.desc(), ProgramRow.id.desc()).limit(1)
        )
        return _program(row) if row else None

    async def get(self, user_id: int, program_id: int) -> Program | None:
        row = await self.session.scalar(
            select(ProgramRow).where(ProgramRow.id == program_id, ProgramRow.user_id == user_id)
        )
        return _program(row) if row else None

    async def create(
        self, user_id: int, goal: str, days_per_week: int | None, model: str, now: datetime
    ) -> Program:
        row = ProgramRow(
            user_id=user_id, status="pending", goal=goal, days_per_week=days_per_week,
            model=model, created_at=now,
        )
        self.session.add(row)
        await self.session.flush()
        return _program(row)

    async def finish(self, program_id: int, status: str, text: str | None) -> bool:
        result = await self.session.execute(
            update(ProgramRow)
            .where(ProgramRow.id == program_id, ProgramRow.status == "pending")
            .values(status=status, text=text, finished_at=utcnow())
        )
        return result.rowcount > 0

    async def fail_pending(self) -> None:
        await self.session.execute(
            update(ProgramRow)
            .where(ProgramRow.status == "pending")
            .values(status="failed", finished_at=utcnow())
        )
