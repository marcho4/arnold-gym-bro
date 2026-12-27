from dataclasses import dataclass
from datetime import date

from ..domain.errors import DomainError
from ..domain.naming import clean_name, find_candidates, normalize_name
from ..domain.profile import ProfilePatch, ProfileRevision
from ..domain.text import plural
from ..domain.workout import Entry, Exercise, Operation as Op, Rename, Revision
from .commands import Action, Operation
from .ports import UnitOfWork
from .profile import ProfileChanged, ProfileService
from .state import Focus

UNDO_SEARCH = 20


SETS = ("подход", "подхода", "подходов")
ENTRIES = ("запись", "записи", "записей")
STALE_UNDO = "Это изменение уже не отменить: после него запись менялась."


class NeedFocus(Exception):
    """An operation names no exercise and none is in focus."""

    def __init__(self, index: int):
        super().__init__(index)
        self.index = index


class NeedExercise(Exception):
    """A short name fits several exercises; the user has to pick one."""

    def __init__(self, index: int, name: str, candidates: list[Exercise], allow_new: bool):
        super().__init__(name)
        self.index, self.name, self.candidates, self.allow_new = index, name, candidates, allow_new


@dataclass(frozen=True)
class Change:
    entry: Entry
    operation: Op
    revision_id: int
    notice: str
    set_count: int


@dataclass(frozen=True)
class Renamed:
    """An exercise renamed or merged into another one, or such a change undone."""

    exercise: Exercise        # the exercise that carries the records now
    date: date | None         # the day to keep in focus; None: the caller decides
    rename_id: int
    notice: str
    source_id: int            # the exercise that was renamed
    target_id: int | None     # the one it was merged into
    moved: int                # active entries that changed exercise
    undone: bool = False


@dataclass(frozen=True)
class Shown:
    exercise: Exercise
    date: date


@dataclass(frozen=True)
class ShownDay:
    date: date


@dataclass(frozen=True)
class _Target:
    operation: Operation
    exercise: Exercise | None  # None: create ``name``
    name: str
    day: date


def _when(day: date, today: date) -> str:
    return "" if day == today else f" · {day:%d.%m}"


def _numbers(positions: list[int]) -> str:
    return ", ".join(f"№{p}" for p in positions)


class JournalService:
    def __init__(self, profile: ProfileService | None = None):
        self.profile = profile or ProfileService()

    async def apply(
        self,
        uow: UnitOfWork,
        user_id: int,
        operations: tuple[Operation, ...],
        *,
        today: date,
        focus: Focus | None,
        profile: ProfilePatch | None = None,
    ) -> list[Change | Renamed | Shown | ShownDay | ProfileChanged]:
        """Resolve every operation first, then write; nothing is saved on any error."""
        targets = await self._resolve(uow, user_id, operations, today, focus)
        results: list[Change | Renamed | Shown | ShownDay | ProfileChanged] = []
        created: dict[str, Exercise] = {}
        for target in targets:
            if target.operation.action is Action.UNDO:
                results.append(await self.undo(uow, user_id, today=today))
                continue
            if target.operation.action is Action.DAY:
                results.append(ShownDay(target.day))
                continue
            exercise = target.exercise or created.get(normalize_name(target.name))
            if target.operation.action is Action.SHOW:
                results.append(Shown(exercise, target.day))
                continue
            if target.operation.action is Action.RENAME:
                results.append(await self.rename(
                    uow, user_id, exercise, target.operation.new_name, target.day
                ))
                continue
            if exercise is None:
                exercise = await uow.journal.create_exercise(user_id, target.name)
                created[normalize_name(exercise.name)] = exercise
            results.append(await self._write(uow, user_id, exercise, target, today))
        if profile is not None and profile.changes:
            results.append(await self.profile.apply(uow, user_id, profile, today))
        return results

    async def _resolve(self, uow, user_id, operations, today, focus) -> list[_Target]:
        known = [exercise for exercise, _ in await uow.journal.exercises(user_id)]
        by_id = {exercise.id: exercise for exercise in known}
        focused = None
        if focus:
            # The focus may be an exercise whose only entry was just undone.
            focused = by_id.get(focus.exercise_id) or await uow.journal.exercise(
                user_id, focus.exercise_id
            )
        targets = []
        for index, op in enumerate(operations):
            exercise: Exercise | None
            if op.action is Action.UNDO:
                targets.append(_Target(op, None, "", today))
                continue
            if op.action is Action.DAY:
                day = op.date or today
                if day > today:
                    raise DomainError(f"{day:%d.%m} ещё не наступило.")
                targets.append(_Target(op, None, "", day))
                continue
            if op.action is Action.RENAME:
                if not (op.new_name or "").strip():
                    raise DomainError("Как назвать упражнение? Например: «переименуй в жим лёжа».")
                clean_name(op.new_name)
            if op.exercise_id is not None:
                exercise = by_id.get(op.exercise_id) or await uow.journal.exercise(
                    user_id, op.exercise_id
                )
                if exercise is None:
                    raise DomainError("Это упражнение уже не найдено. Откройте /exercises.")
                name = exercise.name
            elif not (op.exercise or "").strip():
                if focused is None:
                    raise NeedFocus(index)
                exercise, name = focused, focused.name
            else:
                name = clean_name(op.exercise)
                found = find_candidates(name, known)
                exact = len(found) == 1 and normalize_name(found[0].name) == normalize_name(name)
                if exact:
                    exercise = found[0]
                elif op.new_exercise:
                    exercise = None
                elif len(found) == 1:
                    exercise = found[0]
                elif found:
                    raise NeedExercise(
                        index, name, found, allow_new=op.action in (Action.ADD, Action.REPEAT)
                    )
                elif op.action in (Action.ADD, Action.REPEAT):
                    exercise = None
                else:
                    raise DomainError(f"Не нашёл упражнение «{name}». Список — /exercises.")
                if exercise is not None:
                    name = exercise.name
            if op.date is not None:
                day = op.date
            elif focus and exercise is not None and exercise.id == focus.exercise_id:
                day = focus.date
            else:
                day = today
            if day > today:
                raise DomainError(
                    f"{day:%d.%m} ещё не наступило. План на будущее скажите так: "
                    "«в следующий раз 75»."
                )
            targets.append(_Target(op, exercise, name, day))
        return targets

    async def _write(self, uow, user_id, exercise, target: _Target, today) -> Change:
        op = target.operation
        entry = await uow.journal.entry(user_id, exercise.id, target.day)
        if entry is None:
            entry = Entry(exercise=exercise, date=target.day)
        before = entry.snapshot() if entry.id is not None else None
        had = 0 if entry.deleted else len(entry.sets)
        where = f"{exercise.name}{_when(target.day, today)}"
        if op.action is Action.ADD:
            sets = [spec.build(had + number) for number, spec in enumerate(op.sets, 1)]
            entry.add(sets, op.session_note, op.plan)
            operation, count = Op.APPEND, len(sets)
            parts = [f"+{plural(count, SETS)}"] if sets else []
            if op.session_note:
                parts.append("заметка")
            if op.plan:
                parts.append("план на следующий раз")
            notice = f"{where}: {', '.join(parts)}"
        elif op.action is Action.UPDATE:
            entry.update([(s.position, s.patch()) for s in op.sets], op.session_note, op.plan)
            operation, count = Op.EDIT, len(op.sets)
            fixed = sorted({had if s.position == -1 else (s.position or 1) for s in op.sets})
            parts = [("исправлен подход " if len(fixed) == 1 else "исправлены подходы ")
                     + _numbers(fixed)] if fixed else []
            if op.session_note is not None:
                parts.append("заметка обновлена")
            if op.plan is not None:
                parts.append("план обновлён")
            notice = f"{where}: {', '.join(parts)}"
        elif op.action is Action.DELETE:
            positions = [s.position for s in op.sets if s.position is not None]
            if op.sets and not positions:
                raise DomainError("Какой подход удалить? Назовите номер: «удали второй подход».")
            entry.remove(positions)
            operation, count = Op.DELETE, had - (0 if entry.deleted else len(entry.sets))
            if entry.deleted:
                notice = f"Удалена запись «{exercise.name}» за {target.day:%d.%m}"
            else:
                removed = sorted({had if p == -1 else p for p in positions})
                notice = f"{where}: " + (
                    "удалён подход " if len(removed) == 1 else "удалены подходы "
                ) + _numbers(removed)
        else:
            source = await uow.journal.previous_entry(user_id, exercise.id, target.day)
            if source is None:
                raise DomainError(f"Нет прошлой записи «{exercise.name}», повторять нечего.")
            entry.copy_from(source, [(s.position, s.patch()) for s in op.sets])
            operation, count = Op.REPEAT, len(entry.sets)
            notice = f"{where}: как {source.date:%d.%m}, {plural(count, SETS)}" + (
                " с изменениями" if op.sets else ""
            )
        revision = await uow.journal.save(user_id, entry, operation, before)
        return Change(entry, operation, revision, notice, count)

    async def rename(
        self, uow: UnitOfWork, user_id: int, exercise: Exercise, new_name: str, day: date
    ) -> Renamed:
        """Rename the exercise everywhere; a name that is taken merges the two."""
        name = clean_name(new_name)
        if name == exercise.name:
            raise DomainError(f"Упражнение уже называется «{name}».")
        target = await uow.journal.find_exercise(user_id, name)
        moved: list[int] = []
        merged: list[int] = []
        if target is None or target.id == exercise.id:
            await uow.journal.rename_exercise(user_id, exercise.id, name)
            result, target_id, count = Exercise(exercise.id, name), None, 0
            notice = f"Переименовано: «{exercise.name}» → «{name}»"
        else:
            # A hidden namesake (all its entries deleted) is merged silently.
            visible = any(
                known.id == target.id for known, _ in await uow.journal.exercises(user_id)
            )
            moved, merged, count = await self._merge(uow, user_id, exercise, target)
            result, target_id = target, target.id
            if visible:
                notice = f"«{exercise.name}» объединено с «{target.name}»" + (
                    f": {plural(count, ENTRIES)}" if count else ""
                )
            else:
                notice = f"Переименовано: «{exercise.name}» → «{target.name}»"
        rename_id = await uow.journal.add_rename(
            user_id, exercise.id, target_id, exercise.name, result.name, moved, merged,
            await uow.journal.last_revision_id(user_id),
        )
        return Renamed(result, day, rename_id, notice, exercise.id, target_id, count)

    async def _merge(
        self, uow: UnitOfWork, user_id: int, source: Exercise, target: Exercise
    ) -> tuple[list[int], list[int], int]:
        """Move every entry of ``source`` to ``target``; same-day entries are combined."""
        taken = {entry.date: entry for entry in await uow.journal.entries_of(user_id, target.id)}
        moved: list[int] = []
        merged: list[int] = []
        count = 0
        for entry in await uow.journal.entries_of(user_id, source.id):
            other = taken.get(entry.date)
            if other is None:
                moved.append(entry.id)
                count += entry.active
                continue
            if not entry.active:
                continue  # a deleted tombstone stays with the old name
            before = other.snapshot()
            other.add(list(entry.sets), entry.session_note, entry.plan)
            merged.append(await uow.journal.save(user_id, other, Op.MERGE, before))
            before = entry.snapshot()
            entry.delete()
            merged.append(await uow.journal.save(user_id, entry, Op.MERGE, before))
            count += 1
        await uow.journal.move_entries(user_id, moved, target.id)
        return moved, merged, count

    async def _undo_rename(self, uow: UnitOfWork, user_id: int, rename: Rename | None) -> Renamed:
        """Only the latest change can be a rename to undo: nothing touched it since."""
        latest = await uow.journal.latest_rename(user_id)
        if (
            rename is None or latest is None or latest.id != rename.id
            or await uow.journal.changed_since(user_id, rename.last_revision_id)
        ):
            raise DomainError(STALE_UNDO)
        source = await uow.journal.exercise(user_id, rename.exercise_id)
        if source is None:
            raise DomainError(STALE_UNDO)
        if rename.target_id is None:
            holder = await uow.journal.find_exercise(user_id, rename.old_name)
            if holder is not None and holder.id != source.id and (
                normalize_name(holder.name) == normalize_name(rename.old_name)
            ):
                raise DomainError(STALE_UNDO)
            await uow.journal.rename_exercise(user_id, source.id, rename.old_name)
            source = Exercise(source.id, rename.old_name)
            notice = f"Отменено переименование: снова «{rename.old_name}»"
        else:
            await uow.journal.move_entries(user_id, list(rename.moved), source.id)
            for revision_id in reversed(rename.merged):
                revision = await uow.journal.revision(user_id, revision_id)
                entry = revision and await uow.journal.entry_by_id(user_id, revision.entry_id)
                if entry is None:
                    raise DomainError(STALE_UNDO)
                before = entry.snapshot()
                entry.restore(revision.before)
                await uow.journal.save(user_id, entry, Op.UNDO, before)
                await uow.journal.mark_undone(revision.id)
            notice = f"Отменено объединение «{rename.old_name}» с «{rename.new_name}»"
        await uow.journal.mark_rename_undone(rename.id)
        return Renamed(
            source, None, rename.id, notice, source.id, rename.target_id,
            len(rename.moved) + len(rename.merged) // 2, undone=True,
        )

    async def latest_undoable(
        self, uow: UnitOfWork, user_id: int
    ) -> Revision | Rename | ProfileRevision | None:
        """The newest change of the journal or the profile: they share one order of undo."""
        change = await self._latest_journal_change(uow, user_id)
        profile = await self.profile.latest(uow, user_id)
        if profile is None:
            return change
        if isinstance(change, Rename):
            newer = change.id > profile.last_rename_id
        else:
            newer = change is not None and change.id > profile.last_revision_id
        return change if newer else profile

    async def _latest_journal_change(
        self, uow: UnitOfWork, user_id: int
    ) -> Revision | Rename | None:
        rename = await uow.journal.latest_rename(user_id)
        if rename is not None and not await uow.journal.changed_since(
            user_id, rename.last_revision_id
        ):
            return rename
        for revision, entry in await uow.journal.recent_revisions_with_entries(
            user_id, UNDO_SEARCH
        ):
            if revision.can_undo(entry):
                return revision
        return None

    async def undo(
        self,
        uow: UnitOfWork,
        user_id: int,
        revision_id: int | None = None,
        rename_id: int | None = None,
        profile_id: str | None = None,
        *,
        today: date,
    ) -> Change | Renamed | ProfileChanged:
        if profile_id is not None:
            return await self.profile.undo(uow, user_id, profile_id, today)
        if rename_id is not None:
            rename = await uow.journal.rename(user_id, rename_id)
            return await self._undo_rename(uow, user_id, rename)
        if revision_id is None:
            latest = await self.latest_undoable(uow, user_id)
            if latest is None:
                raise DomainError("Отменять нечего.")
            if isinstance(latest, ProfileRevision):
                return await self.profile.undo(uow, user_id, latest.id, today)
            if isinstance(latest, Rename):
                return await self._undo_rename(uow, user_id, latest)
            revision = latest
        else:
            revision = await uow.journal.revision(user_id, revision_id)
        entry = revision and await uow.journal.entry_by_id(user_id, revision.entry_id)
        if revision is None or entry is None or not revision.can_undo(entry):
            raise DomainError(STALE_UNDO)
        before = entry.snapshot()
        entry.restore(revision.before)
        saved = await uow.journal.save(user_id, entry, Op.UNDO, before)
        await uow.journal.mark_undone(revision.id)
        what = {
            Op.APPEND: "добавление в",
            Op.EDIT: "исправление в",
            Op.DELETE: "удаление в",
            Op.REPEAT: "повтор в",
        }.get(revision.operation, "изменение в")
        notice = f"Отменено {what} «{entry.exercise.name}» за {entry.date:%d.%m}"
        return Change(entry, Op.UNDO, saved, notice, len(entry.sets))
