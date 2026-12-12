"""Applying understood operations to the journal, and undoing them.

Every method runs inside the caller's unit of work, so a message with several
operations is saved completely or not at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..domain.errors import DomainError
from ..domain.naming import clean_name, find_candidates, normalize_name
from ..domain.workout import Entry, Exercise, Operation as Op, Revision
from .commands import Action, Operation
from .ports import UnitOfWork
from .state import Focus

UNDO_SEARCH = 20


def plural(count: int, forms: tuple[str, str, str]) -> str:
    """Russian plural: (1 подход, 2 подхода, 5 подходов)."""
    tail = count % 100
    if 11 <= tail <= 14:
        form = forms[2]
    elif count % 10 == 1:
        form = forms[0]
    elif 2 <= count % 10 <= 4:
        form = forms[1]
    else:
        form = forms[2]
    return f"{count} {form}"


SETS = ("подход", "подхода", "подходов")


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
    async def apply(
        self,
        uow: UnitOfWork,
        user_id: int,
        operations: tuple[Operation, ...],
        *,
        today: date,
        focus: Focus | None,
    ) -> list[Change | Shown | ShownDay]:
        """Resolve every operation first, then write; nothing is saved on any error."""
        targets = await self._resolve(uow, user_id, operations, today, focus)
        results: list[Change | Shown | ShownDay] = []
        created: dict[str, Exercise] = {}
        for target in targets:
            if target.operation.action is Action.UNDO:
                results.append(await self.undo(uow, user_id))
                continue
            if target.operation.action is Action.DAY:
                results.append(ShownDay(target.day))
                continue
            exercise = target.exercise or created.get(normalize_name(target.name))
            if target.operation.action is Action.SHOW:
                results.append(Shown(exercise, target.day))
                continue
            if exercise is None:
                exercise = await uow.journal.create_exercise(user_id, target.name)
                created[normalize_name(exercise.name)] = exercise
            results.append(await self._write(uow, user_id, exercise, target, today))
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

    async def latest_undoable(self, uow: UnitOfWork, user_id: int) -> Revision | None:
        for revision in await uow.journal.recent_revisions(user_id, UNDO_SEARCH):
            entry = await uow.journal.entry_by_id(user_id, revision.entry_id)
            if entry is not None and revision.can_undo(entry):
                return revision
        return None

    async def undo(self, uow: UnitOfWork, user_id: int, revision_id: int | None = None) -> Change:
        if revision_id is None:
            revision = await self.latest_undoable(uow, user_id)
            if revision is None:
                raise DomainError("Отменять нечего.")
        else:
            revision = await uow.journal.revision(user_id, revision_id)
        entry = revision and await uow.journal.entry_by_id(user_id, revision.entry_id)
        if revision is None or entry is None or not revision.can_undo(entry):
            raise DomainError("Это изменение уже не отменить: после него запись менялась.")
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
