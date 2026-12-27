import datetime
import math
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from .errors import DomainError

MAX_KG = 1000
MAX_REPS = 1000
MAX_NOTE = 1000


class LoadKind(StrEnum):
    """How the weight was counted. Values are stored in the database as is."""

    KG = "kg"
    PER_HAND = "kg_per_hand"
    PER_SIDE = "kg_per_side"
    BODYWEIGHT = "bodyweight"


class Operation(StrEnum):
    """Revision operation names, shared with rows written by earlier versions."""

    APPEND = "append"
    EDIT = "edit"
    REPEAT = "repeat"
    DELETE = "delete"
    UNDO = "undo"
    MERGE = "merge"  # part of an exercise rename; undone only together with it


def _kg(value: Any, prefix: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainError(f"{prefix}: вес — это число в кг.")
    if not math.isfinite(value) or not 0 < value <= MAX_KG:
        raise DomainError(f"{prefix}: недопустимый вес {value:g} кг.")
    # Whole weights stay integers, like the rows already stored.
    return int(value) if float(value).is_integer() else float(value)


def _whole(value: Any) -> Any:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DomainError("Заметка должна быть текстом.")
    value = value.strip()
    if len(value) > MAX_NOTE:
        raise DomainError(f"Заметка длиннее {MAX_NOTE} символов.")
    return value or None


def _join(old: str | None, new: str | None) -> str | None:
    return "\n".join(part for part in (old, new) if part) or None


@dataclass(frozen=True)
class SetPatch:
    """Changed fields of a recorded set. ``None`` keeps the stored value."""

    kg: float | None = None
    reps: int | None = None
    load: LoadKind | None = None
    rir: int | None = None
    note: str | None = None
    is_warmup: bool | None = None

    @property
    def empty(self) -> bool:
        return all(
            value is None
            for value in (self.kg, self.reps, self.load, self.rir, self.note, self.is_warmup)
        )


@dataclass(frozen=True)
class WorkoutSet:
    reps: int
    load: LoadKind = LoadKind.KG
    kg: int | float | None = None
    rir: int | None = None
    note: str | None = None
    is_warmup: bool = False

    @classmethod
    def create(
        cls,
        number: int,
        *,
        reps: Any,
        load: LoadKind | str | None = None,
        kg: Any = None,
        rir: Any = None,
        note: Any = None,
        is_warmup: Any = False,
    ) -> "WorkoutSet":
        """A validated set; ``number`` only names the set in error messages."""
        prefix = f"Подход {number}"
        reps = _whole(reps)
        if reps is None:
            raise DomainError(f"{prefix}: сколько повторов?")
        if isinstance(reps, bool) or not isinstance(reps, int):
            raise DomainError(f"{prefix}: повторы — целое число.")
        if not 1 <= reps <= MAX_REPS:
            raise DomainError(f"{prefix}: недопустимое число повторов ({reps}).")
        if load is None:
            if kg is None:
                raise DomainError(f"{prefix}: какой вес? Или скажите «свой вес».")
            load = LoadKind.KG
        try:
            load = LoadKind(load)
        except ValueError:
            raise DomainError(f"{prefix}: непонятный тип нагрузки.") from None
        if load is LoadKind.BODYWEIGHT:
            if kg is not None:
                raise DomainError(
                    f"{prefix}: для своего веса килограммы не указываются. "
                    "Отягощение запишите заметкой."
                )
        elif kg is None:
            raise DomainError(f"{prefix}: какой вес?")
        else:
            kg = _kg(kg, prefix)
        rir = _whole(rir)
        if rir is not None and (
            isinstance(rir, bool) or not isinstance(rir, int) or not 0 <= rir <= 10
        ):
            raise DomainError(f"{prefix}: запас повторов (RIR) — целое число от 0 до 10.")
        if is_warmup is None:
            is_warmup = False
        if not isinstance(is_warmup, bool):
            raise DomainError(f"{prefix}: признак разминки должен быть булевым значением.")
        return cls(reps=reps, load=load, kg=kg, rir=rir, note=_text(note), is_warmup=is_warmup)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "WorkoutSet":
        """Trust a stored set: it was validated when it was written."""
        return cls(
            reps=record["reps"],
            load=LoadKind(record.get("load_kind") or LoadKind.KG),
            kg=_whole(record.get("kg")),
            rir=record.get("rir"),
            note=record.get("note"),
            is_warmup=bool(record.get("is_warmup", False)),
        )

    def record(self, position: int) -> dict[str, Any]:
        return {
            "position": position,
            "kg": self.kg,
            "reps": self.reps,
            "load_kind": self.load.value,
            "rir": self.rir,
            "note": self.note,
            "is_warmup": self.is_warmup,
        }

    def working(self) -> "WorkoutSet":
        """Weight, repetitions and warmup flag: what «как в прошлый раз» copies."""
        return replace(self, rir=None, note=None)

    def patched(self, patch: SetPatch, number: int) -> "WorkoutSet":
        load = patch.load or self.load
        if patch.kg is not None:
            kg = patch.kg
        elif load is LoadKind.BODYWEIGHT or self.load is LoadKind.BODYWEIGHT:
            # Switching to or from bodyweight never keeps a stale number.
            kg = None
        else:
            kg = self.kg
        return WorkoutSet.create(
            number,
            reps=self.reps if patch.reps is None else patch.reps,
            load=load,
            kg=kg,
            rir=self.rir if patch.rir is None else patch.rir,
            note=self.note if patch.note is None else patch.note,
            is_warmup=self.is_warmup if patch.is_warmup is None else patch.is_warmup,
        )


@dataclass(frozen=True)
class Exercise:
    id: int
    name: str


@dataclass
class Entry:
    exercise: Exercise
    date: datetime.date
    sets: list[WorkoutSet] = field(default_factory=list)
    session_note: str | None = None
    plan: str | None = None
    id: int | None = None
    revision: int = 0
    deleted: bool = False

    @property
    def active(self) -> bool:
        return not self.deleted and bool(self.sets or self.session_note or self.plan)

    def _missing(self) -> DomainError:
        return DomainError(
            f"За {self.date:%d.%m} в «{self.exercise.name}» ничего не записано."
        )

    def _revive(self) -> None:
        if self.deleted:
            self.sets, self.session_note, self.plan, self.deleted = [], None, None, False

    def _index(self, position: int) -> int:
        if position == -1 and self.sets:
            return len(self.sets)
        if not 1 <= position <= len(self.sets):
            raise DomainError(
                f"В «{self.exercise.name}» нет подхода №{position}: всего {len(self.sets)}."
            )
        return position

    def _patch(self, patches: list[tuple[int | None, SetPatch]]) -> None:
        sets, seen = list(self.sets), set()
        for position, patch in patches:
            if position is None:
                if len(sets) != 1:
                    raise DomainError("Какой подход исправить? Назовите номер: «во втором 65».")
                position = 1
            index = self._index(position)
            if index in seen:
                raise DomainError(f"Подход №{index} исправлен дважды в одном сообщении.")
            if patch.empty:
                raise DomainError(f"Что изменить в подходе №{index}?")
            seen.add(index)
            sets[index - 1] = sets[index - 1].patched(patch, index)
        self.sets = sets

    def add(self, sets: list[WorkoutSet], session_note: str | None = None, plan: str | None = None):
        session_note, plan = _text(session_note), _text(plan)
        if not sets and not session_note and not plan:
            raise DomainError("Нечего записать: назовите вес и повторы.")
        self._revive()
        self.sets = [*self.sets, *sets]
        self.session_note = _join(self.session_note, session_note)
        self.plan = _join(self.plan, plan)

    def update(
        self,
        patches: list[tuple[int | None, SetPatch]],
        session_note: str | None = None,
        plan: str | None = None,
    ) -> None:
        """Change recorded sets in place; notes given here replace the old ones."""
        if not self.active:
            raise self._missing()
        if not patches and session_note is None and plan is None:
            raise DomainError("Что исправить? Например: «в последнем 8 повторов».")
        self._patch(patches)
        if session_note is not None:
            self.session_note = _text(session_note)
        if plan is not None:
            self.plan = _text(plan)

    def remove(self, positions: list[int]) -> None:
        """Remove the given sets, or the whole entry when no positions are given."""
        if not self.active:
            raise self._missing()
        if not positions:
            self.delete()
            return
        doomed = {self._index(position) for position in positions}
        self.sets = [item for number, item in enumerate(self.sets, 1) if number not in doomed]
        if not self.active:
            self.delete()

    def delete(self) -> None:
        self.sets, self.session_note, self.plan, self.deleted = [], None, None, True

    def copy_from(self, source: "Entry", patches: list[tuple[int | None, SetPatch]]) -> None:
        """Copy the working values of ``source`` sets, then apply explicit changes."""
        if not self.deleted and self.sets:
            raise DomainError(
                f"За {self.date:%d.%m} в «{self.exercise.name}» уже есть подходы. "
                "Добавьте новые или исправьте записанные."
            )
        if not source.sets:
            raise DomainError("В прошлой записи нет подходов, повторять нечего.")
        self._revive()
        self.sets = [item.working() for item in source.sets]
        self._patch(patches)

    def snapshot(self) -> dict[str, Any]:
        """The revision snapshot format stored since the first version of the bot."""
        return {
            "id": self.id,
            "station": self.exercise.name,
            "station_id": self.exercise.id,
            "date": self.date.isoformat(),
            "sets": [item.record(number) for number, item in enumerate(self.sets, 1)],
            "session_note": self.session_note,
            "next_time": self.plan,
            "revision": self.revision,
            "deleted": self.deleted,
        }

    def content(self) -> tuple:
        records = tuple(
            tuple(sorted(item.record(n).items())) for n, item in enumerate(self.sets, 1)
        )
        return records, self.session_note, self.plan, self.deleted

    @staticmethod
    def content_of(snapshot: dict[str, Any]) -> tuple:
        sets = [WorkoutSet.from_record(record) for record in snapshot.get("sets") or []]
        records = tuple(tuple(sorted(item.record(n).items())) for n, item in enumerate(sets, 1))
        return (
            records,
            snapshot.get("session_note"),
            snapshot.get("next_time"),
            bool(snapshot.get("deleted")),
        )

    def restore(self, snapshot: dict[str, Any] | None) -> None:
        if snapshot is None:
            self.delete()
            return
        self.sets = [WorkoutSet.from_record(record) for record in snapshot.get("sets") or []]
        self.session_note = snapshot.get("session_note")
        self.plan = snapshot.get("next_time")
        self.deleted = bool(snapshot.get("deleted"))


@dataclass(frozen=True)
class Revision:
    """One recorded change of an entry, with the states before and after it."""

    id: int
    entry_id: int
    operation: Operation
    before: dict[str, Any] | None
    after: dict[str, Any]
    undone: bool = False

    def can_undo(self, entry: Entry) -> bool:
        """Undo is safe only while the entry still looks exactly as this change left it."""
        return (
            not self.undone
            and self.operation not in (Operation.UNDO, Operation.MERGE)
            and entry.id == self.entry_id
            and entry.content() == Entry.content_of(self.after)
        )


@dataclass(frozen=True)
class Rename:
    """An exercise renamed, or merged into ``target_id`` when that name was taken.

    ``moved`` are entries that changed exercise; ``merged`` are the MERGE revisions of
    same-day entries that were combined. ``last_revision_id`` is the newest revision of
    the user right after the rename: a later active revision means the journal changed.
    """

    id: int
    exercise_id: int
    target_id: int | None
    old_name: str
    new_name: str
    moved: tuple[int, ...] = ()
    merged: tuple[int, ...] = ()
    last_revision_id: int = 0
    undone: bool = False
