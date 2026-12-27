from dataclasses import asdict, dataclass, field
from datetime import date
from enum import StrEnum
from typing import Any

from ..domain.profile import ProfilePatch
from ..domain.workout import LoadKind, SetPatch, WorkoutSet


class Action(StrEnum):
    ADD = "add"          # new performed sets and/or notes
    UPDATE = "update"    # change recorded sets or replace notes
    DELETE = "delete"    # remove sets, or the whole entry
    REPEAT = "repeat"    # copy the previous session, optionally with changes
    SHOW = "show"        # open an exercise without changing anything
    DAY = "day"          # show a whole training day without changing anything
    UNDO = "undo"        # take back the latest change
    RENAME = "rename"    # give an exercise a new name in its whole history


@dataclass(frozen=True)
class SetSpec:
    """A set as heard. ``position`` addresses a recorded set (1-based, -1 = last)."""

    position: int | None = None
    kg: float | None = None
    reps: int | None = None
    load: LoadKind | None = None
    rir: int | None = None
    note: str | None = None
    is_warmup: bool | None = None

    def patch(self) -> SetPatch:
        return SetPatch(
            kg=self.kg,
            reps=self.reps,
            load=self.load,
            rir=self.rir,
            note=self.note,
            is_warmup=self.is_warmup,
        )

    def build(self, number: int) -> WorkoutSet:
        return WorkoutSet.create(
            number,
            reps=self.reps,
            load=self.load,
            kg=self.kg,
            rir=self.rir,
            note=self.note,
            is_warmup=self.is_warmup,
        )


@dataclass(frozen=True)
class Operation:
    action: Action
    exercise: str | None = None
    date: "date | None" = None
    sets: tuple[SetSpec, ...] = ()
    session_note: str | None = None
    plan: str | None = None
    # Filled by the application after the user picks an exercise from a list.
    exercise_id: int | None = None
    new_exercise: bool = False
    new_name: str | None = None         # RENAME: what the exercise is called from now on

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["date"] = self.date.isoformat() if self.date else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Operation":
        return cls(
            action=Action(data["action"]),
            exercise=data.get("exercise"),
            date=date.fromisoformat(data["date"]) if data.get("date") else None,
            sets=tuple(
                SetSpec(**{**item, "load": LoadKind(item["load"]) if item.get("load") else None})
                for item in data.get("sets") or ()
            ),
            session_note=data.get("session_note"),
            plan=data.get("plan"),
            exercise_id=data.get("exercise_id"),
            new_exercise=bool(data.get("new_exercise")),
            new_name=data.get("new_name"),
        )


@dataclass(frozen=True)
class Interpretation:
    operations: tuple[Operation, ...] = ()
    coach: bool = False                 # the message (also) asks the coach something
    question: str | None = None         # what to ask before anything can be saved
    options: tuple[str, ...] = ()       # short ready answers to the question
    profile: ProfilePatch | None = None  # facts about the user to save, clear or show


@dataclass(frozen=True)
class EntryBrief:
    exercise: str
    date: date
    sets: tuple[WorkoutSet, ...] = ()
    session_note: str | None = None
    plan: str | None = None


@dataclass(frozen=True)
class PendingBrief:
    messages: tuple[str, ...]
    question: str


@dataclass(frozen=True)
class InterpretContext:
    today: date
    exercises: tuple[str, ...] = ()
    focus_exercise: str | None = None
    focus_date: date | None = None
    focus: EntryBrief | None = None
    previous: EntryBrief | None = None
    day_entries: tuple[EntryBrief, ...] = field(default_factory=tuple)
    pending: PendingBrief | None = None
    coach_reply: str | None = None      # the coach's last answer, when it spoke last
    training_days: tuple[date, ...] = ()  # recent dates with entries, newest first
    profile: dict[str, Any] = field(default_factory=dict)  # saved facts about the user
    profile_open: bool = False          # the /profile card is what the user looks at
