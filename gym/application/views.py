"""What the user should see, and what they can press. Rendering is the transport's job.

A *live* view is a working message: the transport keeps only the latest one in the
chat and replaces it in place. Other views (coach answers, help) stay in history.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ..domain.workout import Entry, WorkoutSet


@dataclass(frozen=True)
class EntryView:
    exercise_id: int
    exercise: str
    date: date
    sets: tuple[WorkoutSet, ...]
    session_note: str | None = None
    plan: str | None = None

    @classmethod
    def of(cls, entry: Entry) -> EntryView:
        return cls(
            exercise_id=entry.exercise.id,
            exercise=entry.exercise.name,
            date=entry.date,
            sets=tuple(entry.sets),
            session_note=entry.session_note,
            plan=entry.plan,
        )


@dataclass(frozen=True)
class CardView:
    """A training day. With an exercise in focus it shows that exercise in full."""

    date: date
    today: date
    exercise_id: int | None = None
    exercise: str | None = None
    entry: EntryView | None = None          # the focus exercise on ``date``
    previous: EntryView | None = None       # its last earlier session
    others: tuple[EntryView, ...] = ()      # the rest of the day
    notices: tuple[str, ...] = ()           # what just happened
    warning: str | None = None              # why something was not done
    undo_revision: int | None = None
    can_repeat: bool = False
    transcript: str | None = None
    earlier: date | None = None             # the training day before ``date``
    later: date | None = None               # the next one, or today
    live: bool = True


@dataclass(frozen=True)
class ExerciseItem:
    id: int
    name: str
    last_date: date | None


@dataclass(frozen=True)
class ExercisesView:
    today: date
    items: tuple[ExerciseItem, ...]
    offset: int
    total: int
    page_size: int
    notice: str | None = None
    live: bool = True


@dataclass(frozen=True)
class HistoryView:
    today: date
    exercise_id: int
    exercise: str
    entries: tuple[EntryView, ...]
    offset: int
    page_size: int
    has_more: bool
    live: bool = True


@dataclass(frozen=True)
class DayItem:
    date: date
    exercises: tuple[str, ...]
    set_count: int


@dataclass(frozen=True)
class DaysView:
    """Training days, newest first: the journal grouped by date."""

    today: date
    items: tuple[DayItem, ...]
    offset: int
    page_size: int
    has_more: bool
    live: bool = True


@dataclass(frozen=True)
class QuestionView:
    text: str
    options: tuple[str, ...]
    pending_id: str
    transcript: str | None = None
    live: bool = True


@dataclass(frozen=True)
class MessageView:
    text: str
    live: bool = False


@dataclass(frozen=True)
class HelpView:
    live: bool = False


View = CardView | ExercisesView | HistoryView | DaysView | QuestionView | MessageView | HelpView


@dataclass(frozen=True)
class Outcome:
    views: tuple[View, ...]
    saved: bool = False  # the journal changed


# Things a user can do by pressing a button or a slash command.


@dataclass(frozen=True)
class Undo:
    revision_id: int | None = None  # None: the latest change that can still be undone


@dataclass(frozen=True)
class OpenExercise:
    exercise_id: int
    date: date | None = None


@dataclass(frozen=True)
class RepeatLast:
    exercise_id: int


@dataclass(frozen=True)
class OpenHistory:
    exercise_id: int
    offset: int = 0


@dataclass(frozen=True)
class ListExercises:
    offset: int = 0


@dataclass(frozen=True)
class ListDays:
    offset: int = 0


@dataclass(frozen=True)
class ChooseOption:
    pending_id: str
    index: int


@dataclass(frozen=True)
class CancelPending:
    pass


@dataclass(frozen=True)
class OpenDay:
    date: date | None = None  # None: today


@dataclass(frozen=True)
class Refresh:
    """An unknown or outdated button: show the current state."""


UserAction = (
    Undo | OpenExercise | RepeatLast | OpenHistory | ListExercises | ListDays | ChooseOption
    | CancelPending | OpenDay | Refresh
)
