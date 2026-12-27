from dataclasses import dataclass
from datetime import date

from ..domain.workout import Entry, WorkoutSet

HEALTH_BLOCKED = (
    "Похоже, здесь есть сведения о здоровье. Я такое не храню: сообщение не сохранено и не "
    "передано AI. Пришлите то же без них, например «жим 60 на 10». С болью или травмой "
    "обратитесь к врачу."
)


@dataclass(frozen=True)
class EntryView:
    exercise_id: int
    exercise: str
    date: date
    sets: tuple[WorkoutSet, ...]
    session_note: str | None = None
    plan: str | None = None

    @classmethod
    def of(cls, entry: Entry) -> "EntryView":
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
    """An exercise in focus, or a full training day when ``exercise`` is None."""

    date: date
    today: date
    exercise_id: int | None = None
    exercise: str | None = None
    entry: EntryView | None = None          # the focus exercise on ``date``
    previous: EntryView | None = None       # its last earlier session
    others: tuple[EntryView, ...] = ()      # all entries on ``date`` (for the day card)
    notices: tuple[str, ...] = ()           # what just happened
    warning: str | None = None              # why something was not done
    undo_revision: int | None = None
    undo_rename: int | None = None          # the latest change is this exercise rename
    undo_profile: str | None = None         # the same message also changed the profile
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


@dataclass(frozen=True)
class ProgramView:
    """The saved program, the monthly limit and the way to a new one."""

    today: date
    goal: str | None
    program_id: int | None = None      # the latest ready program
    program_date: date | None = None
    available_on: date | None = None   # None: a new program can be made now
    generating: bool = False
    picking: bool = False              # choosing how many days a week
    warning: str | None = None         # too little journal for a good program
    notice: str | None = None
    live: bool = True


@dataclass(frozen=True)
class ProfileItem:
    key: str
    label: str
    value: str | None                  # None: not filled
    stated_on: date | None = None      # for facts that go stale


@dataclass(frozen=True)
class ProfileNote:
    id: str
    text: str
    date: date


@dataclass(frozen=True)
class ProfileView:
    """Everything the bot knows about the person; the models get exactly the same."""

    today: date
    items: tuple[ProfileItem, ...]     # every field, filled or not
    notes: tuple[ProfileNote, ...] = ()
    notices: tuple[str, ...] = ()
    warning: str | None = None
    undo_id: str | None = None
    clearing: bool = False             # choosing what to delete
    transcript: str | None = None
    live: bool = True


View = (
    CardView | ExercisesView | HistoryView | DaysView | QuestionView | MessageView | HelpView
    | ProgramView | ProfileView
)


@dataclass(frozen=True)
class Outcome:
    views: tuple[View, ...]
    saved: bool = False  # the journal or the profile changed


# Things a user can do by pressing a button or a slash command.


@dataclass(frozen=True)
class Undo:
    revision_id: int | None = None  # None: the latest change that can still be undone
    rename_id: int | None = None    # an exercise rename instead of an entry revision
    profile_id: str | None = None   # a change of the profile


@dataclass(frozen=True)
class OpenExercise:
    exercise_id: int
    date: "date | None" = None


@dataclass(frozen=True)
class RenameExercise:
    """Ask for a new name of the exercise; the answer renames it."""

    exercise_id: int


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
    pending_id: str | None = None


@dataclass(frozen=True)
class OpenDay:
    date: "date | None" = None  # None: today


@dataclass(frozen=True)
class Refresh:
    """An unknown or outdated button: show the current state."""


@dataclass(frozen=True)
class OpenProfile:
    clearing: bool = False


@dataclass(frozen=True)
class ForgetProfile:
    """Delete one field, one note, or everything when both are None."""

    key: str | None = None
    note_id: str | None = None


UserAction = (
    Undo | OpenExercise | RepeatLast | OpenHistory | ListExercises | ListDays | ChooseOption
    | CancelPending | OpenDay | Refresh | RenameExercise | OpenProfile | ForgetProfile
)


# The generated training program.


@dataclass(frozen=True)
class OpenProgram:
    pass


@dataclass(frozen=True)
class ShowProgram:
    pass


@dataclass(frozen=True)
class PickProgram:
    pass


@dataclass(frozen=True)
class GenerateProgram:
    days_per_week: int | None  # None: the coach chooses


ProgramAction = OpenProgram | ShowProgram | PickProgram | GenerateProgram
