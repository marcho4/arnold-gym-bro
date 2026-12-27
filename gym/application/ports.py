from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol

from ..domain.workout import Entry, Exercise, Operation, Rename, Revision
from .commands import InterpretContext, Interpretation
from .routing import Classification, MessageIntent, RouteContext
from .state import ChatState

MAX_VOICE_BYTES = 8 * 1024 * 1024
MAX_VOICE_SECONDS = 90

StreamCallback = Callable[[str], Awaitable[None]]


class ServiceError(Exception):
    """An external service failed; the user can simply try again."""


class InterpreterError(ServiceError):
    pass


class CoachError(ServiceError):
    pass


class SpeechError(ServiceError):
    pass


class RouterError(ServiceError):
    pass


class ProgramError(ServiceError):
    pass


class HypeError(ServiceError):
    pass


@dataclass
class CoachMemory:
    profile: dict[str, Any] = field(default_factory=dict)
    turns: list[dict[str, str]] = field(default_factory=list)
    profile_undo: list[dict[str, Any]] = field(default_factory=list)  # ProfileRevision, oldest first


@dataclass(frozen=True)
class HistoryQuery:
    start: date
    end: date
    exercise: str | None = None
    offset: int = 0


HistorySearch = Callable[[HistoryQuery], Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class CoachContext:
    today: date
    profile: dict[str, Any]
    conversation: list[dict[str, str]]
    history: list[dict[str, Any]]
    history_scope: dict[str, Any]
    metrics: dict[str, Any]
    program: dict[str, Any] | None = None  # the latest ready /program, or None


@dataclass(frozen=True)
class CoachReply:
    answer: str
    profile_updates: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()  # free facts to add to the profile notes


@dataclass(frozen=True)
class Program:
    id: int
    status: str  # pending, ready or failed
    goal: str
    days_per_week: int | None  # what the user asked for; None lets the coach choose
    text: str | None
    created_at: datetime
    finished_at: datetime | None = None


@dataclass(frozen=True)
class ProgramContext:
    """Everything the program writer sees. It carries no name, username or Telegram ID."""

    today: date
    goal: str
    days_per_week: int | None
    profile: dict[str, Any]
    metrics: dict[str, Any]
    workouts: list[dict[str, Any]]
    workouts_scope: dict[str, Any]
    previous_program: str | None


@dataclass(frozen=True)
class HypeContext:
    """One training day for the share picture phrase. No name, username or Telegram ID."""

    date: date
    weekday: str
    training_number: int                # this day is the N-th training day in the journal
    totals: dict[str, int]
    records: list[dict[str, Any]]
    exercises: list[dict[str, Any]]     # name and working sets of each exercise


class JournalRepository(Protocol):
    async def exercises(self, user_id: int) -> list[tuple[Exercise, date | None]]:
        """Every exercise with its latest active date, most recent first."""

    async def exercise(self, user_id: int, exercise_id: int) -> Exercise | None: ...

    async def create_exercise(self, user_id: int, name: str) -> Exercise: ...

    async def find_exercise(self, user_id: int, name: str) -> Exercise | None:
        """Any exercise named like ``name`` up to case and «ё», hidden ones included."""

    async def rename_exercise(self, user_id: int, exercise_id: int, name: str) -> None: ...

    async def entries_of(self, user_id: int, exercise_id: int) -> list[Entry]:
        """Every entry of one exercise, deleted tombstones included, oldest first."""

    async def move_entries(self, user_id: int, entry_ids: list[int], exercise_id: int) -> None:
        """Attach the given entries to another exercise without changing their content."""

    async def entry(self, user_id: int, exercise_id: int, day: date) -> Entry | None:
        """The entry for one exercise and date, including a deleted tombstone."""

    async def entry_by_id(self, user_id: int, entry_id: int) -> Entry | None: ...

    async def previous_entry(self, user_id: int, exercise_id: int, before: date) -> Entry | None:
        """The latest active entry with sets strictly before ``before``."""

    async def day_entries(self, user_id: int, day: date) -> list[Entry]: ...

    async def entries_on(self, user_id: int, days: list[date]) -> list[Entry]:
        """Active entries on the given dates: newest date first, then in recorded order."""

    async def training_days(self, user_id: int, *, limit: int, offset: int = 0) -> list[date]:
        """Dates with at least one active entry, newest first."""

    async def adjacent_days(self, user_id: int, day: date) -> tuple[date | None, date | None]:
        """The closest training dates before and after ``day``."""

    async def history(
        self,
        user_id: int,
        exercise_id: int | None = None,
        *,
        limit: int,
        offset: int = 0,
        until: date | None = None,
    ) -> list[Entry]:
        """Active entries, newest first."""

    async def journal_span(self, user_id: int, until: date) -> tuple[date | None, int]:
        """Earliest active training date and count of distinct active training days <= ``until``."""

    async def save(
        self, user_id: int, entry: Entry, operation: Operation, before: dict[str, Any] | None
    ) -> int:
        """Persist the entry with a new revision; returns the revision id."""

    async def revision(self, user_id: int, revision_id: int) -> Revision | None: ...

    async def recent_revisions(self, user_id: int, limit: int) -> list[Revision]:
        """Newest revisions that are neither undone nor undo operations."""

    async def recent_revisions_with_entries(
        self, user_id: int, limit: int
    ) -> list[tuple[Revision, Entry]]:
        """Newest undo-candidate revisions paired with their current entries."""

    async def mark_undone(self, revision_id: int) -> None: ...

    async def last_revision_id(self, user_id: int) -> int:
        """The newest revision id of the user, 0 if there is none."""

    async def changed_since(self, user_id: int, revision_id: int) -> bool:
        """Whether an active, undoable revision is newer than ``revision_id``."""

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
    ) -> int: ...

    async def latest_rename(self, user_id: int) -> Rename | None:
        """The newest rename that is not undone."""

    async def rename(self, user_id: int, rename_id: int) -> Rename | None: ...

    async def mark_rename_undone(self, rename_id: int) -> None: ...

    async def search(
        self, user_id: int, query: HistoryQuery, limit: int
    ) -> list[Entry]:
        """Active entries in a date range, oldest first, for read-only analysis."""


class ChatStateRepository(Protocol):
    async def get(self, user_id: int) -> ChatState: ...

    async def save(self, user_id: int, state: ChatState) -> None: ...


class CoachMemoryRepository(Protocol):
    async def get(self, user_id: int) -> CoachMemory: ...

    async def save(self, user_id: int, memory: CoachMemory) -> None: ...


class EventLog(Protocol):
    async def add(self, user_id: int, kind: str, properties: dict[str, Any]) -> None: ...


class UpdateLog(Protocol):
    """Telegram updates already handled, so a redelivered one is not applied twice."""

    async def get(self, update_id: int, user_id: int) -> dict[str, Any] | None: ...

    async def put(self, update_id: int, user_id: int, result: dict[str, Any]) -> None: ...

    async def cleanup_updates(self, before: datetime) -> int:
        """Delete processed updates created before ``before``; returns the number deleted."""


class AccessRepository(Protocol):
    async def contains(self, user_id: int) -> bool: ...

    async def add(self, user_id: int, added_by: int) -> bool: ...

    async def remove(self, user_id: int) -> bool: ...

    async def all(self) -> list[int]: ...


class ProgramRepository(Protocol):
    async def latest(self, user_id: int, status: str | None = None) -> Program | None:
        """The newest program, optionally only with the given status."""

    async def get(self, user_id: int, program_id: int) -> Program | None: ...

    async def create(
        self, user_id: int, goal: str, days_per_week: int | None, model: str, now: datetime
    ) -> Program: ...

    async def finish(self, program_id: int, status: str, text: str | None) -> bool:
        """Close a pending program; returns True if it was still pending."""

    async def fail_pending(self) -> None:
        """Mark every unfinished generation failed, as after a restart."""


class UnitOfWork(Protocol):
    """One database transaction. Commits on a clean exit, rolls back on an error."""

    journal: JournalRepository
    chat: ChatStateRepository
    coach: CoachMemoryRepository
    events: EventLog
    updates: UpdateLog
    access: AccessRepository
    programs: ProgramRepository

    async def lock_user(self, user_id: int) -> None:
        """Serialize every write of one user; creates the user on first contact."""

    def savepoint(self) -> AbstractAsyncContextManager[None]:
        """Writes inside are undone if the block raises; the transaction goes on."""

    async def __aenter__(self) -> "UnitOfWork": ...

    async def __aexit__(self, *exc: object) -> None: ...


class UnitOfWorkFactory(Protocol):
    def __call__(self, *, read_only: bool = False) -> UnitOfWork: ...


class Interpreter(Protocol):
    async def interpret(
        self,
        text: str,
        context: InterpretContext,
        *,
        intent: MessageIntent | None = None,
    ) -> Interpretation: ...


class MessageClassifier(Protocol):
    async def classify(self, text: str, context: RouteContext) -> Classification: ...


class Coach(Protocol):
    async def reply(
        self,
        text: str,
        context: CoachContext,
        search: HistorySearch,
        *,
        intent: MessageIntent | None = None,
        on_chunk: StreamCallback | None = None,
    ) -> CoachReply: ...


class SpeechToText(Protocol):
    async def transcribe(self, audio: bytes) -> str: ...


class ProgramWriter(Protocol):
    model: str

    async def write(self, context: ProgramContext) -> str: ...


class HypeWriter(Protocol):
    async def phrase(self, context: HypeContext) -> str:
        """A short bold caption for the share picture; raises ``HypeError``."""
