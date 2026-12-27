from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from .ports import StreamCallback
from .routing import Certainty, Classification, MessageIntent
from .state import ChatState
from .telemetry import RequestTrace
from .views import CancelPending, Outcome, Undo, UserAction, View

EarlyViewCallback = Callable[[View, bool], Awaitable[None]]

JOURNAL_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.JOURNAL_ADD,
    MessageIntent.JOURNAL_SESSION_NOTE,
    MessageIntent.JOURNAL_UPDATE,
    MessageIntent.JOURNAL_DELETE,
    MessageIntent.JOURNAL_REPEAT,
    MessageIntent.JOURNAL_SHOW_EXERCISE,
    MessageIntent.JOURNAL_SHOW_DAY,
    MessageIntent.JOURNAL_RENAME,
})

COACH_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.COACH_PROGRESS,
    MessageIntent.COACH_PROGRAM,
    MessageIntent.COACH_TECHNIQUE,
    MessageIntent.COACH_NUTRITION,
    MessageIntent.COACH_RECOVERY,
    MessageIntent.COACH_GENERAL,
})

# Facts about the user are read by the interpreter and saved at once, without the coach.
PROFILE_INTENTS: frozenset[MessageIntent] = frozenset({MessageIntent.COACH_PROFILE})

FALLBACK_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.MIXED,
    MessageIntent.UNCLEAR,
})


@dataclass(frozen=True)
class MessageTask:
    """Normalized incoming message passed to an intent handler after deduplication."""

    update_id: int
    user_id: int
    text: str
    today: date
    source: str = "text"
    transcript: str | None = None
    about_me: bool = False  # sent as «/profile <text>»
    on_early_view: EarlyViewCallback | None = field(default=None, compare=False)
    on_coach_chunk: StreamCallback | None = field(default=None, compare=False)
    trace: RequestTrace | None = field(default=None, compare=False)
    state: ChatState | None = field(default=None, compare=False)


class TaskExecutor(Protocol):
    """Application operations invoked by domain intent handlers."""

    async def run_action(self, task: MessageTask, action: UserAction) -> Outcome: ...

    async def run_journal(self, task: MessageTask, intent: MessageIntent) -> Outcome: ...

    async def run_coach(self, task: MessageTask, intent: MessageIntent) -> Outcome: ...

    async def run_fallback(self, task: MessageTask) -> Outcome: ...


class IntentHandler(Protocol):
    """Strategy that handles a message for one or more classified intents."""

    async def handle(self, task: MessageTask, classification: Classification) -> Outcome: ...


class DirectActionHandler:
    """Executes deterministic actions (undo / cancel) without calling the LLM interpreter."""

    def __init__(self, executor: TaskExecutor, action: UserAction):
        self._executor = executor
        self._action = action

    async def handle(self, task: MessageTask, classification: Classification) -> Outcome:
        return await self._executor.run_action(task, self._action)


class JournalCrudHandler:
    """Handles journal and profile intents, passing the classified intent as a hint."""

    def __init__(self, executor: TaskExecutor):
        self._executor = executor

    async def handle(self, task: MessageTask, classification: Classification) -> Outcome:
        return await self._executor.run_journal(task, classification.intent)


class CoachIntentHandler:
    """Routes pure coach intents directly to the coach, skipping the journal interpreter."""

    def __init__(self, executor: TaskExecutor):
        self._executor = executor

    async def handle(self, task: MessageTask, classification: Classification) -> Outcome:
        return await self._executor.run_coach(task, classification.intent)


class FallbackInterpreterHandler:
    """Handles mixed, unclear, or low-confidence messages via the full interpreter pipeline."""

    def __init__(self, executor: TaskExecutor):
        self._executor = executor

    async def handle(self, task: MessageTask, classification: Classification) -> Outcome:
        return await self._executor.run_fallback(task)


class IntentDispatcher:
    """Dispatch table mapping every MessageIntent to an IntentHandler strategy."""

    def __init__(
        self,
        handlers: Mapping[MessageIntent, IntentHandler],
        fallback: IntentHandler,
    ):
        missing = set(MessageIntent) - set(handlers)
        if missing:
            names = ", ".join(sorted(intent.value for intent in missing))
            raise ValueError(f"IntentDispatcher is missing handlers for: {names}")
        self._handlers = dict(handlers)
        self._fallback = fallback

    @property
    def handlers(self) -> Mapping[MessageIntent, IntentHandler]:
        return dict(self._handlers)

    def resolve(self, classification: Classification) -> IntentHandler:
        if classification.certainty is Certainty.LOW:
            return self._fallback
        return self._handlers[classification.actionable]

    async def dispatch(self, task: MessageTask, classification: Classification) -> Outcome:
        handler = self.resolve(classification)
        return await handler.handle(task, classification)


def build_default_dispatcher(
    executor: TaskExecutor,
    *,
    overrides: Mapping[MessageIntent, IntentHandler] | None = None,
) -> IntentDispatcher:
    """Build the default dispatch table covering all MessageIntent values."""
    journal = JournalCrudHandler(executor)
    coach = CoachIntentHandler(executor)
    fallback = FallbackInterpreterHandler(executor)

    table: dict[MessageIntent, IntentHandler] = {
        **{intent: journal for intent in JOURNAL_INTENTS},
        **{intent: journal for intent in PROFILE_INTENTS},
        **{intent: coach for intent in COACH_INTENTS},
        **{intent: fallback for intent in FALLBACK_INTENTS},
        MessageIntent.JOURNAL_UNDO: DirectActionHandler(executor, Undo()),
        MessageIntent.CANCEL: DirectActionHandler(executor, CancelPending()),
    }
    if overrides:
        table.update(overrides)
    return IntentDispatcher(table, fallback=fallback)
