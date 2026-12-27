import logging
from contextlib import asynccontextmanager
from datetime import date, timezone

import pytest

from gym.application.chat import ChatService
from gym.application.coach import CoachService
from gym.application.commands import Action, Interpretation, Operation, SetSpec
from gym.application.dispatch import (
    COACH_INTENTS,
    FALLBACK_INTENTS,
    JOURNAL_INTENTS,
    PROFILE_INTENTS,
    CoachIntentHandler,
    DirectActionHandler,
    FallbackInterpreterHandler,
    IntentDispatcher,
    JournalCrudHandler,
    MessageTask,
    build_default_dispatcher,
)
from gym.application.journal import JournalService
from gym.application.ports import CoachMemory, CoachReply, RouterError
from gym.application.routing import Certainty, Classification, MessageIntent, RouteContext
from gym.application.state import ChatState, Pending
from gym.application.views import CancelPending, CardView, MessageView, Outcome, Undo, UserAction


class FakeExecutor:
    def __init__(self) -> None:
        self.calls: list[tuple[str, MessageTask, object]] = []

    async def run_action(self, task: MessageTask, action: UserAction) -> Outcome:
        self.calls.append(("action", task, action))
        return Outcome((MessageView(f"action:{type(action).__name__}"),))

    async def run_journal(self, task: MessageTask, intent: MessageIntent) -> Outcome:
        self.calls.append(("journal", task, intent))
        return Outcome((MessageView(f"journal:{intent.value}"),), saved=True)

    async def run_coach(self, task: MessageTask, intent: MessageIntent) -> Outcome:
        self.calls.append(("coach", task, intent))
        return Outcome((MessageView(f"coach:{intent.value}"),))

    async def run_fallback(self, task: MessageTask) -> Outcome:
        self.calls.append(("fallback", task, None))
        return Outcome((MessageView("fallback"),))


def _task(text: str = "жим 60 на 10") -> MessageTask:
    return MessageTask(
        update_id=101,
        user_id=42,
        text=text,
        today=date(2026, 12, 13),
    )


def _classified(
    intent: MessageIntent,
    certainty: Certainty = Certainty.HIGH,
    confidence: float = 0.95,
) -> Classification:
    return Classification(intent=intent, certainty=certainty, confidence=confidence)


def test_default_dispatcher_covers_every_intent():
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)
    assert set(dispatcher.handlers) == set(MessageIntent)


def test_dispatcher_rejects_incomplete_mapping():
    executor = FakeExecutor()
    fallback = FallbackInterpreterHandler(executor)
    partial = {MessageIntent.JOURNAL_ADD: JournalCrudHandler(executor)}
    with pytest.raises(ValueError, match="missing handlers"):
        IntentDispatcher(partial, fallback=fallback)


@pytest.mark.parametrize("intent", sorted(JOURNAL_INTENTS | PROFILE_INTENTS, key=lambda i: i.value))
async def test_journal_intents_dispatch_to_journal_handler(intent: MessageIntent):
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)
    task = _task()

    outcome = await dispatcher.dispatch(task, _classified(intent))

    assert outcome.saved is True
    assert executor.calls == [("journal", task, intent)]
    assert isinstance(dispatcher.resolve(_classified(intent)), JournalCrudHandler)


@pytest.mark.parametrize("intent", sorted(COACH_INTENTS, key=lambda i: i.value))
async def test_coach_intents_dispatch_to_coach_handler(intent: MessageIntent):
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)
    task = _task("вопрос тренеру")

    outcome = await dispatcher.dispatch(task, _classified(intent))

    assert outcome.saved is False
    assert executor.calls == [("coach", task, intent)]
    assert isinstance(dispatcher.resolve(_classified(intent)), CoachIntentHandler)


async def test_direct_action_intents_bypass_interpreter():
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)

    undo_task = _task("отмени")
    await dispatcher.dispatch(undo_task, _classified(MessageIntent.JOURNAL_UNDO))
    cancel_task = _task("не надо")
    await dispatcher.dispatch(cancel_task, _classified(MessageIntent.CANCEL))

    assert executor.calls == [
        ("action", undo_task, Undo()),
        ("action", cancel_task, CancelPending()),
    ]
    assert isinstance(
        dispatcher.resolve(_classified(MessageIntent.JOURNAL_UNDO)), DirectActionHandler
    )
    assert isinstance(
        dispatcher.resolve(_classified(MessageIntent.CANCEL)), DirectActionHandler
    )


@pytest.mark.parametrize("intent", sorted(FALLBACK_INTENTS, key=lambda i: i.value))
async def test_mixed_and_unclear_dispatch_to_fallback(intent: MessageIntent):
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)
    task = _task("жим 60 на 10, пора повышать?")

    await dispatcher.dispatch(task, _classified(intent))

    assert executor.calls == [("fallback", task, None)]


@pytest.mark.parametrize(
    "intent",
    [
        MessageIntent.JOURNAL_ADD,
        MessageIntent.JOURNAL_UNDO,
        MessageIntent.CANCEL,
        MessageIntent.COACH_NUTRITION,
        MessageIntent.COACH_PROGRAM,
    ],
)
async def test_low_certainty_always_falls_back(intent: MessageIntent):
    executor = FakeExecutor()
    dispatcher = build_default_dispatcher(executor)
    task = _task("непонятное сообщение")

    await dispatcher.dispatch(task, _classified(intent, Certainty.LOW, confidence=0.52))

    assert executor.calls == [("fallback", task, None)]


async def test_single_intent_can_be_overridden_with_custom_handler():
    executor = FakeExecutor()
    custom_calls: list[tuple[MessageTask, Classification]] = []

    class ProgramHandler:
        async def handle(self, task: MessageTask, classification: Classification) -> Outcome:
            custom_calls.append((task, classification))
            return Outcome((MessageView("custom:program"),))

    dispatcher = build_default_dispatcher(
        executor,
        overrides={MessageIntent.COACH_PROGRAM: ProgramHandler()},
    )
    task = _task("составь программу на 3 дня")
    classification = _classified(MessageIntent.COACH_PROGRAM)

    outcome = await dispatcher.dispatch(task, classification)

    assert outcome == Outcome((MessageView("custom:program"),))
    assert custom_calls == [(task, classification)]
    assert executor.calls == []

    # Low certainty still falls back even when the intent is overridden.
    await dispatcher.dispatch(task, _classified(MessageIntent.COACH_PROGRAM, Certainty.LOW, 0.4))
    assert executor.calls == [("fallback", task, None)]


# --- Active ChatService + IntentDispatcher integration tests ---


class _MemoryJournalRepo:
    async def exercises(self, user_id):
        return []

    async def day_entries(self, user_id, day):
        return []

    async def training_days(self, user_id, *, limit, offset=0):
        return []

    async def adjacent_days(self, user_id, day):
        return None, None

    async def history(self, user_id, exercise_id=None, *, limit, offset=0, until=None):
        return []

    async def recent_revisions_with_entries(self, user_id, limit):
        return []

    async def latest_rename(self, user_id):
        return None


class _MemoryChatRepo:
    def __init__(self, initial: ChatState | None = None) -> None:
        self.states: dict[int, ChatState] = {42: initial} if initial else {}

    async def get(self, user_id: int) -> ChatState:
        return self.states.get(user_id, ChatState())

    async def save(self, user_id: int, state: ChatState) -> None:
        self.states[user_id] = state


class _MemoryCoachRepo:
    def __init__(self) -> None:
        self.memories: dict[int, CoachMemory] = {}

    async def get(self, user_id: int) -> CoachMemory:
        return self.memories.get(user_id, CoachMemory())

    async def save(self, user_id: int, memory: CoachMemory) -> None:
        self.memories[user_id] = memory


class _MemoryEventLog:
    def __init__(self) -> None:
        self.events: list[tuple[int, str, dict]] = []

    async def add(self, user_id: int, kind: str, properties: dict) -> None:
        self.events.append((user_id, kind, properties))


class _MemoryUpdateLog:
    def __init__(self) -> None:
        self.records: dict[tuple[int, int], dict] = {}

    async def get(self, update_id: int, user_id: int) -> dict | None:
        return self.records.get((update_id, user_id))

    async def put(self, update_id: int, user_id: int, result: dict) -> None:
        self.records[(update_id, user_id)] = dict(result)


class _NoPrograms:
    async def latest(self, user_id: int, status: str | None = None) -> None:
        return None


class _MemoryUoW:
    def __init__(self, journal, chat, coach, events, updates):
        self.journal, self.chat, self.coach = journal, chat, coach
        self.events, self.updates = events, updates
        self.programs = _NoPrograms()

    async def lock_user(self, user_id: int) -> None:
        return None

    @asynccontextmanager
    async def savepoint(self):
        yield

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None


def _memory_chat_service(interpreter, coach_reply, classifier, initial_state: ChatState | None = None):
    journal_repo = _MemoryJournalRepo()
    chat_repo = _MemoryChatRepo(initial_state)
    coach_repo = _MemoryCoachRepo()
    events = _MemoryEventLog()
    updates = _MemoryUpdateLog()

    def uow_factory(*, read_only: bool = False):
        return _MemoryUoW(journal_repo, chat_repo, coach_repo, events, updates)

    class _StubCoach:
        async def reply(self, text, context, search):
            return CoachReply(answer=coach_reply)

    return ChatService(
        uow_factory,
        interpreter,
        JournalService(),
        CoachService(uow_factory, _StubCoach(), timezone.utc),
        classifier,
    )


async def test_coach_intent_skips_interpreter_and_dedupes_replay(caplog):
    class _ForbiddenInterpreter:
        async def interpret(self, text, context):
            raise AssertionError("interpreter must not be called for pure coach intent")

    class _StubClassifier:
        def __init__(self) -> None:
            self.calls: list[tuple[str, RouteContext]] = []

        async def classify(self, text: str, context: RouteContext) -> Classification:
            self.calls.append((text, context))
            return _classified(MessageIntent.COACH_NUTRITION, Certainty.HIGH, 0.97)

    classifier = _StubClassifier()
    chat = _memory_chat_service(_ForbiddenInterpreter(), "Ешь 1.6-2 г белка на кг.", classifier)
    today = date(2026, 12, 13)

    with caplog.at_level(logging.INFO, logger="gym.application.chat"):
        first = await chat.handle_text(701, 42, "сколько белка мне есть?", today)
        second = await chat.handle_text(701, 42, "сколько белка мне есть?", today)

    assert first == Outcome((MessageView("Ешь 1.6-2 г белка на кг."),))
    assert second == first
    assert len(classifier.calls) == 1
    assert any(
        "classified update_id=701 source=text intent=coach_nutrition" in r.message
        for r in caplog.records
    )


async def test_direct_undo_and_cancel_skip_interpreter():
    class _ForbiddenInterpreter:
        async def interpret(self, text, context):
            raise AssertionError("interpreter must not be called for direct actions")

    class _QueueClassifier:
        def __init__(self, items: list[Classification]) -> None:
            self.items = items

        async def classify(self, text: str, context: RouteContext) -> Classification:
            return self.items.pop(0)

    today = date(2026, 12, 13)
    pending_state = ChatState(
        pending=Pending(
            id="p1", messages=["60 на"], question="Сколько повторов?", options=[], created_on=today
        )
    )
    classifier = _QueueClassifier([
        _classified(MessageIntent.CANCEL, Certainty.HIGH, 0.96),
        _classified(MessageIntent.JOURNAL_UNDO, Certainty.HIGH, 0.98),
    ])
    chat = _memory_chat_service(_ForbiddenInterpreter(), "unused", classifier, pending_state)

    # Non-CANCEL_WORDS phrasing cancelled via Jev without calling interpreter.
    cancelled = await chat.handle_text(710, 42, "стоп, не записывай", today)
    assert isinstance(cancelled.views[0], CardView)
    assert cancelled.views[0].notices == ("Ввод отменён.",)

    # Undo routed directly via Jev without calling interpreter.
    undone = await chat.handle_text(711, 42, "отмени последнее", today)
    assert isinstance(undone.views[0], CardView)
    assert undone.views[0].warning == "Отменять нечего."


async def test_classifier_error_falls_back_to_interpreter(caplog):
    class _RecordingInterpreter:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def interpret(self, text, context):
            self.calls.append(text)
            return Interpretation(coach=True)

    class _FailingClassifier:
        async def classify(self, text: str, context: RouteContext) -> Classification:
            raise RouterError("gateway timeout")

    interpreter = _RecordingInterpreter()
    chat = _memory_chat_service(interpreter, "Всё норм!", _FailingClassifier())
    today = date(2026, 12, 13)

    with caplog.at_level(logging.INFO, logger="gym.application.chat"):
        outcome = await chat.handle_text(702, 42, "привет!", today)

    assert outcome == Outcome((MessageView("Всё норм!"),))
    assert interpreter.calls == ["привет!"]
    assert any(
        "classify_failed update_id=702 source=text error=RouterError" in r.message
        for r in caplog.records
    )


async def test_journal_intent_invokes_interpreter():
    class _RecordingInterpreter:
        def __init__(self) -> None:
            self.calls: list[tuple[str, MessageIntent | None]] = []

        async def interpret(self, text, context, *, intent=None):
            self.calls.append((text, intent))
            return Interpretation(
                operations=(Operation(Action.DAY, date=date(2026, 12, 8)),)
            )

    class _JournalClassifier:
        async def classify(self, text: str, context: RouteContext) -> Classification:
            return _classified(MessageIntent.JOURNAL_SHOW_DAY, Certainty.HIGH, 0.95)

    interpreter = _RecordingInterpreter()
    chat = _memory_chat_service(interpreter, "unused", _JournalClassifier())

    # Deterministic phrasing resolves post-Jev in 0 interpreter calls.
    fast_outcome = await chat.handle_text(
        703, 42, "покажи сегодняшнюю тренировку", date(2026, 12, 13)
    )
    assert interpreter.calls == []
    assert isinstance(fast_outcome.views[0], CardView)
    assert fast_outcome.views[0].date == date(2026, 12, 13)

    # Relative weekday phrasing requires the LLM interpreter and receives the intent hint.
    llm_outcome = await chat.handle_text(
        704, 42, "тренировка в прошлый вторник", date(2026, 12, 13)
    )
    assert interpreter.calls == [
        ("тренировка в прошлый вторник", MessageIntent.JOURNAL_SHOW_DAY)
    ]
    assert isinstance(llm_outcome.views[0], CardView)
    assert llm_outcome.views[0].date == date(2026, 12, 8)
