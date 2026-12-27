import itertools
import secrets
import subprocess
from collections.abc import Callable
from datetime import date
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.application.chat import ChatService
from gym.application.coach import CoachService
from gym.application.commands import (
    Action,
    Interpretation,
    InterpretContext,
    Operation,
    SetSpec,
)
from gym.application.journal import JournalService
from gym.application.ports import (
    CoachContext,
    CoachReply,
    HistorySearch,
    HypeContext,
    ProgramContext,
)
from gym.application.program import ProgramService
from gym.application.share import ShareService
from gym.application.routing import Certainty, Classification, MessageIntent, RouteContext
from gym.config import database_url
from gym.domain.workout import LoadKind
from gym.infrastructure.db.tables import EventRow
from gym.infrastructure.db.uow import SqlUnitOfWorkFactory

D1, D2, D3 = date(2026, 3, 10), date(2026, 3, 11), date(2026, 3, 12)


def s(kg=None, reps=None, load=None, position=None, rir=None, note=None, is_warmup=None) -> SetSpec:
    """A set as the model would return it; a bare weight defaults to total kg."""
    if load is None and kg is not None:
        load = "kg"
    return SetSpec(
        position=position, kg=kg, reps=reps, load=LoadKind(load) if load else None,
        rir=rir, note=note, is_warmup=is_warmup,
    )


def op(action: str, exercise: str | None = None, *sets: SetSpec, day: date | None = None,
       note: str | None = None, plan: str | None = None) -> Operation:
    return Operation(Action(action), exercise, day, tuple(sets), note, plan)


def said(*operations: Operation, coach=False, question=None, options=()) -> Interpretation:
    return Interpretation(tuple(operations), coach, question, tuple(options))


class FakeClassifier:
    """Classifications queued in order; falls back to low-certainty UNCLEAR by default."""

    def __init__(self):
        self.results: list[Classification | Exception] = []
        self.calls: list[tuple[str, RouteContext]] = []

    async def classify(self, text: str, context: RouteContext) -> Classification:
        self.calls.append((text, context))
        if not self.results:
            return Classification(MessageIntent.UNCLEAR, Certainty.LOW, 0.0)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeInterpreter:
    """Answers queued in order; an unexpected model call fails the test."""

    def __init__(self):
        self.answers: list[Interpretation | Exception | Callable] = []
        self.calls: list[tuple[str, InterpretContext]] = []

    async def interpret(self, text: str, context: InterpretContext) -> Interpretation:
        self.calls.append((text, context))
        assert self.answers, f"unexpected model call for {text!r}"
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer(text, context) if callable(answer) else answer


class FakeCoach:
    def __init__(self):
        self.replies: list[CoachReply | Exception] = []
        self.calls: list[tuple[str, CoachContext, HistorySearch]] = []

    async def reply(self, text: str, context: CoachContext, search: HistorySearch) -> CoachReply:
        self.calls.append((text, context, search))
        assert self.replies, f"unexpected coach call for {text!r}"
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeWriter:
    """Program texts queued in order; an unexpected generation fails the test."""

    model = "test/program"

    def __init__(self):
        self.texts: list[str | Exception] = []
        self.calls: list[ProgramContext] = []

    async def write(self, context: ProgramContext) -> str:
        self.calls.append(context)
        assert self.texts, "unexpected program generation"
        text = self.texts.pop(0)
        if isinstance(text, Exception):
            raise text
        return text


class FakeHype:
    """Share picture phrases queued in order; an unexpected call fails the test."""

    def __init__(self):
        self.phrases: list[str | Exception] = []
        self.calls: list[HypeContext] = []

    async def phrase(self, context: HypeContext) -> str:
        self.calls.append(context)
        assert self.phrases, "unexpected share phrase"
        phrase = self.phrases.pop(0)
        if isinstance(phrase, Exception):
            raise phrase
        return phrase


@pytest.fixture
async def uow():
    engine = create_async_engine(database_url())
    try:
        yield SqlUnitOfWorkFactory(async_sessionmaker(engine, expire_on_commit=False))
    finally:
        await engine.dispose()


def new_owner() -> int:
    return 10**12 + secrets.randbelow(10**13)


class Harness:
    """The application with fake models over the real database."""

    def __init__(self, uow: SqlUnitOfWorkFactory):
        self.uow = uow
        self.classifier = FakeClassifier()
        self.interpreter = FakeInterpreter()
        self.coach = FakeCoach()
        self.chat = ChatService(
            uow,
            self.interpreter,
            JournalService(),
            CoachService(uow, self.coach, ZoneInfo("Europe/Moscow")),
            self.classifier,
        )
        self.writer = FakeWriter()
        self.programs = ProgramService(uow, self.writer)
        self.hype = FakeHype()
        self.shares = ShareService(uow, self.hype)
        self.owner = new_owner()
        self.ids = itertools.count(secrets.randbelow(10**15))
        self.today = D1

    async def say(self, text: str, *answers, day: date | None = None, uid: int | None = None,
                  source: str = "text", transcript: str | None = None):
        self.interpreter.answers.extend(answers)
        return await self.chat.handle_text(
            next(self.ids) if uid is None else uid, self.owner, text, day or self.today,
            source=source, transcript=transcript,
        )

    async def press(self, action, day: date | None = None, uid: int | None = None):
        return await self.chat.handle_action(
            next(self.ids) if uid is None else uid, self.owner, action, day or self.today
        )

    async def entries(self, owner: int | None = None):
        async with self.uow(read_only=True) as unit:
            return await unit.journal.history(owner or self.owner, limit=1000)

    async def exercises(self):
        async with self.uow(read_only=True) as unit:
            return {e.name: e for e, _ in await unit.journal.exercises(self.owner)}

    async def events(self, kind: str | None = None):
        async with self.uow(read_only=True) as unit:
            query = select(EventRow).where(EventRow.user_id == self.owner).order_by(EventRow.id)
            rows = list(await unit.session.scalars(query))
        return [(r.event_type, r.properties) for r in rows if kind in (None, r.event_type)]


@pytest.fixture
async def bot(uow):
    return Harness(uow)


@pytest.fixture(scope="session")
def ogg() -> bytes:
    """A tenth of a second of mono silence encoded like a Telegram voice note."""
    return subprocess.check_output(
        ["ffmpeg", "-v", "error", "-filter_threads", "1", "-f", "s16le", "-ar", "16000",
         "-ac", "1", "-i", "pipe:0", "-threads", "1", "-c:a", "libopus", "-f", "ogg", "pipe:1"],
        input=bytes(3200),
        timeout=30,
    )
