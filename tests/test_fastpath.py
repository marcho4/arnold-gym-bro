import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
import logging

import pytest

from gym.application.access import AccessService
from gym.application.chat import ChatService
from gym.application.coach import DETAIL_LIMIT, HISTORY_LIMIT, CoachService, data_profile_for
from gym.application.commands import Action, Interpretation, Operation, SetSpec
from gym.application.fastpath import (
    DirectAction,
    FastInterpretation,
    match_post_jev,
    match_pre_jev,
)
from gym.application.journal import JournalService
from gym.application.ports import CoachMemory, CoachReply, Program
from gym.application.routing import Certainty, Classification, MessageIntent, RouteContext
from gym.application.state import ChatState, Focus, Pending
from gym.application.telemetry import RequestTrace
from gym.application.views import CardView, MessageView, Outcome, Undo
from gym.domain.workout import Entry, Exercise, LoadKind, Operation as Op, Revision, WorkoutSet

TODAY = date(2026, 12, 13)
YESTERDAY = date(2026, 12, 12)
TWO_DAYS_AGO = date(2026, 12, 11)
OLDER_DAY = date(2026, 12, 8)


# --- Pre-Jev deterministic fast-path tests ---


@pytest.mark.parametrize("phrase", [
    "отмени",
    "Отменить!",
    "откати",
    "откат",
    "верни как было.",
    "  Верни   как было  ",
])
def test_pre_jev_matches_exact_undo_words(phrase: str):
    match = match_pre_jev(
        phrase,
        has_pending=False,
        coach_spoke_last=False,
        has_focus=False,
        focus_date=None,
        focus_is_kg=False,
        today=TODAY,
    )
    assert match == DirectAction(Undo())


@pytest.mark.parametrize("phrase,has_pending", [
    ("отмени последнее", False),
    ("отменить?", False),
    ("отмени", True),
    ("отмени второй подход", False),
])
def test_pre_jev_rejects_non_exact_or_pending_undo(phrase: str, has_pending: bool):
    match = match_pre_jev(
        phrase,
        has_pending=has_pending,
        coach_spoke_last=False,
        has_focus=True,
        focus_date=TODAY,
        focus_is_kg=True,
        today=TODAY,
    )
    assert match is None


@pytest.mark.parametrize("phrase", [
    "как в прошлый раз",
    "Как прошлый раз!",
    "то же самое.",
])
def test_pre_jev_matches_repeat_phrases_when_focused_today(phrase: str):
    match = match_pre_jev(
        phrase,
        has_pending=False,
        coach_spoke_last=False,
        has_focus=True,
        focus_date=TODAY,
        focus_is_kg=False,
        today=TODAY,
    )
    assert match == FastInterpretation(Interpretation(operations=(Operation(Action.REPEAT),)))


@pytest.mark.parametrize("kwargs,phrase", [
    (dict(has_focus=False, focus_date=None, coach_spoke_last=False, has_pending=False), "как в прошлый раз"),
    (dict(has_focus=True, focus_date=YESTERDAY, coach_spoke_last=False, has_pending=False), "как в прошлый раз"),
    (dict(has_focus=True, focus_date=TODAY, coach_spoke_last=True, has_pending=False), "как в прошлый раз"),
    (dict(has_focus=True, focus_date=TODAY, coach_spoke_last=False, has_pending=True), "как в прошлый раз"),
    (dict(has_focus=True, focus_date=TODAY, coach_spoke_last=False, has_pending=False), "как в прошлый раз?"),
    (dict(has_focus=True, focus_date=TODAY, coach_spoke_last=False, has_pending=False), "как в прошлый раз но в последнем 9"),
])
def test_pre_jev_repeat_guards(kwargs: dict, phrase: str):
    assert match_pre_jev(phrase, focus_is_kg=True, today=TODAY, **kwargs) is None


@pytest.mark.parametrize("phrase,expected", [
    ("70 на 8", [(70, 8)]),
    ("ещё 70 на 8", [(70, 8)]),
    ("Еще 70 на 8!", [(70, 8)]),
    ("72,5 на 10", [(72.5, 10)]),
    ("72.5 на 10", [(72.5, 10)]),
    ("60x12, 70x10", [(60, 12), (70, 10)]),
    ("60х12, 70×10", [(60, 12), (70, 10)]),
    ("60 кг на 12, 70 на 10", [(60, 12), (70, 10)]),
    ("60кг на 12; 72,5 кг на 8", [(60, 12), (72.5, 8)]),
    ("60 на 12, 10, 8", [(60, 12), (60, 10), (60, 8)]),
    ("60 на 12, 10, 70 на 8, 6", [(60, 12), (60, 10), (70, 8), (70, 6)]),
    ("60 на 12 и 70 на 10", [(60, 12), (70, 10)]),
    ("3 кг x 15", [(3, 15)]),
])
def test_pre_jev_matches_pure_numeric_sets(phrase: str, expected: list[tuple[int | float, int]]):
    match = match_pre_jev(
        phrase,
        has_pending=False,
        coach_spoke_last=False,
        has_focus=True,
        focus_date=TODAY,
        focus_is_kg=True,
        today=TODAY,
    )
    assert isinstance(match, FastInterpretation)
    (op,) = match.interpretation.operations
    assert op.action is Action.ADD and op.exercise is None and op.date is None
    assert [(item.kg, item.reps, item.load) for item in op.sets] == [
        (kg, reps, LoadKind.KG) for kg, reps in expected
    ]


@pytest.mark.parametrize("phrase", [
    "70 на 8?",
    "70 на 8 тяжело",
    "разминка 40 на 12",
    "40 на 12 разминка",
    "70 на 8 rir 2",
    "70 на 8 рир 2",
    "по 20 на 12",
    "20 на руку на 12",
    "вчера 70 на 8",
    "во втором 70 на 8",
    "жим 70 на 8",
    "70 на 8, пора повышать?",
    "0 на 10",
    "1001 на 5",
    "70 на 0",
    "70 на 201",
    "60 на 12, 70",
    "3x10",
    "5×5",
    "3 на 10",
    "4 на 12",
    "5 на 5",
    "70 на 8...",
    ", ".join(["60 на 10"] * 13),
])
def test_pre_jev_numeric_guards_reject_ambiguous_or_annotated_input(phrase: str):
    assert match_pre_jev(
        phrase,
        has_pending=False,
        coach_spoke_last=False,
        has_focus=True,
        focus_date=TODAY,
        focus_is_kg=True,
        today=TODAY,
    ) is None


@pytest.mark.parametrize("kwargs", [
    dict(focus_is_kg=False, has_focus=True, coach_spoke_last=False, has_pending=False),
    dict(focus_is_kg=True, has_focus=False, coach_spoke_last=False, has_pending=False),
    dict(focus_is_kg=True, has_focus=True, coach_spoke_last=True, has_pending=False),
    dict(focus_is_kg=True, has_focus=True, coach_spoke_last=False, has_pending=True),
])
def test_pre_jev_numeric_requires_kg_focus_and_clean_state(kwargs: dict):
    assert match_pre_jev("70 на 8", focus_date=TODAY, today=TODAY, **kwargs) is None


# --- Post-Jev deterministic fast-path tests ---


@pytest.mark.parametrize("phrase,expected_day", [
    ("сегодня", TODAY),
    ("покажи сегодняшнюю тренировку", TODAY),
    ("что я делал сегодня?", TODAY),
    ("тренировка сегодня", TODAY),
    ("вчера", YESTERDAY),
    ("покажи вчерашнюю тренировку", YESTERDAY),
    ("что я делал вчера", YESTERDAY),
    ("позавчера", TWO_DAYS_AGO),
    ("что я делал позавчера", TWO_DAYS_AGO),
    ("прошлая тренировка", OLDER_DAY),
    ("покажи предыдущую тренировку", OLDER_DAY),
    ("последняя тренировка", TODAY),
    ("покажи последнюю тренировку", TODAY),
])
def test_post_jev_show_day_phrases(phrase: str, expected_day: date):
    result = match_post_jev(
        MessageIntent.JOURNAL_SHOW_DAY,
        phrase,
        today=TODAY,
        training_days=(TODAY, OLDER_DAY),
        exercises=(),
        has_focus=False,
        focus_date=None,
    )
    assert result == Interpretation(operations=(Operation(Action.DAY, date=expected_day),))


def test_post_jev_show_day_falls_back_when_no_matching_history_or_relative_weekday():
    # No strictly earlier day for "прошлая тренировка".
    assert match_post_jev(
        MessageIntent.JOURNAL_SHOW_DAY,
        "прошлая тренировка",
        today=TODAY,
        training_days=(TODAY,),
        exercises=(),
        has_focus=False,
        focus_date=None,
    ) is None
    # Empty training_days for "последняя тренировка".
    assert match_post_jev(
        MessageIntent.JOURNAL_SHOW_DAY,
        "последняя тренировка",
        today=TODAY,
        training_days=(),
        exercises=(),
        has_focus=False,
        focus_date=None,
    ) is None
    # Relative weekday needs LLM.
    assert match_post_jev(
        MessageIntent.JOURNAL_SHOW_DAY,
        "тренировка в прошлый вторник",
        today=TODAY,
        training_days=(TODAY, OLDER_DAY),
        exercises=(),
        has_focus=False,
        focus_date=None,
    ) is None


def test_post_jev_show_exercise_exact_match_and_ambiguity_fallback():
    exercises = (
        Exercise(1, "Жим лёжа"),
        Exercise(2, "Жим гантелей"),
        Exercise(3, "Тяга верхнего блока"),
    )
    for phrase, expected in [
        ("Жим лёжа", "Жим лёжа"),
        ("покажи жим лежа?", "Жим лёжа"),
        ("открой «тяга верхнего блока»", "Тяга верхнего блока"),
        ("история Жим гантелей", "Жим гантелей"),
        ("что я делал на жим лёжа?", "Жим лёжа"),
    ]:
        result = match_post_jev(
            MessageIntent.JOURNAL_SHOW_EXERCISE,
            phrase,
            today=TODAY,
            training_days=(),
            exercises=exercises,
            has_focus=False,
            focus_date=None,
        )
        assert result == Interpretation(operations=(Operation(Action.SHOW, exercise=expected),))

    # Ambiguous stem, unknown name, or date modifier must fall back to LLM.
    for phrase in ["покажи жим", "покажи присед", "покажи жим лёжа вчера"]:
        assert match_post_jev(
            MessageIntent.JOURNAL_SHOW_EXERCISE,
            phrase,
            today=TODAY,
            training_days=(),
            exercises=exercises,
            has_focus=False,
            focus_date=None,
        ) is None


def test_post_jev_repeat_clean_vs_modified_or_named():
    exercises = (Exercise(1, "Жим лёжа"), Exercise(2, "Тяга"))

    for clean in ["повтори", "аналогично", "как тогда", "сделал как в прошлый раз"]:
        result = match_post_jev(
            MessageIntent.JOURNAL_REPEAT,
            clean,
            today=TODAY,
            training_days=(),
            exercises=exercises,
            has_focus=True,
            focus_date=TODAY,
        )
        assert result == Interpretation(operations=(Operation(Action.REPEAT),))

    for unsafe in [
        "повтори, но в последнем 9",
        "повтори только рабочие",
        "повтори без разминки",
        "повтори кроме последнего",
        "повтори меньше",
        "повтори больше",
        "повтори плюс один подход",
        "повтори минус один",
        "повтори вместо 60",
        "повтори жим лёжа",
        "повтори тягу",
        "повтори присед",
        "повтори два подхода",
        "повтори за среду",
        "повтори, шло тяжело",
        "повтори с паузой",
        "повтори запас два",
        "повтори?",
    ]:
        assert match_post_jev(
            MessageIntent.JOURNAL_REPEAT,
            unsafe,
            today=TODAY,
            training_days=(),
            exercises=exercises,
            has_focus=True,
            focus_date=TODAY,
        ) is None

    # Wrong focus date or no focus.
    assert match_post_jev(
        MessageIntent.JOURNAL_REPEAT,
        "повтори",
        today=TODAY,
        training_days=(),
        exercises=exercises,
        has_focus=True,
        focus_date=YESTERDAY,
    ) is None
    assert match_post_jev(
        MessageIntent.JOURNAL_REPEAT,
        "повтори",
        today=TODAY,
        training_days=(),
        exercises=exercises,
        has_focus=False,
        focus_date=None,
    ) is None


# --- CoachService intent-scoped data loading tests ---


async def test_coach_service_loads_only_scoped_data_per_intent():
    ex = Exercise(1, "Жим лёжа")
    entries = [
        Entry(exercise=ex, date=TODAY - timedelta(days=i), sets=[WorkoutSet(reps=10, kg=60)])
        for i in range(60)
    ]
    ready_program = Program(
        id=7,
        status="ready",
        goal="сила",
        days_per_week=3,
        text="День А: Жим 5x5",
        created_at=datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc),
    )

    class _SpyJournal:
        def __init__(self) -> None:
            self.history_limits: list[int] = []

        async def history(self, user_id, *, limit, until):
            self.history_limits.append(limit)
            return entries[:limit]

    class _SpyCoachRepo:
        async def get(self, user_id):
            return CoachMemory(profile={"goal": "сила", "equipment": "штанга"})

    class _SpyPrograms:
        def __init__(self) -> None:
            self.calls = 0

        async def latest(self, user_id, status=None):
            self.calls += 1
            return ready_program

    journal_spy = _SpyJournal()
    programs_spy = _SpyPrograms()

    @asynccontextmanager
    async def uow_factory(*, read_only=False):
        class _UoW:
            journal = journal_spy
            coach = _SpyCoachRepo()
            programs = programs_spy

        yield _UoW()

    seen: list[tuple[object, object, object]] = []

    class _ModernCoach:
        async def reply(self, text, context, search, *, intent=None, on_chunk=None):
            seen.append((context, intent, on_chunk))
            if on_chunk is not None:
                await on_chunk("chunk-1")
            return CoachReply("ответ")

    service = CoachService(uow_factory, _ModernCoach(), timezone.utc)

    # 1. COACH_GENERAL / COACH_PROFILE / COACH_TECHNIQUE: 0 journal, 0 program queries.
    for intent in (
        MessageIntent.COACH_GENERAL,
        MessageIntent.COACH_PROFILE,
        MessageIntent.COACH_TECHNIQUE,
    ):
        chunks: list[str] = []

        async def on_chunk(chunk: str) -> None:
            chunks.append(chunk)

        await service.reply(42, "вопрос", TODAY, intent=intent, on_chunk=on_chunk)
        ctx, seen_intent, seen_cb = seen[-1]
        assert seen_intent is intent and seen_cb is on_chunk
        assert chunks == ["chunk-1"]
        assert ctx.profile == {"goal": "сила", "equipment": "штанга"}
        assert ctx.history == [] and ctx.metrics == {} and ctx.program is None
    assert journal_spy.history_limits == []
    assert programs_spy.calls == 0

    # 2. COACH_NUTRITION: limit=30+1, 0 details, lightweight metrics (no exercises breakdown), 0 program.
    await service.reply(42, "сколько белка?", TODAY, intent=MessageIntent.COACH_NUTRITION)
    ctx, seen_intent, _ = seen[-1]
    assert seen_intent is MessageIntent.COACH_NUTRITION
    assert journal_spy.history_limits == [31]
    assert programs_spy.calls == 0
    assert ctx.history == [] and ctx.program is None
    assert "last_28_days" in ctx.metrics and "exercises" not in ctx.metrics

    # 3. COACH_RECOVERY: limit=40+1, up to 20 details, 0 program.
    await service.reply(42, "устал", TODAY, intent=MessageIntent.COACH_RECOVERY)
    ctx, _, _ = seen[-1]
    assert journal_spy.history_limits == [31, 41]
    assert programs_spy.calls == 0
    assert len(ctx.history) == 20 and ctx.program is None

    # 4. COACH_PROGRESS / COACH_PROGRAM / None: full history + program.
    for intent in (MessageIntent.COACH_PROGRESS, MessageIntent.COACH_PROGRAM, None):
        await service.reply(42, "прогресс?", TODAY, intent=intent)
        ctx, _, _ = seen[-1]
        assert len(ctx.history) == DETAIL_LIMIT
        assert ctx.program is not None and ctx.program["goal"] == "сила"
        assert "exercises" in ctx.metrics
    assert journal_spy.history_limits[-3:] == [HISTORY_LIMIT + 1] * 3
    assert programs_spy.calls == 3
    assert data_profile_for(None).load_program is True


async def test_coach_service_remains_compatible_with_legacy_coach_signature():
    @asynccontextmanager
    async def uow_factory(*, read_only=False):
        class _UoW:
            class coach:
                @staticmethod
                async def get(user_id):
                    return CoachMemory()

        yield _UoW()

    calls = []

    class _LegacyCoach:
        async def reply(self, text, context, search):
            calls.append(text)
            return CoachReply("legacy ok")

    service = CoachService(uow_factory, _LegacyCoach(), timezone.utc)

    async def noop(chunk: str) -> None:
        pass

    reply = await service.reply(
        42, "привет", TODAY, intent=MessageIntent.COACH_GENERAL, on_chunk=noop
    )
    assert reply.answer == "legacy ok" and calls == ["привет"]


# --- AccessService TTL cache tests ---


async def test_access_service_ttl_cache_invalidation_and_bounds():
    allowed_set: set[int] = {100}
    contains_calls = 0

    class _FakeAccessRepo:
        async def contains(self, user_id: int) -> bool:
            nonlocal contains_calls
            contains_calls += 1
            return user_id in allowed_set

        async def add(self, user_id: int, added_by: int) -> bool:
            if user_id in allowed_set:
                return False
            allowed_set.add(user_id)
            return True

        async def remove(self, user_id: int) -> bool:
            if user_id not in allowed_set:
                return False
            allowed_set.remove(user_id)
            return True

        async def all(self) -> list[int]:
            return sorted(allowed_set)

    @asynccontextmanager
    async def uow_factory(*, read_only=False):
        class _UoW:
            access = _FakeAccessRepo()

        yield _UoW()

    now = 1000.0
    service = AccessService(
        uow_factory,
        admins=frozenset({1}),
        ttl_seconds=30.0,
        max_cache_entries=2,
        clock=lambda: now,
    )

    # Admin never hits DB.
    assert await service.is_allowed(1) is True
    assert contains_calls == 0

    # Allowed friend hits DB once, then cached.
    assert await service.is_allowed(100) is True
    assert await service.is_allowed(100) is True
    assert contains_calls == 1

    # Immediate invalidation on deny().
    assert await service.deny(100) is True
    assert await service.is_allowed(100) is False
    assert contains_calls == 2

    # Immediate invalidation on allow().
    assert await service.allow(100, added_by=1) is True
    assert await service.is_allowed(100) is True
    assert contains_calls == 3

    # TTL expiration re-reads from DB.
    now += 31.0
    assert await service.is_allowed(100) is True
    assert contains_calls == 4

    # Bounded size evicts oldest entry cleanly.
    assert await service.is_allowed(200) is False
    assert await service.is_allowed(300) is False
    assert len(service._cache) == 2


# --- In-memory full ChatService integration harness for fastpath / speculative / early view ---


class _InMemoryJournal:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self._next_ex_id = 1
        self._next_entry_id = 1
        self._next_rev_id = 1
        self._exercises: dict[int, Exercise] = {}
        self._entries: dict[int, Entry] = {}
        self._revisions: list[Revision] = []

    def seed(self, name: str, day: date, sets: list[WorkoutSet]) -> Entry:
        ex = Exercise(self._next_ex_id, name)
        self._next_ex_id += 1
        self._exercises[ex.id] = ex
        entry = Entry(exercise=ex, date=day, sets=list(sets), id=self._next_entry_id, revision=1)
        self._next_entry_id += 1
        self._entries[entry.id] = entry
        rev = Revision(
            id=self._next_rev_id,
            entry_id=entry.id,
            operation=Op.APPEND,
            before=None,
            after=entry.snapshot(),
        )
        self._next_rev_id += 1
        self._revisions.append(rev)
        return entry

    async def exercises(self, user_id: int) -> list[tuple[Exercise, date | None]]:
        self.calls.append("exercises")
        by_ex: dict[int, date] = {}
        for entry in self._entries.values():
            if entry.active:
                prev = by_ex.get(entry.exercise.id)
                if prev is None or entry.date > prev:
                    by_ex[entry.exercise.id] = entry.date
        items = [(self._exercises[eid], d) for eid, d in by_ex.items()]
        items.sort(key=lambda pair: pair[1], reverse=True)
        return items

    async def exercise(self, user_id: int, exercise_id: int) -> Exercise | None:
        self.calls.append("exercise")
        return self._exercises.get(exercise_id)

    async def create_exercise(self, user_id: int, name: str) -> Exercise:
        self.calls.append("create_exercise")
        for ex in self._exercises.values():
            if ex.name.lower() == name.lower():
                return ex
        ex = Exercise(self._next_ex_id, name)
        self._next_ex_id += 1
        self._exercises[ex.id] = ex
        return ex

    async def entry(self, user_id: int, exercise_id: int, day: date) -> Entry | None:
        self.calls.append("entry")
        for entry in self._entries.values():
            if entry.exercise.id == exercise_id and entry.date == day:
                return Entry(
                    exercise=entry.exercise,
                    date=entry.date,
                    sets=list(entry.sets),
                    session_note=entry.session_note,
                    plan=entry.plan,
                    id=entry.id,
                    revision=entry.revision,
                    deleted=entry.deleted,
                )
        return None

    async def entry_by_id(self, user_id: int, entry_id: int) -> Entry | None:
        entry = self._entries.get(entry_id)
        if entry is None:
            return None
        return Entry(
            exercise=entry.exercise,
            date=entry.date,
            sets=list(entry.sets),
            session_note=entry.session_note,
            plan=entry.plan,
            id=entry.id,
            revision=entry.revision,
            deleted=entry.deleted,
        )

    async def previous_entry(self, user_id: int, exercise_id: int, before: date) -> Entry | None:
        self.calls.append("previous_entry")
        matches = [
            e for e in self._entries.values()
            if e.exercise.id == exercise_id and e.active and e.sets and e.date < before
        ]
        matches.sort(key=lambda e: e.date, reverse=True)
        return matches[0] if matches else None

    async def day_entries(self, user_id: int, day: date) -> list[Entry]:
        self.calls.append("day_entries")
        return [e for e in self._entries.values() if e.active and e.date == day]

    async def training_days(self, user_id: int, *, limit: int, offset: int = 0) -> list[date]:
        self.calls.append("training_days")
        days = sorted({e.date for e in self._entries.values() if e.active}, reverse=True)
        return days[offset: offset + limit]

    async def adjacent_days(self, user_id: int, day: date) -> tuple[date | None, date | None]:
        days = sorted({e.date for e in self._entries.values() if e.active})
        earlier = max((d for d in days if d < day), default=None)
        later = min((d for d in days if d > day), default=None)
        return earlier, later

    async def history(self, user_id: int, exercise_id=None, *, limit: int, offset: int = 0, until=None):
        self.calls.append("history")
        rows = [
            e for e in self._entries.values()
            if e.active
            and (exercise_id is None or e.exercise.id == exercise_id)
            and (until is None or e.date <= until)
        ]
        rows.sort(key=lambda e: e.date, reverse=True)
        return rows[offset: offset + limit]

    async def save(self, user_id: int, entry: Entry, operation: Op, before) -> int:
        if entry.id is None:
            entry.id = self._next_entry_id
            self._next_entry_id += 1
        entry.revision += 1
        self._entries[entry.id] = Entry(
            exercise=entry.exercise,
            date=entry.date,
            sets=list(entry.sets),
            session_note=entry.session_note,
            plan=entry.plan,
            id=entry.id,
            revision=entry.revision,
            deleted=entry.deleted,
        )
        rev = Revision(
            id=self._next_rev_id,
            entry_id=entry.id,
            operation=operation,
            before=before,
            after=entry.snapshot(),
        )
        self._next_rev_id += 1
        self._revisions.append(rev)
        return rev.id

    async def recent_revisions_with_entries(self, user_id: int, limit: int):
        result = []
        for rev in reversed(self._revisions):
            if not rev.undone and rev.operation is not Op.UNDO:
                result.append((rev, await self.entry_by_id(user_id, rev.entry_id)))
            if len(result) >= limit:
                break
        return result

    async def mark_undone(self, revision_id: int) -> None:
        self._revisions = [
            replace(r, undone=True) if r.id == revision_id else r for r in self._revisions
        ]

    async def latest_rename(self, user_id: int):
        return None


class _MemoryStore:
    def __init__(self, initial_state: ChatState | None = None) -> None:
        self.journal = _InMemoryJournal()
        self.state = initial_state or ChatState()
        self.coach_memory = CoachMemory()
        self.events: list[tuple[int, str, dict]] = []
        self.updates: dict[tuple[int, int], dict] = {}
        self.uow_modes: list[bool] = []
        self.update_gets = 0

    def uow_factory(self):
        store = self

        class _ChatRepo:
            async def get(self, user_id: int) -> ChatState:
                return ChatState.from_dict(store.state.to_dict())

            async def save(self, user_id: int, state: ChatState) -> None:
                store.state = ChatState.from_dict(state.to_dict())

        class _CoachRepo:
            async def get(self, user_id: int) -> CoachMemory:
                return CoachMemory(
                    profile=dict(store.coach_memory.profile),
                    turns=list(store.coach_memory.turns),
                )

            async def save(self, user_id: int, memory: CoachMemory) -> None:
                store.coach_memory = memory

        class _Events:
            async def add(self, user_id: int, kind: str, properties: dict) -> None:
                store.events.append((user_id, kind, properties))

        class _Updates:
            async def get(self, update_id: int, user_id: int):
                store.update_gets += 1
                return store.updates.get((update_id, user_id))

            async def put(self, update_id: int, user_id: int, result: dict) -> None:
                store.updates[(update_id, user_id)] = dict(result)

        class _Programs:
            async def latest(self, user_id: int, status=None):
                return None

        class _UoW:
            journal = store.journal
            chat = _ChatRepo()
            coach = _CoachRepo()
            events = _Events()
            updates = _Updates()
            programs = _Programs()

            async def lock_user(self, user_id: int) -> None:
                return None

            @asynccontextmanager
            async def savepoint(self):
                yield

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return None

        def factory(*, read_only: bool = False):
            store.uow_modes.append(read_only)
            return _UoW()

        return factory


async def test_chat_pre_jev_fastpath_skips_classifier_and_interpreter_with_merged_db_read(caplog):
    store = _MemoryStore()
    bench = store.journal.seed("Жим лёжа", TODAY, [WorkoutSet(reps=12, kg=60)])
    store.state = ChatState(focus=Focus(bench.exercise.id, TODAY, TODAY))

    class _ForbiddenClassifier:
        async def classify(self, text, context):
            raise AssertionError("classifier must not be called on pre-Jev fastpath")

    class _ForbiddenInterpreter:
        async def interpret(self, text, context, *, intent=None):
            raise AssertionError("interpreter must not be called on pre-Jev fastpath")

    class _NoCoach:
        async def reply(self, text, context, search):
            raise AssertionError("coach must not be called")

    uow = store.uow_factory()
    chat = ChatService(
        uow,
        _ForbiddenInterpreter(),
        JournalService(),
        CoachService(uow, _NoCoach(), timezone.utc),
        _ForbiddenClassifier(),
    )

    with caplog.at_level(logging.INFO, logger="gym.application.chat"):
        outcome = await chat.handle_text(901, 42, "ещё 70 на 8", TODAY)

    assert outcome.saved is True
    (card,) = outcome.views
    assert isinstance(card, CardView)
    assert [(item.kg, item.reps) for item in card.entry.sets] == [(60, 12), (70, 8)]
    # Single merged read_only DB tx (replay + state + focus_entry) + 1 write tx!
    assert store.uow_modes == [True, False]
    trace_logs = [r.message for r in caplog.records if r.message.startswith("handled ")]
    assert len(trace_logs) == 1
    assert "update_id=901" in trace_logs[0] and "path=fastpath" in trace_logs[0]
    assert "Жим" not in trace_logs[0] and "70 на 8" not in trace_logs[0]

    # Pre-Jev undo also requires 0 network calls and uses 1 read + 1 write tx.
    store.uow_modes.clear()
    undone = await chat.handle_text(902, 42, "отмени", TODAY)
    assert undone.saved is True
    assert len(undone.views[0].entry.sets) == 1
    assert store.uow_modes == [True, False]


async def test_chat_pre_jev_skips_numeric_fastpath_for_dumbbell_focus():
    store = _MemoryStore()
    db_bench = store.journal.seed(
        "Жим гантелей", TODAY, [WorkoutSet(reps=10, kg=20, load=LoadKind.PER_HAND)]
    )
    store.state = ChatState(focus=Focus(db_bench.exercise.id, TODAY, TODAY))

    classifier_calls = []

    class _StubClassifier:
        async def classify(self, text, context):
            classifier_calls.append(text)
            return Classification(MessageIntent.JOURNAL_ADD, Certainty.HIGH, 0.96)

    interpreter_calls = []

    class _StubInterpreter:
        async def interpret(self, text, context, *, intent=None):
            interpreter_calls.append((text, intent))
            return Interpretation(
                operations=(
                    Operation(
                        Action.ADD,
                        sets=(SetSpec(kg=22, reps=8, load=LoadKind.PER_HAND),),
                    ),
                )
            )

    class _NoCoach:
        async def reply(self, text, context, search):
            raise AssertionError("unused")

    uow = store.uow_factory()
    chat = ChatService(
        uow, _StubInterpreter(), JournalService(),
        CoachService(uow, _NoCoach(), timezone.utc), _StubClassifier(),
    )

    outcome = await chat.handle_text(903, 42, "ещё 22 на 8", TODAY)
    assert classifier_calls == ["ещё 22 на 8"]
    assert interpreter_calls == [("ещё 22 на 8", MessageIntent.JOURNAL_ADD)]
    assert outcome.views[0].entry.sets[1].load is LoadKind.PER_HAND


async def test_chat_speculative_journal_hit_and_clean_cancel(caplog):
    store = _MemoryStore()
    store.journal.seed("Жим лёжа", YESTERDAY, [WorkoutSet(reps=10, kg=60)])

    # 1. Speculative HIT: classifier returns JOURNAL_ADD while interpreter runs concurrently.
    started_classify = asyncio.Event()
    started_interp = asyncio.Event()
    interp_calls: list[tuple[str, object]] = []

    class _ConcurrentClassifier:
        async def classify(self, text, context):
            started_classify.set()
            await asyncio.wait_for(started_interp.wait(), timeout=1.0)
            return Classification(MessageIntent.JOURNAL_ADD, Certainty.HIGH, 0.98)

    class _ConcurrentInterpreter:
        async def interpret(self, text, context, *, intent=None):
            interp_calls.append((text, intent))
            started_interp.set()
            await asyncio.wait_for(started_classify.wait(), timeout=1.0)
            return Interpretation(
                operations=(
                    Operation(Action.ADD, "Жим лёжа", sets=(SetSpec(kg=65, reps=10, load=LoadKind.KG),)),
                )
            )

    class _StubCoach:
        async def reply(self, text, context, search, *, intent=None, on_chunk=None):
            return CoachReply("совет")

    uow = store.uow_factory()
    chat = ChatService(
        uow,
        _ConcurrentInterpreter(),
        JournalService(),
        CoachService(uow, _StubCoach(), timezone.utc),
        _ConcurrentClassifier(),
        speculative_journal=True,
    )

    with caplog.at_level(logging.INFO, logger="gym.application.chat"):
        outcome = await chat.handle_text(910, 42, "жим лёжа 65 на 10", TODAY)

    assert outcome.saved is True
    assert interp_calls == [("жим лёжа 65 на 10", MessageIntent.JOURNAL_ADD)]
    # Merged read_only tx (db_read + speculative context) + 1 write tx.
    assert store.uow_modes == [True, False]
    assert any("path=speculative" in r.message for r in caplog.records)

    # 2. Speculative MISS (COACH_GENERAL): speculative interpret task is cancelled cleanly.
    spec_cancelled = asyncio.Event()

    class _CoachClassifier:
        async def classify(self, text, context):
            await asyncio.sleep(0.01)
            return Classification(MessageIntent.COACH_GENERAL, Certainty.HIGH, 0.99)

    class _SlowInterpreter:
        async def interpret(self, text, context, *, intent=None):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                spec_cancelled.set()
                raise
            return Interpretation()

    store2 = _MemoryStore()
    uow2 = store2.uow_factory()
    chat2 = ChatService(
        uow2,
        _SlowInterpreter(),
        JournalService(),
        CoachService(uow2, _StubCoach(), timezone.utc),
        _CoachClassifier(),
        speculative_journal=True,
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="gym.application.chat"):
        outcome2 = await chat2.handle_text(911, 42, "что такое RIR?", TODAY)

    assert outcome2 == Outcome((MessageView("совет"),))
    assert spec_cancelled.is_set()
    assert any("path=coach" in r.message for r in caplog.records)


async def test_chat_mixed_emits_early_view_before_coach_and_streams_chunks():
    store = _MemoryStore()
    order: list[str] = []

    class _MixedClassifier:
        async def classify(self, text, context):
            return Classification(MessageIntent.MIXED, Certainty.HIGH, 0.95)

    class _MixedInterpreter:
        async def interpret(self, text, context, *, intent=None):
            order.append(f"interpret:{intent}")
            return Interpretation(
                operations=(
                    Operation(Action.ADD, "Жим лёжа", sets=(SetSpec(kg=70, reps=8, load=LoadKind.KG),)),
                ),
                coach=True,
            )

    class _StreamingCoach:
        async def reply(self, text, context, search, *, intent=None, on_chunk=None):
            order.append("coach_start")
            assert on_chunk is not None
            await on_chunk("Да, ")
            await on_chunk("пора +2,5 кг.")
            order.append("coach_end")
            return CoachReply("Да, пора +2,5 кг.")

    early_views: list[tuple[object, bool]] = []
    streamed: list[str] = []

    async def on_early_view(view, saved: bool) -> None:
        order.append("early_view")
        early_views.append((view, saved))

    async def on_chunk(chunk: str) -> None:
        streamed.append(chunk)

    uow = store.uow_factory()
    chat = ChatService(
        uow,
        _MixedInterpreter(),
        JournalService(),
        CoachService(uow, _StreamingCoach(), timezone.utc),
        _MixedClassifier(),
    )

    outcome = await chat.handle_text(
        920,
        42,
        "жим лёжа 70 на 8, пора повышать?",
        TODAY,
        skip_replay=True,
        on_early_view=on_early_view,
        on_coach_chunk=on_chunk,
    )

    # Journal card was emitted BEFORE coach started, and Outcome carries only the remaining coach view.
    assert order == ["interpret:None", "early_view", "coach_start", "coach_end"]
    assert len(early_views) == 1
    assert isinstance(early_views[0][0], CardView) and early_views[0][1] is True
    assert streamed == ["Да, ", "пора +2,5 кг."]
    assert outcome == Outcome((MessageView("Да, пора +2,5 кг."),), saved=True)
    # skip_replay=True avoided the pre-check updates.get (only _begin + coach write checked updates).
    assert store.update_gets == 2


async def test_chat_context_skips_unneeded_queries_for_journal_intents():
    store = _MemoryStore()
    store.journal.seed("Жим лёжа", YESTERDAY, [WorkoutSet(reps=10, kg=60)])

    class _AddClassifier:
        async def classify(self, text, context):
            return Classification(MessageIntent.JOURNAL_ADD, Certainty.HIGH, 0.96)

    seen_contexts = []

    class _AddInterpreter:
        async def interpret(self, text, context, *, intent=None):
            seen_contexts.append((context, intent))
            return Interpretation(
                operations=(
                    Operation(Action.ADD, "Жим лёжа", sets=(SetSpec(kg=65, reps=10, load=LoadKind.KG),)),
                )
            )

    class _NoCoach:
        async def reply(self, text, context, search):
            raise AssertionError("unused")

    uow = store.uow_factory()
    chat = ChatService(
        uow, _AddInterpreter(), JournalService(),
        CoachService(uow, _NoCoach(), timezone.utc), _AddClassifier(),
    )
    store.journal.calls.clear()
    await chat.handle_text(930, 42, "жим лёжа 65 на 10", TODAY)

    ctx, intent = seen_contexts[-1]
    assert intent is MessageIntent.JOURNAL_ADD
    assert ctx.exercises == ("Жим лёжа",)
    assert ctx.training_days == () and ctx.day_entries == () and ctx.previous is None
    assert "training_days" not in store.journal.calls


def test_request_trace_formats_safe_metadata_without_pii():
    trace = RequestTrace(update_id=55, source="voice", path="speculative", intent="journal_add")
    trace.certainty = "high"
    trace.confidence = 0.934
    with trace.stage("db_read"):
        pass
    trace.mark("jev", 42)
    trace.mark("jev", 8)
    line = trace.format_line()
    assert "handled update_id=55 source=voice path=speculative intent=journal_add" in line
    assert "certainty=high conf=0.93" in line
    assert "jev_ms=50" in line
    assert "db_read_ms=" in line
    assert "total_ms=" in line


async def test_chat_post_jev_fastpaths_resolve_show_day_show_exercise_and_repeat_without_llm():
    store = _MemoryStore()
    bench_prev = store.journal.seed("Жим лёжа", OLDER_DAY, [WorkoutSet(reps=10, kg=60)])
    store.journal.seed("Тяга", YESTERDAY, [WorkoutSet(reps=12, kg=50)])
    store.state = ChatState(focus=Focus(bench_prev.exercise.id, TODAY, TODAY))

    intents = [
        Classification(MessageIntent.JOURNAL_SHOW_DAY, Certainty.HIGH, 0.98),
        Classification(MessageIntent.JOURNAL_SHOW_EXERCISE, Certainty.HIGH, 0.97),
        Classification(MessageIntent.JOURNAL_REPEAT, Certainty.HIGH, 0.96),
    ]

    class _QueueClassifier:
        async def classify(self, text, context):
            return intents.pop(0)

    class _ForbiddenInterpreter:
        async def interpret(self, text, context, *, intent=None):
            raise AssertionError(f"interpreter must not run for post-Jev fastpath: {text!r}")

    class _NoCoach:
        async def reply(self, text, context, search):
            raise AssertionError("unused")

    uow = store.uow_factory()
    chat = ChatService(
        uow,
        _ForbiddenInterpreter(),
        JournalService(),
        CoachService(uow, _NoCoach(), timezone.utc),
        _QueueClassifier(),
    )

    # 1. Previous workout day resolved via training_days, 0 LLM calls.
    day_out = await chat.handle_text(940, 42, "прошлая тренировка", TODAY)
    assert isinstance(day_out.views[0], CardView) and day_out.views[0].date == YESTERDAY

    # 2. Show exercise resolved via exact fold_name match, 0 LLM calls.
    ex_out = await chat.handle_text(941, 42, "покажи жим лежа?", TODAY)
    assert isinstance(ex_out.views[0], CardView) and ex_out.views[0].exercise == "Жим лёжа"

    # 3. Clean repeat resolved without LLM and copies previous sets.
    rep_out = await chat.handle_text(942, 42, "повтори", TODAY)
    assert rep_out.saved is True
    assert [(item.kg, item.reps) for item in rep_out.views[0].entry.sets] == [(60, 10)]


async def test_chat_skips_focus_entry_query_on_non_numeric_messages_while_focused():
    store = _MemoryStore()
    bench = store.journal.seed("Жим лёжа", TODAY, [WorkoutSet(reps=10, kg=60)])
    store.state = ChatState(focus=Focus(bench.exercise.id, TODAY, TODAY))

    class _CoachClassifier:
        async def classify(self, text, context):
            return Classification(MessageIntent.COACH_GENERAL, Certainty.HIGH, 0.99)

    class _ForbiddenInterpreter:
        async def interpret(self, text, context, *, intent=None):
            raise AssertionError("unused")

    class _StubCoach:
        async def reply(self, text, context, search):
            return CoachReply("ok")

    uow = store.uow_factory()
    chat = ChatService(
        uow,
        _ForbiddenInterpreter(),
        JournalService(),
        CoachService(uow, _StubCoach(), timezone.utc),
        _CoachClassifier(),
    )
    store.journal.calls.clear()
    await chat.handle_text(950, 42, "как дышать на жиме?", TODAY)
    assert store.journal.calls == []
