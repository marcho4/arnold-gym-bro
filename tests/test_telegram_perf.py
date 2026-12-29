import asyncio
import itertools
import logging
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramRetryAfter
from aiogram.methods import (
    AnswerCallbackQuery,
    DeleteMessage,
    EditMessageText,
    GetFile,
    SendChatAction,
    SendMessage,
    SetMessageReaction,
)
from aiogram.types import Chat, File, Message, Update

from gym.application.views import (
    CardView,
    ChooseOption,
    EntryView,
    ListDays,
    MessageView,
    Outcome,
)
from gym.domain.workout import WorkoutSet
from gym.presentation.telegram import build_dispatcher
from gym.presentation.telegram import handlers, status
from gym.presentation.telegram.handlers import ChatHandlers
from gym.presentation.telegram.messenger import CHUNK, Messenger
from gym.presentation.telegram.streaming import STREAM_LIMIT, CoachStream
from gym.presentation.telegram.voice import VoiceReader

MOSCOW = ZoneInfo("Europe/Moscow")
NOW = datetime(2026, 3, 10, 12, 0, tzinfo=timezone.utc)
TODAY = date(2026, 3, 10)


class Wire(BaseSession):
    """Lightweight Bot API test double with optional per-method async hooks."""

    def __init__(self):
        super().__init__()
        self.calls: list[object] = []
        self.message_ids = itertools.count(5000)
        self.voice = b"OggS-fake-voice"
        self.hook = None

    async def close(self) -> None:
        pass

    async def make_request(self, bot, method, timeout=None):
        self.calls.append(method)
        if self.hook is not None:
            result = await self.hook(method)
            if result is not None:
                return result
        if isinstance(method, SendMessage):
            return Message(
                message_id=next(self.message_ids),
                date=NOW,
                chat=Chat(id=method.chat_id, type="private"),
                text=method.text,
            )
        if isinstance(method, GetFile):
            return File(
                file_id=method.file_id,
                file_unique_id="u",
                file_path="voice/1.oga",
                file_size=len(self.voice),
            )
        return True

    async def stream_content(self, url, **kwargs):
        yield self.voice

    def of(self, kind):
        return [c for c in self.calls if isinstance(c, kind)]


def _message(chat_id: int = 10, user_id: int = 10, message_id: int = 77, text: str = "жим 60 12"):
    return Message.model_validate({
        "message_id": message_id,
        "date": int(NOW.timestamp()),
        "chat": {"id": chat_id, "type": "private"},
        "from": {"id": user_id, "is_bot": False, "first_name": "А"},
        "text": text,
    })


def _text_update(update_id: int, user_id: int = 10, text: str = "жим 60 12", message_id: int = 77):
    return Update.model_validate({
        "update_id": update_id,
        "message": {
            "message_id": message_id,
            "date": int(NOW.timestamp()),
            "chat": {"id": user_id, "type": "private"},
            "from": {"id": user_id, "is_bot": False, "first_name": "А"},
            "text": text,
        },
    })


def _voice_update(update_id: int, user_id: int = 10, message_id: int = 88, file_size: int = 15):
    return Update.model_validate({
        "update_id": update_id,
        "message": {
            "message_id": message_id,
            "date": int(NOW.timestamp()),
            "chat": {"id": user_id, "type": "private"},
            "from": {"id": user_id, "is_bot": False, "first_name": "А"},
            "voice": {
                "file_id": "voice-file-1",
                "file_unique_id": "u1",
                "duration": 3,
                "file_size": file_size,
            },
        },
    })


def _callback_update(update_id: int, user_id: int = 10, data: str = "d:20260310", message_id: int = 5000):
    return Update.model_validate({
        "update_id": update_id,
        "callback_query": {
            "id": str(update_id),
            "from": {"id": user_id, "is_bot": False, "first_name": "А"},
            "chat_instance": "c",
            "data": data,
            "message": {
                "message_id": message_id,
                "date": int(NOW.timestamp()),
                "chat": {"id": user_id, "type": "private"},
                "from": {"id": 1, "is_bot": True, "first_name": "B"},
                "text": "card",
            },
        },
    })


def _card(exercise: str = "Жим лёжа", reps: int = 12) -> CardView:
    entry = EntryView(
        exercise_id=1,
        exercise=exercise,
        date=TODAY,
        sets=(WorkoutSet(reps=reps, kg=60),),
    )
    return CardView(
        date=TODAY,
        today=TODAY,
        exercise_id=1,
        exercise=exercise,
        entry=entry,
        notices=(f"✅ {exercise}: +1 подход",),
    )


class AllowAllAccess:
    admins = frozenset({10})

    async def is_allowed(self, user_id: int) -> bool:
        return True

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins


class DummyPrograms:
    pass


class DummyShares:
    pass


class FakeSpeech:
    def __init__(self, transcript: str = "жим 60 на 12"):
        self.transcript = transcript
        self.calls = 0

    async def transcribe(self, audio: bytes) -> str:
        self.calls += 1
        return self.transcript


class StubChat:
    """Minimal ChatService test double supporting the new optional callbacks and skip_replay."""

    def __init__(self, live_by_user: dict[int, int | None] | None = None):
        self.live_by_user: dict[int, int | None] = dict(live_by_user or {})
        self.handle_text_calls: list[dict] = []
        self.replay_result: Outcome | None = None
        self.text_fn = None
        self.action_fn = None

    async def help(self) -> Outcome:
        return Outcome((MessageView("help"),))

    async def replay(self, update_id: int, user_id: int, today: date) -> Outcome | None:
        return self.replay_result

    async def fail(self, update_id: int, user_id: int, today: date, message: str, source: str):
        return Outcome((MessageView(message, live=True),))

    async def swap_live_message(self, user_id: int, message_id: int) -> int | None:
        previous = self.live_by_user.get(user_id)
        self.live_by_user[user_id] = message_id
        return previous if previous != message_id else None

    async def handle_text(
        self,
        update_id: int,
        user_id: int,
        text: str,
        today: date,
        *,
        source: str = "text",
        transcript: str | None = None,
        skip_replay: bool = False,
        on_early_view=None,
        on_coach_chunk=None,
    ) -> Outcome:
        self.handle_text_calls.append({
            "update_id": update_id,
            "user_id": user_id,
            "text": text,
            "today": today,
            "source": source,
            "transcript": transcript,
            "skip_replay": skip_replay,
            "on_early_view": on_early_view,
            "on_coach_chunk": on_coach_chunk,
        })
        if self.text_fn is not None:
            return await self.text_fn(
                update_id, user_id, text, today,
                source=source, transcript=transcript, skip_replay=skip_replay,
                on_early_view=on_early_view, on_coach_chunk=on_coach_chunk,
            )
        await asyncio.sleep(0.002)
        return Outcome((_card(),), saved=True)

    async def handle_action(self, update_id, user_id, action, today, *, source="button"):
        if self.action_fn is not None:
            return await self.action_fn(update_id, user_id, action, today, source=source)
        await asyncio.sleep(0.002)
        return Outcome((_card(),), saved=False)


# ---------------------------------------------------------------------------
# 1. status.working: non-blocking 👀 + guaranteed ordering before 👌
# ---------------------------------------------------------------------------


async def test_working_starts_seen_non_blocking_yet_orders_seen_before_ok():
    wire = Wire()
    seen_started = asyncio.Event()
    release_seen = asyncio.Event()
    seen_finished = asyncio.Event()
    timeline: list[str] = []

    async def hook(method):
        if isinstance(method, SetMessageReaction):
            emoji = method.reaction[0].emoji if method.reaction else None
            if emoji == status.SEEN:
                timeline.append("seen_start")
                seen_started.set()
                await release_seen.wait()
                timeline.append("seen_end")
                seen_finished.set()
            elif emoji == status.SAVED:
                timeline.append("ok_start")
        return None

    wire.hook = hook
    bot = Bot("123456:local-test", session=wire)
    msg = _message(message_id=77)
    entered_body = asyncio.Event()
    body_done = asyncio.Event()

    async def run():
        async with status.working(bot, msg):
            # Handler body must start immediately while 👀 HTTP call is still in flight.
            assert seen_started.is_set()
            assert not seen_finished.is_set()
            timeline.append("body_start")
            entered_body.set()
            await asyncio.sleep(0.002)  # let ChatActionSender fire typing
            timeline.append("body_end")
            body_done.set()
        await status.finish(bot, msg, saved=True)

    task = asyncio.create_task(run())
    await body_done.wait()
    await asyncio.sleep(0.005)
    # Body finished, but working() must still wait for 👀 before allowing 👌!
    assert "ok_start" not in timeline
    assert not task.done()

    release_seen.set()
    await task

    assert isinstance(wire.calls[0], SetMessageReaction)
    assert wire.calls[0].reaction[0].emoji == status.SEEN
    assert wire.calls[0].message_id == 77
    assert any(isinstance(c, SendChatAction) and c.action == "typing" for c in wire.calls)
    assert isinstance(wire.calls[-1], SetMessageReaction)
    assert wire.calls[-1].reaction[0].emoji == status.SAVED
    assert timeline.index("seen_start") < timeline.index("body_start")
    assert timeline.index("body_end") < timeline.index("seen_end")
    assert timeline.index("seen_end") < timeline.index("ok_start")


async def test_working_cancellation_cleans_up_pending_seen_task():
    wire = Wire()
    seen_started = asyncio.Event()
    seen_cancelled = asyncio.Event()

    async def hook(method):
        if isinstance(method, SetMessageReaction):
            seen_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                seen_cancelled.set()
                raise
        return None

    wire.hook = hook
    bot = Bot("123456:local-test", session=wire)
    msg = _message()
    in_body = asyncio.Event()

    async def run():
        async with status.working(bot, msg):
            in_body.set()
            await asyncio.Future()

    task = asyncio.create_task(run())
    await in_body.wait()
    assert seen_started.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert seen_cancelled.is_set()


# ---------------------------------------------------------------------------
# 2. Messenger.show with defer_deletes & concurrent post-send cleanup
# ---------------------------------------------------------------------------


async def test_messenger_defer_deletes_collects_previous_and_preserves_default():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    chat = StubChat(live_by_user={10: 4001})
    messenger = Messenger(chat)

    # With defer_deletes: previous card ID is returned instead of awaited immediately.
    deletes: list[int] = []
    await messenger.show(bot, 10, 10, Outcome((_card(),), saved=True), defer_deletes=deletes)
    assert deletes == [4001]
    assert wire.of(DeleteMessage) == []

    # Without defer_deletes (default): deletes immediately as before.
    await messenger.show(bot, 10, 10, Outcome((_card(),), saved=True))
    deleted = wire.of(DeleteMessage)
    assert len(deleted) == 1 and deleted[0].message_id == 5000


async def test_handlers_run_delete_and_finish_concurrently_with_reaction_last():
    wire = Wire()
    delete_in_flight = asyncio.Event()
    finish_in_flight = asyncio.Event()
    both_concurrent = False

    async def hook(method):
        nonlocal both_concurrent
        if isinstance(method, DeleteMessage):
            delete_in_flight.set()
            await asyncio.wait_for(finish_in_flight.wait(), timeout=1.0)
            both_concurrent = True
        elif isinstance(method, SetMessageReaction) and method.reaction and method.reaction[0].emoji == status.SAVED:
            finish_in_flight.set()
            await asyncio.wait_for(delete_in_flight.wait(), timeout=1.0)
            both_concurrent = True
        return None

    wire.hook = hook
    bot = Bot("123456:local-test", session=wire)
    chat = StubChat(live_by_user={10: 4999})
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat,
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=FakeSpeech(),
        zone=MOSCOW,
        clock=lambda: NOW,
    )

    await dp.feed_update(bot, _text_update(1))
    assert both_concurrent is True
    assert wire.of(DeleteMessage)[0].message_id == 4999
    assert isinstance(wire.calls[0], SetMessageReaction)
    assert wire.calls[0].reaction[0].emoji == status.SEEN
    assert isinstance(wire.calls[-1], SetMessageReaction)
    assert wire.calls[-1].reaction[0].emoji == status.SAVED


# ---------------------------------------------------------------------------
# 3. CoachStream: throttling, RetryAfter, CHUNK cap, finalize, lock
# ---------------------------------------------------------------------------


async def test_coach_stream_ignores_empty_and_returns_false_when_unstarted():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [0.0]
    stream = CoachStream(bot, chat_id=10, clock=lambda: now[0])

    await stream.on_chunk("")
    await stream.on_chunk("   \n\t ")
    assert stream.started is False
    assert await stream.finalize("Короткий ответ") is False
    assert wire.calls == []


async def test_coach_stream_thresholds_and_throttling():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [0.0]
    stream = CoachStream(
        bot, chat_id=10, min_initial_chars=40, min_delta_chars=40, edit_interval=0.9,
        clock=lambda: now[0],
    )

    # Below initial char threshold and interval -> does not send yet.
    await stream.on_chunk("Коротко")
    assert not stream.started and wire.calls == []

    # Reaches initial threshold -> sends first message.
    first = "П" * 45
    await stream.on_chunk(first)
    assert stream.started and stream.message_id == 5000
    assert len(wire.of(SendMessage)) == 1
    assert wire.of(SendMessage)[0].parse_mode is None

    # Too soon (< 0.9s) even with large delta -> throttled.
    now[0] = 0.5
    await stream.on_chunk(first + "Б" * 60)
    assert wire.of(EditMessageText) == []

    # Enough time elapsed, but delta < 40 chars -> throttled.
    now[0] = 1.0
    await stream.on_chunk(first + "Б" * 20)
    assert wire.of(EditMessageText) == []

    # Both time >= 0.9s and delta >= 40 chars -> edits!
    second = first + "Б" * 60
    await stream.on_chunk(second)
    edits = wire.of(EditMessageText)
    assert len(edits) == 1 and edits[0].message_id == 5000 and edits[0].text == second
    assert edits[0].parse_mode is None

    # Finalize with identical text skips redundant edit.
    assert await stream.finalize(second) is True
    assert len(wire.of(EditMessageText)) == 1


async def test_coach_stream_flushes_short_initial_text_after_interval():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [10.0]
    stream = CoachStream(
        bot, chat_id=10, min_initial_chars=40, edit_interval=0.9, clock=lambda: now[0]
    )

    await stream.on_chunk("Да,")
    assert not stream.started
    now[0] = 10.95
    await stream.on_chunk("Да, отлично!")
    assert stream.started
    assert wire.of(SendMessage)[0].text == "Да, отлично!"


async def test_coach_stream_handles_retry_after_and_bad_request_safely(caplog):
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [0.0]
    fail_mode = ["none"]

    async def hook(method):
        if isinstance(method, EditMessageText):
            if fail_mode[0] == "retry":
                raise TelegramRetryAfter(method=method, message="PRIVATE SECRET", retry_after=3)
            if fail_mode[0] == "not_modified":
                raise TelegramBadRequest(method=method, message="Bad Request: message is not modified")
            if fail_mode[0] == "api_error":
                raise TelegramAPIError(method=method, message="PRIVATE SECRET")
        return None

    wire.hook = hook
    stream = CoachStream(
        bot, chat_id=10, min_initial_chars=10, min_delta_chars=10, edit_interval=0.9,
        clock=lambda: now[0],
    )

    with caplog.at_level(logging.INFO, logger="gym.presentation.telegram.streaming"):
        await stream.on_chunk("А" * 15)
        assert stream.started

        fail_mode[0] = "retry"
        now[0] = 1.0
        await stream.on_chunk("А" * 35)  # triggers TelegramRetryAfter(3) -> pauses until 4.0

        # Still paused at t=2.0 and t=3.9 -> no edit attempts!
        fail_mode[0] = "none"
        before = len(wire.of(EditMessageText))
        now[0] = 2.0
        await stream.on_chunk("А" * 55)
        now[0] = 3.9
        await stream.on_chunk("А" * 75)
        assert len(wire.of(EditMessageText)) == before

        # Pause expired at t=4.0 -> resumes editing cleanly!
        now[0] = 4.0
        await stream.on_chunk("А" * 95)
        assert len(wire.of(EditMessageText)) == before + 1

        # "not modified" is ignored cleanly.
        fail_mode[0] = "not_modified"
        now[0] = 5.0
        await stream.on_chunk("А" * 120)

        # Finalize succeeds with final text.
        fail_mode[0] = "none"
        assert await stream.finalize("А" * 130) is True
        assert wire.of(EditMessageText)[-1].text == "А" * 130

    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "PRIVATE" not in logged and "SECRET" not in logged


async def test_coach_stream_caps_at_chunk_limit_and_splits_overflow_on_finalize():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [0.0]
    stream = CoachStream(
        bot, chat_id=10, min_initial_chars=40, min_delta_chars=40, edit_interval=0.9,
        clock=lambda: now[0],
    )

    await stream.on_chunk("А" * 100)
    assert len(wire.of(SendMessage)) == 1

    # Exceeding CHUNK - 100 stops further edits until finalize.
    now[0] = 1.0
    await stream.on_chunk("А" * (STREAM_LIMIT + 50))
    now[0] = 2.0
    await stream.on_chunk("А" * (CHUNK + 500))
    assert wire.of(EditMessageText) == []

    # Finalize edits message 1 to parts[0] (<= CHUNK) and sends overflow parts[1:]!
    part1 = "\n".join(["Совет " + "а" * 70] * 40)
    part2 = "\n".join(["Дополнение " + "б" * 70] * 30)
    full = part1 + "\n" + part2
    assert len(full) > CHUNK

    assert await stream.finalize(full) is True
    edits = wire.of(EditMessageText)
    sent = wire.of(SendMessage)
    assert len(edits) == 1 and edits[0].message_id == 5000 and len(edits[0].text) <= CHUNK
    assert len(sent) == 2 and all(m.parse_mode is None for m in sent)
    delivered = edits[0].text + "\n" + sent[1].text
    assert delivered.replace("\n", "") == full.replace("\n", "")


async def test_coach_stream_finalize_returns_false_on_edit_failure():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)

    async def hook(method):
        if isinstance(method, EditMessageText):
            raise TelegramBadRequest(method=method, message="Bad Request: message to edit not found")
        return None

    wire.hook = hook
    stream = CoachStream(bot, chat_id=10, min_initial_chars=10)
    await stream.on_chunk("Начало ответа тренера")
    assert stream.started
    assert await stream.finalize("Полный ответ тренера") is False


async def test_coach_stream_serializes_concurrent_chunks():
    wire = Wire()
    active_edits = 0
    max_concurrent = 0

    async def hook(method):
        nonlocal active_edits, max_concurrent
        if isinstance(method, (SendMessage, EditMessageText)):
            active_edits += 1
            max_concurrent = max(max_concurrent, active_edits)
            await asyncio.sleep(0.01)
            active_edits -= 1
        return None

    wire.hook = hook
    bot = Bot("123456:local-test", session=wire)
    stream = CoachStream(bot, chat_id=10, min_initial_chars=10, min_delta_chars=10, edit_interval=0.0)

    await asyncio.gather(
        stream.on_chunk("А" * 20),
        stream.on_chunk("А" * 40),
        stream.on_chunk("А" * 60),
    )
    assert max_concurrent == 1


# ---------------------------------------------------------------------------
# 4. ChatHandlers: early mixed view delivery, streaming, dedupe, backward compat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_early_in_outcome", [True, False])
async def test_early_mixed_view_sends_card_and_ok_before_slow_coach_and_streams_cleanly(
    include_early_in_outcome: bool,
):
    wire = Wire()
    card_and_ok_ready = asyncio.Event()
    release_coach = asyncio.Event()
    card = _card("Жим лёжа", reps=10)
    coach_partial = "Отличный рабочий подход! По твоему дневнику видно хороший прогресс в жиме"
    coach_final = coach_partial + " — на следующей тренировке можешь пробовать 62,5 кг."

    chat = StubChat(live_by_user={10: 4990})

    async def handle_mixed(
        update_id, user_id, text, today, *, source="text", transcript=None,
        skip_replay=False, on_early_view=None, on_coach_chunk=None,
    ):
        assert on_early_view is not None
        assert on_coach_chunk is not None
        await on_early_view(card, True)
        card_and_ok_ready.set()
        await release_coach.wait()
        await on_coach_chunk(coach_partial)
        views = (card, MessageView(coach_final)) if include_early_in_outcome else (MessageView(coach_final),)
        return Outcome(views, saved=True)

    chat.text_fn = handle_mixed
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat,
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=FakeSpeech(),
        zone=MOSCOW,
        clock=lambda: NOW,
    )

    task = asyncio.create_task(dp.feed_update(bot, _text_update(101, text="жим 60 10, как прогресс?")))
    await asyncio.wait_for(card_and_ok_ready.wait(), timeout=1.0)

    # BEFORE the slow coach finishes, user already has the card, old card deleted, and 👌!
    assert not task.done()
    sent_so_far = wire.of(SendMessage)
    assert len(sent_so_far) == 1 and "Жим лёжа" in sent_so_far[0].text
    assert [d.message_id for d in wire.of(DeleteMessage)] == [4990]
    reactions_so_far = [r.reaction[0].emoji if r.reaction else None for r in wire.of(SetMessageReaction)]
    assert reactions_so_far == [status.SEEN, status.SAVED]

    # Now let the slow coach stream and finish.
    release_coach.set()
    await task

    # Exactly 2 SendMessages total: 1 journal card + 1 streamed coach message (NO duplicates!).
    sent = wire.of(SendMessage)
    assert len(sent) == 2
    assert "Жим лёжа" in sent[0].text and sent[0].parse_mode == "HTML"
    assert sent[1].text == coach_partial and sent[1].parse_mode is None

    # Streamed coach message (id=5001, after card id=5000) was finalized via edit to complete text.
    edits = wire.of(EditMessageText)
    assert len(edits) == 1 and edits[0].message_id == 5001
    assert edits[0].text == coach_final and edits[0].parse_mode is None

    # 👌 reaction was preserved (never cleared or redundantly re-sent).
    final_reactions = [r.reaction[0].emoji if r.reaction else None for r in wire.of(SetMessageReaction)]
    assert final_reactions == [status.SEEN, status.SAVED]


async def test_early_unsaved_view_keeps_seen_until_coach_finishes_then_clears():
    wire = Wire()
    early_done = asyncio.Event()
    release_coach = asyncio.Event()
    day_card = CardView(date=TODAY, today=TODAY)
    chat = StubChat(live_by_user={10: 4980})

    async def handle_day_and_coach(
        update_id, user_id, text, today, *, source="text", transcript=None,
        skip_replay=False, on_early_view=None, on_coach_chunk=None,
    ):
        await on_early_view(day_card, False)
        early_done.set()
        await release_coach.wait()
        return Outcome((day_card, MessageView("Ответ тренера")), saved=False)

    chat.text_fn = handle_day_and_coach
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )

    task = asyncio.create_task(dp.feed_update(bot, _text_update(104)))
    await asyncio.wait_for(early_done.wait(), timeout=1.0)
    # Day card sent & old card deleted immediately, while 👀 stays active during coach work.
    assert len(wire.of(SendMessage)) == 1
    assert [d.message_id for d in wire.of(DeleteMessage)] == [4980]
    assert [r.reaction[0].emoji if r.reaction else None for r in wire.of(SetMessageReaction)] == [
        status.SEEN
    ]

    release_coach.set()
    await task
    assert len(wire.of(SendMessage)) == 2
    assert wire.of(SendMessage)[1].text == "Ответ тренера"
    assert isinstance(wire.calls[-1], SetMessageReaction) and wire.calls[-1].reaction == []


async def test_coach_only_long_non_streaming_answer_preserves_telegram_contract():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    answer = "\n".join(["Совет **номер** " + "а" * 80] * 60)
    chat = StubChat()

    async def handle_coach(update_id, user_id, text, today, **kwargs):
        await asyncio.sleep(0.002)
        return Outcome((MessageView(answer),), saved=False)

    chat.text_fn = handle_coach
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )

    await dp.feed_update(bot, _text_update(105, text="как прогрессировать?", message_id=91))
    assert isinstance(wire.calls[0], SetMessageReaction)
    assert wire.calls[0].reaction[0].emoji == status.SEEN and wire.calls[0].message_id == 91
    assert any(isinstance(c, SendChatAction) and c.action == "typing" for c in wire.calls)
    parts = wire.of(SendMessage)
    assert len(parts) == 2 and all(p.parse_mode is None for p in parts)
    assert "".join(p.text for p in parts).replace("\n", "") == answer.replace("\n", "")
    assert isinstance(wire.calls[-1], SetMessageReaction) and wire.calls[-1].reaction == []
    assert wire.of(DeleteMessage) == []


async def test_coach_stream_finalize_edit_failure_falls_back_to_messenger():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)

    async def hook(method):
        if isinstance(method, EditMessageText):
            raise TelegramBadRequest(method=method, message="Bad Request: message to edit not found")
        return None

    wire.hook = hook
    chat = StubChat()
    partial = "Первая часть ответа тренера, достаточно длинная для старта стрима"
    final = partial + " и важное завершение совета."

    async def handle_coach(
        update_id, user_id, text, today, *, on_coach_chunk=None, **kwargs
    ):
        await on_coach_chunk(partial)
        return Outcome((MessageView(final),), saved=False)

    chat.text_fn = handle_coach
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )

    await dp.feed_update(bot, _text_update(106, text="подскажи по технике"))
    sent = wire.of(SendMessage)
    assert [m.text for m in sent] == [partial, final]
    assert isinstance(wire.calls[-1], SetMessageReaction) and wire.calls[-1].reaction == []


async def test_early_mixed_ok_waits_for_slow_seen_reaction():
    wire = Wire()
    seen_started = asyncio.Event()
    release_seen = asyncio.Event()
    timeline: list[str] = []

    async def hook(method):
        if isinstance(method, SetMessageReaction):
            emoji = method.reaction[0].emoji if method.reaction else None
            if emoji == status.SEEN:
                timeline.append("seen_start")
                seen_started.set()
                await release_seen.wait()
                timeline.append("seen_end")
            elif emoji == status.SAVED:
                timeline.append("ok_start")
        elif isinstance(method, SendMessage):
            timeline.append("send_card")
        return None

    wire.hook = hook
    chat = StubChat()
    card_sent = asyncio.Event()

    async def handle_mixed(
        update_id, user_id, text, today, *, source="text", transcript=None,
        skip_replay=False, on_early_view=None, on_coach_chunk=None,
    ):
        async def release_soon():
            await seen_started.wait()
            while "send_card" not in timeline:
                await asyncio.sleep(0.001)
            card_sent.set()
            await asyncio.sleep(0.005)
            # Card is already sent, but 👌 must still wait for 👀 to finish!
            assert "ok_start" not in timeline
            release_seen.set()

        releaser = asyncio.create_task(release_soon())
        await on_early_view(_card(), True)
        await releaser
        return Outcome((MessageView("Готово"),), saved=True)

    chat.text_fn = handle_mixed
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )
    await dp.feed_update(bot, _text_update(102))

    assert card_sent.is_set()
    assert timeline.index("send_card") < timeline.index("seen_end")
    assert timeline.index("seen_end") < timeline.index("ok_start")


async def test_stream_coach_disabled_skips_chunk_callback():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    chat = StubChat()
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat,
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=FakeSpeech(),
        zone=MOSCOW,
        clock=lambda: NOW,
        stream_coach=False,
    )

    await dp.feed_update(bot, _text_update(103))
    assert len(chat.handle_text_calls) == 1
    assert chat.handle_text_calls[0]["on_coach_chunk"] is None


async def test_handlers_compatible_with_legacy_handle_text_signature():
    """Handlers still work when ChatService.handle_text only accepts source & transcript."""
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    received: list[tuple] = []

    class LegacyChat:
        async def replay(self, update_id, user_id, today):
            return None

        async def swap_live_message(self, user_id, message_id):
            return None

        async def handle_text(
            self, update_id, user_id, text, today, *, source="text", transcript=None
        ):
            received.append((update_id, user_id, text, source, transcript))
            return Outcome((_card(),), saved=True)

    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=LegacyChat(),
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=FakeSpeech("присед 100 на 5"),
        zone=MOSCOW,
        clock=lambda: NOW,
    )
    await dp.feed_update(bot, _text_update(201, text="жим 60 12"))
    await dp.feed_update(bot, _voice_update(202))
    assert received == [
        (201, 10, "жим 60 12", "text", None),
        (202, 10, "присед 100 на 5", "voice", "присед 100 на 5"),
    ]


# ---------------------------------------------------------------------------
# 5. Voice: skip_replay=True after replay() miss, and no STT on redelivery
# ---------------------------------------------------------------------------


async def test_on_voice_passes_skip_replay_true_and_skips_stt_on_redelivery():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    speech = FakeSpeech("жим 70 на 8")
    chat = StubChat()
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat,
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=speech,
        zone=MOSCOW,
        clock=lambda: NOW,
    )

    # First delivery: replay misses -> transcribes -> calls handle_text with skip_replay=True.
    await dp.feed_update(bot, _voice_update(301))
    assert speech.calls == 1
    assert len(wire.of(GetFile)) == 1
    assert len(chat.handle_text_calls) == 1
    call = chat.handle_text_calls[0]
    assert call["source"] == "voice"
    assert call["transcript"] == "жим 70 на 8"
    assert call["skip_replay"] is True
    assert call["on_early_view"] is not None
    assert call["on_coach_chunk"] is not None

    # Redelivery: replay hits -> does NOT call GetFile, STT, or handle_text!
    chat.replay_result = Outcome((_card(),), saved=False)
    await dp.feed_update(bot, _voice_update(301))
    assert speech.calls == 1
    assert len(wire.of(GetFile)) == 1
    assert len(chat.handle_text_calls) == 1


# ---------------------------------------------------------------------------
# 6. Non-blocking callback answer & multi-user concurrency via build_dispatcher
# ---------------------------------------------------------------------------


async def test_on_button_answers_callback_non_blocking():
    wire = Wire()
    answer_started = asyncio.Event()
    release_answer = asyncio.Event()
    action_ran_while_answering = False

    async def hook(method):
        if isinstance(method, AnswerCallbackQuery):
            answer_started.set()
            await release_answer.wait()
        return None

    wire.hook = hook
    chat = StubChat()

    async def action_fn(update_id, user_id, action, today, *, source="button"):
        nonlocal action_ran_while_answering
        action_ran_while_answering = answer_started.is_set() and not release_answer.is_set()
        release_answer.set()
        return Outcome((_card(),))

    chat.action_fn = action_fn
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )

    await dp.feed_update(bot, _callback_update(401))
    assert action_ran_while_answering is True
    assert len(wire.of(AnswerCallbackQuery)) == 1
    assert len(wire.of(EditMessageText)) == 1


async def test_build_dispatcher_allows_concurrent_distinct_users():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    chat = StubChat()
    u1_entered = asyncio.Event()
    u2_entered = asyncio.Event()

    async def concurrent_text(update_id, user_id, text, today, **kwargs):
        if user_id == 101:
            u1_entered.set()
            await asyncio.wait_for(u2_entered.wait(), timeout=1.0)
        elif user_id == 202:
            u2_entered.set()
            await asyncio.wait_for(u1_entered.wait(), timeout=1.0)
        return Outcome((_card(),), saved=True)

    chat.text_fn = concurrent_text
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat,
        access=AllowAllAccess(),
        programs=DummyPrograms(),
        speech=FakeSpeech(),
        zone=MOSCOW,
        clock=lambda: NOW,
    )

    await asyncio.gather(
        dp.feed_update(bot, _text_update(501, user_id=101, message_id=1)),
        dp.feed_update(bot, _text_update(502, user_id=202, message_id=2)),
    )
    assert u1_entered.is_set() and u2_entered.is_set()


async def test_stream_cleans_up_orphaned_partial_message_on_coach_error_and_exception():
    # 1. CoachError after partial streaming returns live=True failure view -> delete orphaned partial msg.
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    chat = StubChat()

    async def partial_then_error(update_id, user_id, text, today, **kwargs):
        await kwargs["on_coach_chunk"]("Начало ответа тренера, который сейчас оборвётся...")
        return Outcome((MessageView("Тренер сейчас не отвечает.", live=True),), saved=False)

    chat.text_fn = partial_then_error
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW, stream_coach=True,
    )
    await dp.feed_update(bot, _text_update(951, text="как прогресс?"))
    sent = wire.of(SendMessage)
    deleted = wire.of(DeleteMessage)
    assert len(sent) == 2
    assert sent[0].text.startswith("Начало ответа")
    assert sent[1].text == "Тренер сейчас не отвечает."
    assert any(d.message_id == 5000 for d in deleted)

    # 2. Unhandled exception after partial streaming -> delete orphaned partial msg before propagating.
    wire2 = Wire()
    bot2 = Bot("123456:local-test", session=wire2)
    chat2 = StubChat()

    async def partial_then_crash(update_id, user_id, text, today, **kwargs):
        await kwargs["on_coach_chunk"]("Сломанный стрим, который не должен зависнуть в чате...")
        raise RuntimeError("db boom")

    chat2.text_fn = partial_then_crash
    dp2 = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=chat2, access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW, stream_coach=True,
    )
    await dp2.feed_update(bot2, _text_update(952, text="как прогресс?"))
    sent2 = wire2.of(SendMessage)
    deleted2 = wire2.of(DeleteMessage)
    assert sent2[0].text.startswith("Сломанный стрим")
    assert any(d.message_id == 5000 for d in deleted2)


async def test_coach_stream_turn2_updates_even_if_shorter_than_turn1_preamble():
    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    now = [0.0]
    stream = CoachStream(
        bot, chat_id=10, min_initial_chars=20, min_delta_chars=40, edit_interval=0.5,
        clock=lambda: now[0],
    )
    await stream.on_chunk("П" * 80)
    assert len(wire.of(SendMessage)) == 1
    now[0] = 1.0
    await stream.on_chunk("Итоговый короткий ответ тренера.")
    edits = wire.of(EditMessageText)
    assert len(edits) == 1
    assert edits[0].text == "Итоговый короткий ответ тренера."


# ---------------------------------------------------------------------------
# Typing is only for turns that may wait for a model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action, delay, typing", [
    (ListDays(), 0.05, False),
    (ChooseOption("abc", 0), 0.0, False),
    (ChooseOption("abc", 0), 0.05, True),
])
async def test_buttons_show_typing_only_for_a_slow_answer(monkeypatch, action, delay, typing):
    monkeypatch.setattr(handlers, "CHOICE_TYPING_DELAY", 0.01)
    monkeypatch.setattr(handlers, "decode", lambda data: action)

    class Chat(StubChat):
        async def handle_action(self, *args, **kwargs):
            await asyncio.sleep(delay)
            return Outcome(())

    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=Chat(), access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )
    await dp.feed_update(bot, _callback_update(301))
    assert bool(wire.of(SendChatAction)) is typing


async def test_menu_commands_never_show_typing():
    class Chat(StubChat):
        async def handle_action(self, *args, **kwargs):
            await asyncio.sleep(0.02)
            return Outcome((MessageView("ok"),))

    wire = Wire()
    bot = Bot("123456:local-test", session=wire)
    dp = build_dispatcher(
        shares=DummyShares(),
        heatmaps=DummyShares(),
        chat=Chat(), access=AllowAllAccess(), programs=DummyPrograms(),
        speech=FakeSpeech(), zone=MOSCOW, clock=lambda: NOW,
    )
    await dp.feed_update(bot, _text_update(302, text="/today"))
    assert len(wire.of(SendMessage)) == 1
    assert not wire.of(SendChatAction)
