"""Feed Telegram updates to aiogram against PostgreSQL with only wire transports replaced."""

import itertools
import json
import secrets
import subprocess
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx
import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, GetFile, SendMessage
from aiogram.types import File, Update
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.access import Access
from gym.ai import AI
from gym.config import Settings, database_url
from gym.db import Event
from gym.dialog import DialogService
from gym.telegram import build_dispatcher
from gym.domain import DomainService

FIRST = "Жим у окна. 60 на 12, потом 70 на 10 и на 8. Последний тяжёлый, один в запасе. В следующий раз хочу девять"
COPY = "Всё как тогда, в последнем сделал девять"
EDIT = "В последнем восемь"


def item(kg=None, reps=None, load_kind=None, position=None, rir=None, note=None):
    return dict(position=position, kg=kg, reps=reps, load_kind=load_kind, rir=rir, note=note)


def command(action, station=None, sets=(), session_note=None, next_time=None, question=None, training_date=None):
    return dict(
        action=action,
        training_date=training_date,
        station=station,
        sets=list(sets),
        session_note=session_note,
        next_time=next_time,
        question=question,
    )


class TelegramSession(BaseSession):
    def __init__(self):
        super().__init__()
        self.sent = []
        self.downloads = []
        self.voice = b""
        self.fail_send = False

    async def close(self):
        pass

    async def make_request(self, bot, method, timeout=None):
        if isinstance(method, GetFile):
            self.downloads.append(method.file_id)
            return File(file_id=method.file_id, file_unique_id="unique", file_path="voices/1.oga")
        if isinstance(method, AnswerCallbackQuery):
            return True
        assert isinstance(method, SendMessage)
        if self.fail_send:
            self.fail_send = False
            raise OSError("test transmission failed")
        self.sent.append(method)
        return True

    async def stream_content(self, url, **kwargs):
        assert url.endswith("/voices/1.oga")
        for start in range(0, len(self.voice), 65_536):
            yield self.voice[start : start + 65_536]


@pytest.fixture(scope="session")
def ogg():
    # A tenth of a second of mono silence at 16 kHz, encoded as a Telegram voice.
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-threads",
            "1",
            "-c:a",
            "libopus",
            "-f",
            "ogg",
            "pipe:1",
        ],
        input=bytes(3200),
        timeout=30,
    )


class Conversation:
    def __init__(self, sessions, ai, telegram, providers):
        self.sessions, self.ai, self.telegram, self.providers = sessions, ai, telegram, providers
        self.bot = Bot(token="123456:dummy-local-test", session=telegram)
        self.owner = secrets.randbelow(10**14) + 10**12
        self.ids = itertools.count(secrets.randbelow(10**15))
        self.now = datetime(2026, 1, 5, 20, 59, tzinfo=timezone.utc)
        self.access = Access(sessions, frozenset({self.owner}))
        self.restart()

    def restart(self):
        service = DialogService(self.sessions, self.ai)
        self.dp = build_dispatcher(
            service, self.ai, ZoneInfo("Europe/Moscow"), self.access, lambda: self.now
        )

    async def send(
        self, text=None, data=None, voice=None, owner=None, uid=None, group=False, inaccessible=False
    ):
        owner = owner or self.owner
        uid = next(self.ids) if uid is None else uid
        user = {"id": owner, "is_bot": False, "first_name": "А"}
        msg = {
            "chat": {"id": -100 if group else owner, "type": "group" if group else "private"},
            "date": int(self.now.timestamp()),
            "from": user,
            "message_id": uid % 2**30,
        }
        if data is not None:
            msg["date"] -= 86400
            if inaccessible:
                # Telegram sends only chat, id and date=0 when the bot cannot read the message.
                msg = {"chat": msg["chat"], "message_id": msg["message_id"], "date": 0}
            body = {
                "callback_query": {
                    "id": str(uid),
                    "from": user,
                    "chat_instance": "chat",
                    "data": data,
                    "message": msg,
                }
            }
        else:
            if voice is None:
                msg["text"] = text
            else:
                msg["voice"] = dict(file_id="file", file_unique_id="unique", duration=1) | voice
            body = {"message": msg}
        previous = len(self.telegram.sent)
        await self.dp.feed_update(self.bot, Update.model_validate({"update_id": uid, **body}))
        return self.telegram.sent[-1] if len(self.telegram.sent) > previous else None

    async def cards(self, owner=None):
        async with self.sessions() as session:
            return await DomainService(session).history(owner or self.owner)

    async def events(self):
        async with self.sessions() as session:
            return list(
                await session.scalars(
                    select(Event).where(Event.user_id == self.owner).order_by(Event.id)
                )
            )

    @staticmethod
    def button(reply, label):
        return next(
            b.callback_data
            for row in reply.reply_markup.inline_keyboard
            for b in row
            if b.text == label
        )


@pytest.fixture
async def chat(ogg):
    settings = Settings.load()
    telegram = TelegramSession()
    telegram.voice = ogg
    calls = {
        "voice": 0,
        "texts": [],
        "transcript": FIRST,
        "fail_stt": False,
        "answers": {
            FIRST: command(
                "append",
                "Жим у окна",
                [item(60, 12, "kg"), item(70, 10, "kg"), item(70, 8, "kg", rir=1, note="тяжёлый")],
                next_time="Девять повторов",
            ),
            COPY: command("repeat", sets=[item(reps=9, position=-1)]),
            EDIT: command("edit", sets=[item(reps=8, position=-1)]),
        },
    }

    def transport(request):
        if request.url.path.endswith("/audio/transcriptions"):
            calls["voice"] += 1
            if calls["fail_stt"]:
                raise httpx.ReadTimeout("test timeout")
            return httpx.Response(200, json={"text": calls["transcript"]})
        message = json.loads(json.loads(request.content)["messages"][1]["content"])
        calls["texts"].append(message["text"])
        answer = calls["answers"][message["text"]]
        content = json.dumps({"commands": answer if isinstance(answer, list) else [answer]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}]
            },
        )

    engine = create_async_engine(database_url())
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as http:
            yield Conversation(
                async_sessionmaker(engine, expire_on_commit=False),
                AI(http, settings),
                telegram,
                calls,
            )
    finally:
        await engine.dispose()
