import asyncio
import json
import signal
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from gym.config import database_url


OWNER = 987654321
MIGRATION_CONFIG = Config(str(PROJECT_ROOT / "alembic.ini"))
MIGRATION_CONFIG.set_main_option("script_location", str(PROJECT_ROOT / "alembic"))
MIGRATION_HEAD = ScriptDirectory.from_config(MIGRATION_CONFIG).get_current_head()


def operation(kg, reps, exercise=None):
    return {
        "action": "add",
        "exercise": exercise,
        "date": None,
        "sets": [{
            "position": None, "kg": kg, "reps": reps, "load": "kg",
            "rir": None, "note": None, "is_warmup": False,
        }],
        "session_note": None,
        "plan": None,
    }


def understood(operations=(), question=None):
    return {"operations": list(operations), "coach": False, "question": question, "options": []}


ASK = understood(question="Сколько повторов?")


async def serve():
    from aiohttp import web

    engine = create_async_engine(database_url())
    updates = asyncio.Queue()
    sent, startup_versions = [], []

    async def health(request):
        return web.json_response({"ok": True})

    async def inject(request):
        updates.put_nowait(await request.json())
        return web.json_response({"ok": True})

    async def state(request):
        return web.json_response({"sent": sent, "startup_versions": startup_versions})

    async def telegram(request):
        method = request.match_info["method"]
        data = await request.post()
        if method == "getMe":
            async with engine.connect() as connection:
                version = (
                    await connection.execute(text("SELECT version_num FROM alembic_version"))
                ).scalar_one()
            assert version == MIGRATION_HEAD, "bot started before migration completed"
            startup_versions.append(version)
            result = {
                "id": 123456,
                "is_bot": True,
                "first_name": "Smoke",
                "username": "gym_smoke_bot",
                # Capability flags that aiogram requires in every getMe answer.
                "allows_users_to_create_topics": False,
                "can_connect_to_business": False,
                "can_join_groups": False,
                "can_manage_bots": False,
                "can_read_all_group_messages": False,
                "has_main_web_app": False,
                "has_topics_enabled": False,
                "has_topic_sidebar": False,
                "needs_inline_query_location": False,
                "supports_guest_queries": False,
                "supports_inline_queries": False,
                "supports_join_request_queries": False,
            }
        elif method == "getUpdates":
            try:
                result = [await asyncio.wait_for(updates.get(), timeout=2)]
            except TimeoutError:
                result = []
        elif method == "sendMessage":
            sent.append(str(data["text"]))
            result = {
                "message_id": len(sent),
                "date": int(time.time()),
                "chat": {"id": int(data["chat_id"]), "type": "private"},
                "text": sent[-1],
            }
        elif method in ("setMyCommands", "setMessageReaction", "sendChatAction", "deleteMessage"):
            result = True
        else:
            raise AssertionError(f"unexpected Telegram method: {method}")
        return web.json_response({"ok": True, "result": result})

    async def completion(request):
        body = await request.json()
        assert body["response_format"]["json_schema"]["strict"] is True
        payload = json.loads(body["messages"][1]["content"])
        phrase, pending = payload["message"], payload["context"].get("pending")
        if phrase in ("8 повторов", "6 повторов"):
            # The open question survived restarts: its message comes back as context.
            kg = {"8 повторов": 70, "6 повторов": 80}[phrase]
            assert pending["messages"] == [f"{kg} кг"], pending
            answer = understood([operation(kg, int(phrase.split()[0]))])
        else:
            answer = {
                "Жим сидя 60 на 10": understood([operation(60, 10, "Жим сидя")]),
                "70 кг": ASK,
                "80 кг": ASK,
            }[phrase]
        return web.json_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(answer, ensure_ascii=False)},
                    }
                ]
            }
        )

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_post("/control/update", inject)
    app.router.add_get("/control/state", state)
    app.router.add_post("/bot{token}/{method}", telegram)
    app.router.add_post("/v1/chat/completions", completion)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", 8080).start()
    stopped = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, stopped.set)
    try:
        await stopped.wait()
    finally:
        await runner.cleanup()
        await engine.dispose()


async def bot():
    # Configure the Telegram HTTP boundary before importing the real entry point.
    import aiogram
    from aiogram.client.session.aiohttp import AiohttpSession
    from aiogram.client.telegram import TelegramAPIServer

    real_bot = aiogram.Bot

    class LocalBot(real_bot):
        def __init__(self, token, **kwargs):
            kwargs["session"] = AiohttpSession(
                api=TelegramAPIServer.from_base("http://smoke-wire:8080")
            )
            super().__init__(token, **kwargs)

    aiogram.Bot = LocalBot
    from gym.bot import main

    await main()


def control(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        "http://localhost:8080/control/" + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.load(response)


def wait_for(predicate, description):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        result = control("state")
        if predicate(result):
            return result
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {description}: {result}")


def send(update_id, phrase, expected):
    before = len(control("state")["sent"])
    control(
        "update",
        {
            "update_id": update_id,
            "message": {
                "message_id": update_id,
                "date": int(datetime.now(timezone.utc).timestamp()),
                "chat": {"id": OWNER, "type": "private"},
                "from": {"id": OWNER, "is_bot": False, "first_name": "Smoke"},
                "text": phrase,
            },
        },
    )
    state = wait_for(lambda value: len(value["sent"]) > before, phrase)
    assert expected in state["sent"][-1], state["sent"][-1]


async def snapshot(expected_sets, pending_message):
    engine = create_async_engine(database_url())
    try:
        async with engine.connect() as connection:
            assert (
                await connection.execute(text("SELECT version_num FROM alembic_version"))
            ).scalar_one() == MIGRATION_HEAD
            assert (await connection.execute(text("SELECT count(*) FROM users"))).scalar_one() == 1
            row = (
                (
                    await connection.execute(
                        text(
                            "SELECT sets, revision FROM entries WHERE user_id = :owner AND deleted_at IS NULL"
                        ),
                        {"owner": OWNER},
                    )
                )
                .mappings()
                .one()
            )
            assert [(item["kg"], item["reps"]) for item in row["sets"]] == expected_sets
            assert row["revision"] == len(expected_sets)
            state = (
                await connection.execute(
                    text("SELECT state FROM chat_states WHERE user_id = :owner"), {"owner": OWNER}
                )
            ).scalar_one()
            if pending_message is None:
                assert not state.get("pending")
            else:
                assert state["pending"]["messages"] == [pending_message]
            assert state["live_message_id"], "the live card is tracked for replacement"
    finally:
        await engine.dispose()


def check(phase):
    expected_starts = 2 if phase == "restarted" else 1
    state = wait_for(
        lambda value: len(value["startup_versions"]) >= expected_starts,
        "bot polling after successful migration",
    )
    assert set(state["startup_versions"]) == {MIGRATION_HEAD}
    if phase == "initial":
        send(1001, "Жим сидя 60 на 10", "60 кг × 10")
        send(1002, "70 кг", "Сколько повторов?")
        asyncio.run(snapshot([(60, 10)], "70 кг"))
    elif phase == "restarted":
        asyncio.run(snapshot([(60, 10)], "70 кг"))
        send(1003, "8 повторов", "70 кг × 8")
        send(1004, "80 кг", "Сколько повторов?")
        asyncio.run(snapshot([(60, 10), (70, 8)], "80 кг"))
    elif phase == "recreated":
        asyncio.run(snapshot([(60, 10), (70, 8)], "80 кг"))
        send(1005, "6 повторов", "80 кг × 6")
        asyncio.run(snapshot([(60, 10), (70, 8), (80, 6)], None))
    elif phase == "migrated":
        asyncio.run(snapshot([(60, 10), (70, 8), (80, 6)], None))
    else:
        raise AssertionError(phase)
    print(f"PASS: {phase}", flush=True)


if __name__ == "__main__":
    role = sys.argv[1]
    if role == "check":
        check(sys.argv[2])
    else:
        asyncio.run({"serve": serve, "bot": bot}[role]())
