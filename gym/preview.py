"""Local, credential-free demo of the real journal and trainer services.

Only the AI boundary is replaced with explicit offline examples. This is a
development preview, not a Telegram gateway or a production web application.
"""

from __future__ import annotations

import asyncio
import itertools
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from aiohttp import web
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from .config import database_url
from .dialog import DialogService
from .domain import DomainService


def command(action="append", **values):
    return dict(action=action, training_date=None, station=None, sets=[],
                session_note=None, next_time=None, question=None) | values


async def fixture_parse(text, context):
    """Small deterministic grammar for the examples shown in the demo UI."""
    normal = text.casefold().strip().replace("ё", "е")
    day = datetime.fromisoformat(context["message_date"]).date()
    target = None
    for word, days in (("позавчера", 2), ("вчера", 1)):
        if word in normal:
            target = (day - timedelta(days=days)).isoformat()
            normal = normal.replace(word, "").strip()
            break
    date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", normal)
    if date_match:
        target = date_match[0]
        normal = normal.replace(target, "").strip()
    if normal.startswith("в следующий раз"):
        return command(next_time=text, training_date=target)
    # Sparse corrections intentionally use the normal edit/confirmation flow.
    correction = re.search(r"в последнем\s+(\d+|восемь|девять|десять)", normal)
    if correction:
        count = {"восемь": 8, "девять": 9, "десять": 10}.get(correction[1])
        count = count if count is not None else int(correction[1])
        return command("edit" if context.get("edit_mode") else "append",
                       sets=[dict(position=-1, reps=count)], training_date=target)
    matches = list(re.finditer(r"(\d+(?:[.,]\d+)?)\s*(?:кг\s*)?(?:на|[xх×])\s*(\d+)", normal))
    sets = [dict(position=None, kg=float(m[1].replace(",", ".")),
                 reps=int(m[2]), load_kind="kg", rir=None, note=None) for m in matches]
    station = normal[:matches[0].start()].strip(" ,.!:;") if matches else None
    if not matches:
        weight = re.fullmatch(r"(?:еще\s+)?(\d+(?:[.,]\d+)?)\s*кг", normal)
        reps = re.fullmatch(r"(\d+)\s*повтор(?:ов|а)?", normal)
        if weight or reps:
            sets = [dict(position=None, kg=float(weight[1].replace(",", ".")) if weight else None,
                         reps=int(reps[1]) if reps else None, load_kind="kg" if weight else None)]
        elif normal in ("жим у окна", "тяга сидя", "присед", "жим", "подтягивания"):
            return command("show", station=normal.capitalize(), training_date=target)
        elif "как тогда" in normal or "повтори" in normal:
            return command("repeat", training_date=target)
        else:
            return command("clarify", question="В демо доступны примеры под чатом. Попробуйте «Жим у окна 60 на 12, 70 на 8» или запросите анализ, план или питание.")
    if station in ("еще", "потом"):
        station = None
    return command(station=station.capitalize() if station else None,
                   sets=sets, training_date=target)


class FixtureCoach:
    """Offline examples. No generated prescriptions or external AI calls."""

    async def route(self, text, context):
        normal = text.casefold()
        if any(word in normal for word in ("анализ", "аналити", "план", "питан", "калори", "белок", "похуд", "цел", "программ")):
            return "coach"
        return "journal"

    async def answer(self, text, context):
        from .trainer import TrainerAnswer

        normal = text.casefold()
        if "анализ" in normal or "аналити" in normal:
            # Use source records, never invent a baseline or progress trend.
            history = context.get("history", context.get("workouts", []))
            if history:
                days = len({card["date"] for card in history})
                sets = sum(len(card["sets"]) for card in history)
                names = ", ".join(dict.fromkeys(card["station"] for card in history))
                answer = f"В доступной истории:\nТренировочных дат: {days}\nЗаписей упражнений: {len(history)}\nПодходов: {sets}\n\nУпражнения: {names}.\n\nДля оценки прогресса сравним одно и то же упражнение за несколько дат: вес, повторы и запас повторов. Одна тренировка не показывает устойчивый тренд.\n\nЭто офлайн-пример анализа. В Telegram AI сможет разобрать вашу историю подробнее."
            else:
                answer = "В журнале пока нет тренировок. Пришлите, например, «Жим у окна 60 на 12, 70 на 8», затем запросите анализ снова. Я буду опираться на сохранённые результаты."
        elif any(word in normal for word in ("питан", "калори", "белок", "похуд")):
            answer = "Помогу с питанием под вашу цель. Чтобы составить персональный вариант, расскажите: цель, возраст, рост, вес, активность и ограничения по продуктам.\n\nПока можно начать с регулярных приёмов пищи, источника белка в каждом основном приёме, овощей и удобного питьевого режима. Точные калории без исходных данных не назначаю.\n\nЭто пример ответа без AI. Лечебное питание и состояния, требующие лечения, обсудите с врачом."
        else:
            answer = "Составлю программу на три дня. Уточните цель, опыт, доступное оборудование, длительность занятия и ограничения по здоровью.\n\nОбщий пример структуры: три тренировки на всё тело с днём отдыха между ними. На каждой — движение для ног, жим, тяга и упражнение на корпус; начните с комфортной нагрузки и запаса повторов. Подбор упражнений и объёма зависит от ваших ответов.\n\nЭто офлайн-пример. В Telegram тренер сможет адаптировать программу к вашей истории и цели."
        return TrainerAnswer(answer=answer, profile_patch={})


@dataclass
class DemoSession:
    owner: int = field(default_factory=lambda: secrets.randbits(52))
    messages: list = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def create_app(sessions, service, *, zone=None):
    zone = zone or ZoneInfo("Europe/Moscow")
    app = web.Application(client_max_size=16_384)
    visitors = {}
    ids = itertools.count(secrets.randbits(52))

    def visitor(request):
        token = request.cookies.get("gym_demo")
        if token not in visitors:
            if len(visitors) >= 256:
                raise web.HTTPServiceUnavailable(text="Демо заполнено. Перезапустите сервер.")
            token = secrets.token_urlsafe(24)
            visitors[token] = DemoSession()
        return token, visitors[token]

    def add_reply(state, reply):
        for item in reply.get("messages", [reply]):
            state.messages.append(dict(role="bot", text=item["text"], buttons=item.get("buttons", [])))
        state.messages[:] = state.messages[-100:]

    async def result(token, state):
        async with sessions() as session:
            cards = await DomainService(session).history(state.owner, limit=100)
        response = web.json_response(dict(messages=state.messages, cards=cards,
                                          today=datetime.now(zone).date().isoformat()))
        response.set_cookie("gym_demo", token, httponly=True, samesite="Strict")
        response.headers["Cache-Control"] = "no-store"
        return response

    async def index(request):
        return web.FileResponse(Path(__file__).with_name("preview.html"))

    async def state(request):
        token, state = visitor(request)
        async with state.lock:
            if not state.messages:
                add_reply(state, await service.handle_input(next(ids), state.owner, datetime.now(zone).date(), "/start"))
            return await result(token, state)

    async def message(request):
        try:
            body = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="Ожидается JSON")
        if not isinstance(body, dict) or set(body) not in ({"text"}, {"data"}):
            raise web.HTTPBadRequest(text="Передайте text или data")
        key = next(iter(body))
        value = body[key]
        limit = 4096 if key == "text" else 64
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise web.HTTPBadRequest(text="Некорректное сообщение")
        token, state = visitor(request)
        async with state.lock:
            if key == "text":
                state.messages.append(dict(role="user", text=value))
                reply = await service.handle_input(next(ids), state.owner, datetime.now(zone).date(), value)
            else:
                reply = await service.handle_callback(next(ids), state.owner, datetime.now(zone).date(), value)
            add_reply(state, reply)
            return await result(token, state)

    async def reset(request):
        token, state = visitor(request)
        async with state.lock:
            state.owner, state.messages = secrets.randbits(52), []
            add_reply(state, await service.handle_input(next(ids), state.owner, datetime.now(zone).date(), "/start"))
            return await result(token, state)

    app.router.add_get("/", index)
    app.router.add_get("/api/state", state)
    app.router.add_post("/api/message", message)
    app.router.add_post("/api/reset", reset)
    return app


async def application():
    from .trainer import TrainerService

    engine = create_async_engine(database_url(), pool_pre_ping=True)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    app = create_app(sessions, TrainerService(DialogService(sessions, fixture_parse), FixtureCoach()))

    async def cleanup(app):
        await engine.dispose()

    app.on_cleanup.append(cleanup)
    return app


if __name__ == "__main__":
    import os

    web.run_app(application(), host="0.0.0.0", port=int(os.getenv("PREVIEW_PORT", "3000")))
