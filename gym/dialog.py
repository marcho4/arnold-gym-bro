"""Private-chat conversation flow. Telegram and model calls live outside this module."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from datetime import date
import logging
import re
import secrets
from weakref import WeakValueDictionary
from typing import Any


from gym.db import ConflictError, Storage
from gym.domain import DomainError, DomainService
from gym.analytics import WorkoutReader

log = logging.getLogger(__name__)


# Plain-text answers that resolve a pending confirmation without a model call.
CONFIRM_REPLIES = {
    "confirm_repeat": {"да", "да, повторить", "подтверждаю", "нет", "отмена"},
    "confirm_delete": {"да", "да, удалить", "удалить", "подтверждаю", "нет", "отмена"},
}
CANCEL_REPLIES = {"нет", "отмена"}


def _normal(value: str) -> str:
    return " ".join(value.casefold().split())


def command_text(value: str) -> str:
    """Normalized text; a slash command loses its @bot suffix and arguments.

    Telegram deep links deliver ``/start <payload>``, and users may add words after
    a command. Neither turns the command into free text for the model.
    """
    normal = _normal(value)
    if normal.startswith("/"):
        return normal.split(" ", 1)[0].split("@", 1)[0]
    return normal


def _number(value: Any) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def _payload(command: Any) -> dict:
    if hasattr(command, "model_dump"):
        return command.model_dump(mode="json")
    if isinstance(command, dict):
        return deepcopy(command)
    raise ValueError("Parser returned an invalid command")


def _button(text: str, data: str) -> dict:
    return {"text": text, "data": data}


def _result(text: str, buttons: list | None = None) -> dict:
    return {"text": text, "buttons": buttons or []}


@dataclass
class Mutation:
    command: dict
    arguments: dict


def _training_day(value: str | None, message_day: date) -> date:
    target = date.fromisoformat(value) if value else message_day
    if target > message_day:
        raise DomainError("future_date", "Для выполненных подходов укажите сегодня или прошедшую дату.")
    return target


def _pending_date(state):
    draft = state.get("draft", {}).get("command", {})
    return draft.get("training_date") or state.get("edit", {}).get("training_date")


def _cb(day: date, op: str, card: dict | None = None, argument: int | None = None) -> str:
    value = f"g:{day:%Y%m%d}:{op}"
    if card is not None:
        return f"{value}:{card['id']}:{card['revision']}"
    return f"{value}:{argument}" if argument is not None else value


def _format_card(card: dict, title: str) -> str:
    lines = [title, card["station"]]
    for index, item in enumerate(card.get("sets", []), 1):
        load = item.get("load_kind")
        if load == "bodyweight":
            weight = "свой вес"
        else:
            suffix = {"kg_per_hand": "кг на руку", "kg_per_side": "кг на сторону"}.get(load, "кг")
            weight = f"{_number(item.get('kg'))} {suffix}"
        line = f"{item.get('position', index)}. {weight} × {item['reps']}"
        if item.get("rir") is not None:
            line += f" · RIR {item['rir']}"
        if item.get("note"):
            line += f" · {item['note']}"
        lines.append(line)
    if card.get("session_note"):
        lines.append(f"Ощущения: {card['session_note']}")
    if card.get("next_time"):
        lines.append(f"На следующий раз: {card['next_time']}")
    return "\n".join(lines)


class DialogService:
    """Return one JSON-safe reply or a messages array for a multi-exercise save.

    ``store`` is an async SQLAlchemy sessionmaker. ``parser`` is either an async
    callable or an object exposing ``parse(text, context)``. Dates are the dates
    supplied by the Telegram adapter, never inferred from the server clock.
    """

    def __init__(self, store, parser):
        self.store = store
        self.parser = parser
        self._locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()

    async def replay(self, update_id: int, owner_id: int) -> dict | None:
        async with self.store() as session:
            return await Storage(session).get_processed(update_id, owner_id)

    async def handle_input(
        self, update_id: int, owner_id: int, day: date, text: str, input_type: str = "text"
    ) -> dict:
        return await self._handle(update_id, owner_id, day, text, input_type)

    async def handle_callback(self, update_id: int, owner_id: int, day: date, data: str) -> dict:
        return await self._handle(update_id, owner_id, day, data, "button")

    async def handle_failure(self, update_id: int, owner_id: int, day: date, reason: str) -> dict:
        return await self._handle(update_id, owner_id, day, reason, "failure")

    async def _handle(self, update_id, owner_id, day, raw, input_type):
        lock = self._locks.setdefault(update_id, asyncio.Lock())
        async with lock:
            try:
                async with self.store() as session:
                    async with session.begin():
                        storage = Storage(session)
                        saved = await storage.get_processed(update_id, owner_id)
                        if saved is not None:
                            return saved
                        dialog = await storage.get_dialog(owner_id)
                        domain = DomainService(session)
                        cards = await domain.dialog_cards(owner_id, day)
                        context_day = _training_day(
                            _pending_date(dialog["state"]) if dialog["day"] == day.isoformat() else None,
                            day,
                        )
                        context_cards = (
                            cards if context_day == day
                            else await domain.dialog_cards(owner_id, context_day)
                        )
                        before = deepcopy(dialog)
                state = deepcopy(before["state"])
                command = None
                simple = input_type in ("button", "failure") or command_text(raw) in (
                    "/start",
                    "/cancel",
                    "/history",
                    "мои тренажёры",
                )
                rollover = bool(before.get("day") and str(before["day"]) != day.isoformat())
                if rollover:
                    state = {}
                pending_yesterday = rollover and (
                    before["state"].get("draft") or before["state"].get("edit")
                )
                confirmation_reply = _normal(raw) in CONFIRM_REPLIES.get(
                    state.get("draft", {}).get("kind"), ()
                )
                exact_repeat = (
                    input_type != "button"
                    and not pending_yesterday
                    and not state.get("draft")
                    and not state.get("edit")
                    and _normal(raw) in ("всё как тогда", "все как тогда", "повторить как тогда")
                )
                simple = simple or confirmation_reply or exact_repeat
                if exact_repeat:
                    command = {
                        "action": "repeat",
                        "station": None,
                        "sets": [],
                        "session_note": None,
                        "next_time": None,
                        "question": None,
                    }
                if not simple and not pending_yesterday:
                    context = self._context(state, cards, context_cards, day, context_day, raw)
                    parse = getattr(self.parser, "parse", self.parser)
                    command = _payload(await parse(raw, context))
                analysis = None
                parsed_commands = command.get("commands", [command]) if command else []
                if any(c.get("action") == "analyze" for c in parsed_commands):
                    if len(parsed_commands) != 1 or parsed_commands[0].get("sets"):
                        raise ValueError("analysis must be a standalone request")
                    analyze = getattr(self.parser, "analyze", None)
                    if analyze is None:
                        raise ValueError("analysis adapter unavailable")
                    reader = WorkoutReader(self.store, owner_id, day)
                    analysis = await analyze(raw, context, reader.query)
                async with self.store() as session:
                    async with session.begin():
                        storage = Storage(session)
                        await storage.lock_owner(owner_id)
                        saved = await storage.get_processed(update_id, owner_id)
                        if saved is not None:
                            return saved
                        current = await storage.get_dialog(owner_id)
                        domain = DomainService(session)
                        live_cards = await domain.dialog_cards(owner_id, day)
                        changed = current["version"] != before["version"] or self._versions(
                            cards
                        ) != self._versions(live_cards)
                        if not changed and context_day != day:
                            changed = self._versions(context_cards) != self._versions(
                                await domain.dialog_cards(owner_id, context_day)
                            )
                        if changed:
                            response = await self._fresh(
                                domain,
                                owner_id,
                                day,
                                current["state"],
                                "Запись уже изменилась. Показываю актуальные данные.",
                            )
                        elif pending_yesterday and not simple:
                            response = _result(
                                "Начался новый день. Незавершённый ввод сброшен. Напишите тренажёр и сегодняшние подходы заново."
                            )
                        elif analysis is not None:
                            response = _result(analysis)
                            await self._event(
                                storage, owner_id, day, update_id, "analysis_requested",
                                {"input_type": input_type},
                            )
                        else:
                            response = await self._dispatch(
                                storage,
                                domain,
                                update_id,
                                owner_id,
                                day,
                                raw,
                                input_type,
                                state,
                                live_cards,
                                command,
                            )
                        if not changed and (
                            state != current["state"] or before["day"] != day.isoformat()
                        ):
                            await storage.save_dialog(
                                owner_id, day, state, expected_version=before["version"]
                            )
                        await storage.record_processed(update_id, owner_id, response)
                        return response
            except (DomainError, ConflictError) as error:
                return await self._persist_error(update_id, owner_id, day, str(error), input_type)
            except Exception as exc:
                log.warning(
                    "processing_failed update_id=%d error=%s", update_id, type(exc).__name__
                )
                return await self._persist_error(
                    update_id,
                    owner_id,
                    day,
                    "Не удалось обработать запись. Попробуйте ещё раз.",
                    input_type,
                )

    def _versions(self, cards):
        return sorted((card["id"], card["revision"]) for card in cards)

    def _context(self, state, cards, context_cards, day, context_day, text):
        name = state.get("current_station")
        relevant = [c for c in context_cards if name and _normal(c["station"]) == _normal(name)]
        today = next((c for c in relevant if c["date"] == context_day.isoformat()), None)
        previous = next((c for c in relevant if c["date"] < context_day.isoformat()), None)

        # Only the selected station's working values are sent to the model.
        def working(card):
            if not card:
                return None
            return {key: deepcopy(card[key]) for key in ("station", "date", "sets", "revision")}

        # Match short stems so «на жиме» includes the personal «Жим у окна».
        stems = {word[:3] for word in re.findall(r"[^\W_]+", _normal(text)) if len(word) >= 3}
        names = dict.fromkeys(card["station"] for card in cards)
        relevant_names = [
            station
            for station in names
            if station == name or any(word[:3] in stems for word in _normal(station).split())
        ]
        draft = state.get("draft")
        return {
            "message_date": day.isoformat(),
            "session_date": context_day.isoformat(),
            "current_station": name,
            "current_session": working(today),
            "previous_session": working(previous),
            "draft": {k: v for k, v in draft.items() if k != "siblings"} if draft else None,
            "edit_mode": bool(state.get("edit")),
            "station_names": relevant_names,
        }

    async def _event(self, storage, owner, day, update_id, kind, payload, *, message_day=None):
        # training_date is the workout the event is about; message_date is the local
        # day the user acted. They differ for backdated input («вчера …»).
        await storage.add_event(
            owner, day, update_id, kind,
            {
                "training_date": day.isoformat(),
                "message_date": (message_day or day).isoformat(),
                **payload,
            },
        )

    async def _dispatch(
        self,
        storage,
        domain,
        update_id,
        owner,
        day,
        raw,
        input_type,
        state,
        cards,
        command,
        origin=None,
    ):
        common = {"input_type": origin or input_type}
        normal = command_text(raw)
        if input_type == "failure":
            await self._event(
                storage, owner, day, update_id, "processing_failed", {"reason": raw, **common}
            )
            return _result(raw)
        if input_type == "button":
            return await self._callback(storage, domain, update_id, owner, day, raw, state, cards)
        if normal == "/start":
            state.clear()
            return _result(
                "Я Арнольд — ваш дневник тренировок и фитнес-помощник.\n\nРасскажите голосом или текстом, что сделали: «Вчера жим у окна 60 на 12 и тяга сидя 45 на 10». Автоматически запишу упражнения, подходы и дату в журнал.\n\nСпрашивайте о прогрессе, тренировках и питании: «Как растёт мой жим?», «Составь план на три дня в неделю», «Как добрать белок?».\n\nГолос и текст обрабатывает AI-сервис. Без единицы считаю вес в кг. Уточняйте «на руку», «на сторону» или «свой вес».\n\nЧтобы открыть журнал, нажмите «Мои тренажёры».",
                [[_button("Мои тренажёры", _cb(day, "p", argument=0))]],
            )
        if normal == "/cancel":
            state.pop("draft", None)
            state.pop("edit", None)
            return await self._fresh(domain, owner, day, state, "Незавершённый ввод отменён.")
        if normal in ("/history", "мои тренажёры"):
            return self._stations(cards, day)
        draft = state.get("draft") or {}
        if draft.get("kind") == "confirm_delete" and normal in CONFIRM_REPLIES["confirm_delete"]:
            if normal in CANCEL_REPLIES:
                state.pop("draft", None)
                return await self._fresh(domain, owner, day, state, "Удаление отменено.")
            source = await domain.get_entry(owner, draft["entry_id"])
            if not source:
                state.pop("draft", None)
                return await self._fresh(domain, owner, day, state, "Запись уже удалена или изменилась.")
            data = _cb(day, "z", {"id": draft["entry_id"], "revision": draft["revision"]})
            return await self._callback(
                storage, domain, update_id, owner, day, f"{data}:{draft['token']}",
                state, cards, origin=input_type,
            )
        if draft.get("kind") == "confirm_repeat" and normal in CONFIRM_REPLIES["confirm_repeat"]:
            if normal in CANCEL_REPLIES:
                state.pop("draft", None)
                return await self._fresh(domain, owner, day, state, "Повтор отменён.")
            source = await domain.get_entry(owner, draft["source_id"])
            if not source:
                return await self._fresh(
                    domain, owner, day, state, "Предыдущая запись изменилась. Напишите ввод заново."
                )
            data = _cb(day, "y", source) + f":{draft['destination_revision']}:{draft['token']}"
            return await self._callback(
                storage, domain, update_id, owner, day, data, state, cards, origin=input_type
            )
        if command is None:
            return _result("Напишите название тренажёра и подходы.")
        return await self._commands(
            storage, domain, update_id, owner, day, raw, state, cards,
            command.get("commands", [command]), common,
        )

    async def _commands(self, storage, domain, update_id, owner, day, raw, state, cards, commands, common):
        if any(item["action"] == "delete" for item in commands):
            if len(commands) != 1:
                return _result(
                    "Удаляю по одной записи за раз. Напишите отдельно, что удалить, "
                    "например: «удали жим за вчера»."
                )
            return await self._plan_delete(
                storage, domain, update_id, owner, day, raw, state, cards, commands[0], common
            )
        draft = state.get("draft", {})
        before, after = draft.get("siblings", [[], []])
        # A history request can interrupt a draft. A bare station name can complete it.
        if len(commands) == 1 and commands[0]["action"] == "show" and (
            _normal(raw).strip(" .!«»") != _normal(commands[0].get("station") or "")
        ):
            before, after = [], []
        all_commands = [*before, *commands, *after]
        batch = len(all_commands) > 1
        mutations = []
        for index, item in enumerate(all_commands):
            focused = index == len(before)
            item_state = deepcopy(state) if focused else {}
            if batch:
                # Each exercise must identify its own station.
                item_state.pop("current_station", None)
            planned = await self._plan_command(
                storage, domain, update_id, owner, day,
                raw if focused else draft.get("text", raw),
                item_state, cards, item, common, batch,
            )
            if isinstance(planned, Mutation):
                mutations.append(planned)
                continue
            if batch:
                if item_state.get("draft"):
                    item_state["draft"]["siblings"] = [
                        all_commands[:index], all_commands[index + 1:]
                    ]
                station = item.get("station") or f"Упражнение №{index + 1}"
                planned["text"] = (
                    f"{station} · {item.get('training_date') or day.isoformat()}\n"
                    f"{planned['text']}\n\nУпражнения из сообщения пока не записаны."
                )
            state.clear()
            state.update(item_state)
            return planned

        results = []
        revisions = {}
        for mutation in mutations:
            target = mutation.arguments["training_date"]
            key = (_normal(mutation.command["station"]), target)
            if key in revisions:
                mutation.arguments["expected_revision"] = revisions[key]
            card = await domain.apply(owner, mutation.command, **mutation.arguments)
            revisions[key] = card["revision"]
            action = mutation.command["action"]
            await self._event(
                storage, owner, target, update_id,
                "entry_corrected" if action == "edit" else "entry_saved",
                {
                    "station_id": card["station_id"],
                    "entry_id": card["id"],
                    "revision": card["revision"],
                    "set_count": len(card["sets"] if action == "repeat" else mutation.command["sets"]),
                    "copied": action == "repeat",
                    **common,
                },
                message_day=day,
            )
            state.pop("draft", None)
            state.pop("edit", None)
            state["current_station"] = card["station"]
            results.append(await self._station_view(
                domain, owner, card["station"], await domain.dialog_cards(owner, target),
                day, state, "Исправлено." if action == "edit" else "Записано.", target_day=target,
            ))
        return {"messages": results} if batch else results[0]

    async def _plan_command(
        self, storage, domain, update_id, owner, day, raw, state, cards, command, common, batch,
    ):
        draft = state.get("draft") or {}
        target = _training_day(command.get("training_date") or _pending_date(state), day)
        command["training_date"] = target.isoformat()
        explicit_station = command.get("station")
        if state.get("edit") and command["action"] in ("append", "edit"):
            command["action"] = "edit"
        name = (
            command.get("station")
            or draft.get("command", {}).get("station")
            or state.get("current_station")
        )
        candidates = self._candidates(command.get("station"), cards)
        if len(candidates) > 1:
            token = secrets.token_hex(4)
            state["draft"] = {
                "command": command,
                "text": raw,
                "kind": "station",
                "token": token,
                "candidates": [c["id"] for c in candidates[:8]],
            }
            buttons = [
                [_button(c["station"], _cb(day, "c", c) + ":" + token)] for c in candidates[:8]
            ]
            await self._event(
                storage, owner, target, update_id, "clarification_requested", common,
                message_day=day,
            )
            return _result("Какой тренажёр вы имеете в виду?", buttons)
        if candidates:
            name = candidates[0]["station"]
        if name:
            name = " ".join(name.split())
            command["station"] = name
            state["current_station"] = name
        prior = draft.get("command", {})
        merge_ambiguous = False
        # A bare name can answer a station question. Any history question stays read-only.
        name_answer = (
            name
            and explicit_station
            and _normal(raw).strip(" .!«»") == _normal(explicit_station)
            and (draft.get("kind") == "station" or not prior.get("station"))
        )
        explicit_read = command["action"] == "show" and not name_answer
        if prior and draft.get("kind") != "confirm_repeat" and not explicit_read:
            if (
                name_answer
                and command["action"] == "show"
                and prior["action"] in ("repeat", "append")
            ):
                command["action"] = prior["action"]
            if not command.get("sets") and prior.get("sets"):
                command["sets"] = deepcopy(prior["sets"])
                if command["action"] == "show" and not state.get("edit"):
                    command["action"] = "append"
            elif command.get("sets") and prior.get("sets"):
                command["sets"], merge_ambiguous = self._merge_sets(
                    prior["sets"], command["sets"], command["action"]
                )
            for key in ("session_note", "next_time"):
                if command.get(key) is None and prior.get(key) is not None:
                    command[key] = prior[key]
        action = command["action"]
        if target != day:
            cards = await domain.dialog_cards(owner, target)
        if action == "show" and name:
            state.pop("draft", None)
            state.pop("edit", None)
            known = next((c for c in cards if _normal(c["station"]) == _normal(name)), None)
            if known:
                await self._event(
                    storage,
                    owner,
                    day,
                    update_id,
                    "history_requested",
                    {"station_id": known["station_id"], **common},
                )
            return await self._station_view(domain, owner, name, cards, day, state, target_day=target)
        matching = [c for c in cards if name and _normal(c["station"]) == _normal(name)]
        today = next((c for c in matching if c["date"] == target.isoformat()), None)
        previous = next((c for c in matching if c["date"] < target.isoformat()), None)
        positional = any(item.get("position") is not None for item in command["sets"])
        if today and positional and action == "append" and not state.get("edit") and not prior:
            return await self._station_view(
                domain,
                owner,
                name,
                cards,
                day,
                state,
                "Чтобы изменить сохранённые значения, нажмите «Исправить».",
                target_day=target,
            )
        # A sparse model patch identifies a set but cannot confirm the rest of the session.
        explicit_copy = re.search(
            r"как (?:и )?(?:тогда|в прошлый раз|раньше|обычно)|повтор|без изменений|"
            r"так же|то же|те же|по-прежнему|как в прошлую",
            _normal(raw),
        )
        implicit = (
            draft.get("kind") != "clarify"
            and not today
            and previous
            and positional
            and (action in ("append", "edit") or action == "repeat" and not explicit_copy)
        )
        question = (
            (command.get("question") or "Уточните тренажёр, вес и повторы, которые нужно записать.")
            if action == "clarify"
            else None
        )
        if (
            action == "append"
            and not command.get("sets")
            and (not today or not command.get("session_note") and not command.get("next_time"))
        ):
            question = question or "Укажите вес и повторы, например: 60 кг на 12."
        if action in ("append", "clarify") and not state.get("edit") and not implicit:
            for position, item in enumerate(command.get("sets", []), 1):
                if item.get("kg") is None and item.get("load_kind") != "bodyweight":
                    question = f"Укажите вес в кг для подхода №{position}."
                    break
                if item.get("reps") is None:
                    question = f"Укажите повторы для подхода №{position}."
                    break
                if item.get("load_kind") is None:
                    question = f"Уточните нагрузку для подхода №{position}: кг, на руку, на сторону или свой вес?"
                    break
        if merge_ambiguous:
            question = question or "Укажите номер подхода и недостающее значение."
        if not name and (command.get("sets") or action != "clarify" or not command.get("question")):
            question = "Для какого тренажёра записать эти подходы?"
        if (
            action == "edit"
            and not command.get("sets")
            and command.get("session_note") is None
            and command.get("next_time") is None
        ):
            question = question or "Что исправить в этой записи?"
        if (
            action == "edit"
            and len(command.get("sets", [])) > 0
            and any(s.get("position") is None for s in command["sets"])
        ):
            if today and len(today["sets"]) != 1:
                question = question or "Укажите номер подхода, который нужно исправить."
        if implicit and batch:
            question = "Какие подходы выполнены на этом тренажёре? Укажите вес и повторы."
            command.update(action="append", sets=[])
        if question:
            token = secrets.token_hex(4)
            state["draft"] = {"command": command, "text": raw, "kind": "clarify", "token": token}
            await self._event(
                storage, owner, target, update_id, "clarification_requested", common,
                message_day=day,
            )
            return _result(question, [[_button("Отменить ввод", _cb(day, "x") + ":" + token)]])
        # A partial correction of yesterday must never silently materialize all sets.
        if implicit:
            shown = state.get("shown")
            fully_named = explicit_station and _normal(name) in _normal(raw)
            destination = await domain.get_destination(owner, name, target)
            if (
                shown
                and shown.get("date", day.isoformat()) == target.isoformat()
                and _normal(shown.get("station", "")) == _normal(name)
                and not fully_named
                and (
                    shown.get("source_id"),
                    shown.get("source_revision"),
                    shown.get("destination_revision"),
                )
                != (
                    previous["id"],
                    previous["revision"],
                    destination["revision"] if destination else 0,
                )
            ):
                return await self._station_view(
                    domain,
                    owner,
                    name,
                    cards,
                    day,
                    state,
                    "Запись изменилась с момента просмотра. Проверьте свежую карточку и повторите ввод.",
                    target_day=target,
                )
            command["action"] = "repeat"
            token = secrets.token_hex(4)
            destination_revision = destination["revision"] if destination else 0
            state["draft"] = {
                "kind": "confirm_repeat",
                "command": command,
                "text": raw,
                "source_id": previous["id"],
                "source_revision": previous["revision"],
                "destination_revision": destination_revision,
                "token": token,
            }
            await self._event(
                storage, owner, target, update_id, "clarification_requested", common,
                message_day=day,
            )
            return _result(
                "Остальные подходы выполнены как в прошлый раз? Подтвердите повтор, и я внесу указанное изменение.",
                [
                    [
                        _button(
                            "Да, повторить с изменением",
                            _cb(day, "y", previous) + f":{destination_revision}:{token}",
                        )
                    ],
                    [_button("Отменить", _cb(day, "x") + ":" + token)],
                ],
            )
        if action == "repeat" and today:
            return await self._station_view(
                domain,
                owner,
                name,
                cards,
                day,
                state,
                "За этот день уже есть запись. Можно добавить подходы или исправить её.",
                target_day=target,
            )
        if action == "edit" and not today:
            return _result(f"За {target.isoformat()} ещё нет записи для исправления. Напишите подходы.")
        if action == "edit" and not state.get("edit"):
            return await self._station_view(
                domain,
                owner,
                name,
                cards,
                day,
                state,
                "Чтобы изменить сохранённые значения, нажмите «Исправить».",
                target_day=target,
            )
        edit = state.get("edit")
        if edit and (
            not today or today["id"] != edit["id"] or today["revision"] != edit["revision"]
        ):
            state.pop("edit", None)
            return await self._station_view(
                domain,
                owner,
                name,
                cards,
                day,
                state,
                "Запись уже изменилась. Откройте исправление ещё раз.",
                target_day=target,
            )
        destination = await domain.get_destination(owner, name, target)
        kwargs = {
            "training_date": target,
            "expected_revision": destination["revision"] if destination else 0,
        }
        if action == "repeat":
            if not previous:
                return _result(
                    "Для этого тренажёра пока нет предыдущей записи. Напишите вес и повторы."
                )
            shown = state.get("shown")
            fully_named = explicit_station and _normal(name) in _normal(raw)
            if (
                shown
                and shown.get("date", day.isoformat()) == target.isoformat()
                and _normal(shown.get("station", "")) == _normal(name)
                and not fully_named
            ):
                if (
                    shown.get("source_id"),
                    shown.get("source_revision"),
                    shown.get("destination_revision"),
                ) != (
                    previous["id"],
                    previous["revision"],
                    destination["revision"] if destination else 0,
                ):
                    return await self._station_view(
                        domain,
                        owner,
                        name,
                        cards,
                        day,
                        state,
                        "Запись изменилась с момента просмотра. Проверьте свежую карточку и повторите ввод.",
                        target_day=target,
                    )
            kwargs.update(source_id=previous["id"], source_revision=previous["revision"])
        prepared = self._prepare(
            command, today if action == "edit" else previous if action == "repeat" else None
        )
        return Mutation(prepared, kwargs)

    async def _plan_delete(self, storage, domain, update_id, owner, day, raw, state, cards, command, common):
        """Deletion is never immediate: it shows the exact target and asks to confirm."""
        # A delete request interrupts any unfinished input.
        state.pop("draft", None)
        state.pop("edit", None)
        target = _training_day(command.get("training_date"), day)
        if target != day:
            cards = await domain.dialog_cards(owner, target)
        name = command.get("station") or state.get("current_station")
        candidates = self._candidates(command.get("station"), cards)
        if len(candidates) > 1:
            command["training_date"] = target.isoformat()
            token = secrets.token_hex(4)
            state["draft"] = {
                "command": command,
                "text": raw,
                "kind": "station",
                "token": token,
                "candidates": [c["id"] for c in candidates[:8]],
            }
            await self._event(
                storage, owner, target, update_id, "clarification_requested", common,
                message_day=day,
            )
            return _result(
                "Запись какого тренажёра удалить?",
                [[_button(c["station"], _cb(day, "c", c) + ":" + token)] for c in candidates[:8]],
            )
        if candidates:
            name = candidates[0]["station"]
        if not name:
            return _result("Уточните, что удалить, например: «удали жим за вчера».")
        card = next(
            (
                c for c in cards
                if _normal(c["station"]) == _normal(name) and c["date"] == target.isoformat()
            ),
            None,
        )
        if card is None:
            return _result(f"За {target.isoformat()} нет записи «{' '.join(name.split())}».")
        state["current_station"] = card["station"]
        positions = []
        for item in command.get("sets") or []:
            position = item.get("position")
            if position == -1:
                position = len(card["sets"])
            if type(position) is not int or not 1 <= position <= len(card["sets"]):
                return await self._station_view(
                    domain, owner, card["station"], cards, day, state,
                    "Не нашёл такой подход. Укажите номер подхода из карточки.",
                    target_day=target,
                )
            if position not in positions:
                positions.append(position)
        if len(positions) == len(card["sets"]):
            positions = []
        token = secrets.token_hex(4)
        state["draft"] = {
            "kind": "confirm_delete",
            "entry_id": card["id"],
            "revision": card["revision"],
            "positions": sorted(positions),
            "training_date": target.isoformat(),
            "token": token,
        }
        await self._event(
            storage, owner, target, update_id, "clarification_requested", common,
            message_day=day,
        )
        question = (
            "Удалить подход" + ("ы" if len(positions) > 1 else "") + " "
            + ", ".join(f"№{p}" for p in sorted(positions)) + "?"
            if positions
            else "Удалить эту запись целиком?"
        )
        return _result(
            f"{_format_card(card, card['date'])}\n\n{question}",
            [
                [_button("Да, удалить", _cb(day, "z", card) + ":" + token)],
                [_button("Отменить", _cb(day, "x") + ":" + token)],
            ],
        )

    def _incomplete(self, item, action):
        if action == "edit":
            return False
        return (
            item.get("reps") is None
            or item.get("load_kind") is None
            or (item.get("load_kind") != "bodyweight" and item.get("kg") is None)
        )

    def _prepare(self, command, target):
        """Strict model nulls mean unspecified fields, never erase stored values."""
        prepared = {key: deepcopy(value) for key, value in command.items() if value is not None}
        patches = []
        for item in prepared.get("sets", []):
            patch = {key: value for key, value in item.items() if value is not None}
            if patch.get("position") == -1 and target:
                patch["position"] = len(target["sets"])
            if prepared["action"] in ("edit", "repeat") and patch.get("position") is None:
                if target and len(target["sets"]) == 1:
                    patch["position"] = 1
            patches.append(patch)
        prepared["sets"] = patches
        return prepared

    def _merge_sets(self, previous, incoming, action="append"):
        def merge(old, new):
            result = {
                key: new.get(key) if new.get(key) is not None else old.get(key)
                for key in set(old) | set(new)
            }
            if new.get("load_kind") == "bodyweight":
                result["kg"] = None
            return result

        # In an append draft, explicit positions address its unsaved sets. They
        # must not turn into stored-set patch positions or reorder the draft.
        if action == "append" and any(item.get("position") is not None for item in incoming):
            result = deepcopy(previous)
            seen = set()
            for item in incoming:
                position = item.get("position")
                if position == -1:
                    position = len(previous)
                if type(position) is not int or not 1 <= position <= len(previous) or position in seen:
                    return deepcopy(previous), True
                seen.add(position)
                result[position - 1] = merge(result[position - 1], item)
                result[position - 1]["position"] = previous[position - 1].get("position")
            return result, False

        if len(incoming) == 1 and len(previous) != 1:
            explicit = incoming[0].get("position")
            incomplete = [i for i, item in enumerate(previous) if self._incomplete(item, "append")]
            if explicit == -1:
                index = len(previous) - 1
            elif (
                isinstance(explicit, int)
                and not isinstance(explicit, bool)
                and 1 <= explicit <= len(previous)
            ):
                index = explicit - 1
            elif explicit is None and len(incomplete) == 1:
                index = incomplete[0]
            else:
                return deepcopy(previous), True
            result = deepcopy(previous)
            result[index] = merge(result[index], incoming[0])
            result[index]["position"] = previous[index].get("position")
            return result, False
        if len(previous) == len(incoming):
            return [merge(old, new) for old, new in zip(previous, incoming)], False
        return deepcopy(previous), True

    def _candidates(self, name, cards):
        if not name:
            return []
        unique = {_normal(c["station"]): c for c in reversed(cards)}
        normalized = _normal(name)
        if normalized in unique:
            return [unique[normalized]]
        words = [
            w
            for w in normalized.split()
            if w not in ("тот", "этот", "же", "самый", "тренажёр", "тренажер")
        ]
        if not words:
            return []
        # A specific new exercise name is a new station, never an implicit alias.
        if len(words) > 1 and not any(
            w in normalized.split() for w in ("тот", "этот", "же", "самый")
        ):
            return []
        return [c for key, c in unique.items() if all(w in key.split() for w in words)]

    def _stations(self, cards, day, offset=0):
        names = {}
        for card in cards:
            names.setdefault(_normal(card["station"]), card)
        stations = list(names.values())
        offset = max(0, min(offset, max(0, len(stations) - 1)))
        rows = [[_button(c["station"], _cb(day, "v", c))] for c in stations[offset : offset + 8]]
        nav = []
        if offset:
            nav.append(_button("← Назад", _cb(day, "p", argument=max(0, offset - 8))))
        if offset + 8 < len(stations):
            nav.append(_button("Далее →", _cb(day, "p", argument=offset + 8)))
        if nav:
            rows.append(nav)
        return _result(
            "Мои тренажёры" if stations else "Пока нет записей. Напишите тренажёр, вес и повторы.",
            rows,
        )

    async def _station_view(self, domain, owner, name, cards, day, state, prefix=None, *, target_day=None):
        target = target_day or day
        history = [c for c in cards if _normal(c["station"]) == _normal(name)]
        today = next((c for c in history if c["date"] == target.isoformat()), None)
        previous = next((c for c in history if c["date"] < target.isoformat()), None)
        destination = await domain.get_destination(owner, name, target)
        state["shown"] = {
            "station": name,
            "date": target.isoformat(),
            "source_id": previous["id"] if previous else None,
            "source_revision": previous["revision"] if previous else None,
            "destination_revision": destination["revision"] if destination else 0,
        }
        parts = [prefix] if prefix else []
        title = f"Сегодня · {day.isoformat()}" if target == day else f"Тренировка · {target.isoformat()}"
        parts.append(
            _format_card(today, title)
            if today
            else f"{name}\n{title}\nЗаписи пока нет."
        )
        if previous:
            parts.append(_format_card(previous, f"В прошлый раз · {previous['date']}"))
        rows = []
        if today:
            rows.append([_button("Исправить", _cb(day, "e", today))])
            if await domain.undo_available(owner, today["id"], today["revision"]):
                rows.append([_button("Отменить последнее изменение", _cb(day, "u", today))])
        elif previous and target == day:
            expected = destination["revision"] if destination else 0
            rows.append([_button("Повторить как тогда", _cb(day, "r", previous) + f":{expected}")])
        if history:
            rows.append([_button("Ещё история", _cb(day, "h", today or previous or history[0]))])
        rows.append([_button("Мои тренажёры", _cb(day, "p", argument=0))])
        return _result("\n\n".join(parts), rows)

    async def _fresh(self, domain, owner, day, state, prefix=None):
        cards = await domain.dialog_cards(owner, day)
        if state.get("current_station"):
            return await self._station_view(
                domain, owner, state["current_station"], cards, day, state, prefix
            )
        result = self._stations(cards, day)
        if prefix:
            result["text"] = prefix + "\n\n" + result["text"]
        return result

    async def _callback(
        self, storage, domain, update_id, owner, day, raw, state, cards, origin="button"
    ):
        try:
            parts = raw.split(":")
            if parts[0] != "g":
                raise ValueError("Unknown callback")
            op = parts[2]
            if op not in ("p", "v", "d", "h") and parts[1] != f"{day:%Y%m%d}":
                if len(parts) >= 5 and parts[3].isdigit():
                    old = await domain.get_entry(owner, int(parts[3]), include_deleted=True)
                    if old:
                        state = {**state, "current_station": old["station"]}
                return await self._fresh(
                    domain, owner, day, state, "Эта кнопка устарела. Показываю актуальные данные."
                )
            if op == "p":
                return self._stations(cards, day, int(parts[3]))
            if op == "x":
                token = parts[3]
                if token not in (
                    (state.get("draft") or {}).get("token"),
                    (state.get("edit") or {}).get("token"),
                ):
                    return await self._fresh(
                        domain,
                        owner,
                        day,
                        state,
                        "Этот ввод уже завершён. Показываю актуальные данные.",
                    )
                state.pop("draft", None)
                state.pop("edit", None)
                return await self._fresh(domain, owner, day, state, "Ввод отменён.")
            card_id, revision = int(parts[3]), int(parts[4])
            history_offset = max(0, int(parts[5])) if op == "h" and len(parts) > 5 else 0
        except (ValueError, IndexError):
            return await self._fresh(
                domain, owner, day, state, "Кнопка недоступна. Откройте запись заново."
            )
        card = next((c for c in cards if c["id"] == card_id), None) or await domain.get_entry(
            owner, card_id, include_deleted=op == "u"
        )
        if not card:
            return await self._fresh(
                domain, owner, day, state, "Запись недоступна. Показываю актуальные данные."
            )
        if card["revision"] != revision and op not in ("v", "d", "h"):
            return await self._station_view(
                domain,
                owner,
                card["station"],
                cards,
                day,
                deepcopy(state),
                "Запись изменилась. Показываю актуальные данные.",
            )
        if op in ("v", "d", "h"):
            state["current_station"] = card["station"]
            state.pop("draft", None)
            state.pop("edit", None)
            await self._event(
                storage,
                owner,
                day,
                update_id,
                "history_requested",
                {
                    "station": card["station"],
                    "station_id": card["station_id"],
                    "input_type": origin,
                },
            )
            if op == "d":
                rows = [[_button("Исправить", _cb(day, "e", card))]]
                if await domain.undo_available(owner, card["id"], card["revision"]):
                    rows.append([_button("Отменить последнее изменение", _cb(day, "u", card))])
                rows.append([_button("Сегодня и прошлый раз", _cb(day, "v", card))])
                return _result(_format_card(card, card["date"]), rows)
            if op == "h":
                history = await domain.history(owner, card["station"], limit=6, offset=history_offset)
                rows = [[_button(c["date"], _cb(day, "d", c))] for c in history[:5]]
                nav = []
                if history_offset:
                    nav.append(_button("← Новее", _cb(day, "h", card) + f":{max(0, history_offset - 5)}"))
                if len(history) > 5:
                    nav.append(_button("Раньше →", _cb(day, "h", card) + f":{history_offset + 5}"))
                if nav:
                    rows.append(nav)
                rows.append([_button("Сегодня и прошлый раз", _cb(day, "v", card))])
                return _result("История · " + card["station"], rows)
            return await self._station_view(domain, owner, card["station"], cards, day, state)
        if op == "c":
            draft = state.get("draft") or {}
            if (
                draft.get("kind") != "station"
                or len(parts) < 6
                or parts[5] != draft.get("token")
                or card_id not in draft.get("candidates", [])
            ):
                return await self._fresh(
                    domain, owner, day, state, "Выбор устарел. Показываю актуальные данные."
                )
            command = deepcopy(draft.get("command") or {})
            command["station"] = card["station"]
            state.pop("draft", None)
            if draft.get("siblings"):
                state["draft"] = {"siblings": draft["siblings"], "text": draft["text"]}
            return await self._dispatch(
                storage,
                domain,
                update_id,
                owner,
                day,
                draft.get("text", raw),
                "text",
                state,
                cards,
                command,
                origin="button",
            )
        if op == "e":
            state["current_station"] = card["station"]
            token = secrets.token_hex(4)
            state.pop("draft", None)
            state["edit"] = {
                "id": card_id, "revision": revision, "token": token, "training_date": card["date"]
            }
            prompt = (
                "Что исправить? Например: «В последнем подходе 9 повторов» или «Во втором 65 кг»."
            )
            return _result(
                f"{card['station']} · {card['date']}\n{prompt}",
                [[_button("Отменить ввод", _cb(day, "x") + ":" + token)]],
            )
        if op == "u":
            target = date.fromisoformat(card["date"])
            if not await domain.undo_available(owner, card_id, revision):
                return await self._station_view(
                    domain,
                    owner,
                    card["station"],
                    cards,
                    day,
                    state,
                    "Это изменение уже нельзя отменить этой кнопкой.",
                )
            state["current_station"] = card["station"]
            restored = await domain.undo(
                owner, station=card["station"], training_date=target, expected_revision=revision
            )
            await self._event(
                storage,
                owner,
                target,
                update_id,
                "entry_undone",
                {
                    "station_id": card["station_id"],
                    "entry_id": card_id,
                    "revision": restored["revision"],
                    "input_type": origin,
                },
                message_day=day,
            )
            state.pop("draft", None)
            state.pop("edit", None)
            return await self._station_view(
                domain, owner, card["station"], await domain.dialog_cards(owner, target),
                day, state, "Последнее изменение отменено.", target_day=target,
            )
        if op == "z":
            draft = state.get("draft") or {}
            if (
                draft.get("kind") != "confirm_delete"
                or draft.get("entry_id") != card_id
                or draft.get("revision") != revision
                or len(parts) < 6
                or parts[5] != draft.get("token")
            ):
                return await self._fresh(
                    domain, owner, day, state, "Подтверждение устарело. Показываю актуальные данные."
                )
            target = date.fromisoformat(card["date"])
            deleted = await domain.delete(
                owner, card_id, draft.get("positions") or None, expected_revision=revision
            )
            await self._event(
                storage, owner, target, update_id, "entry_deleted",
                {
                    "station_id": card["station_id"],
                    "entry_id": card_id,
                    "revision": deleted["revision"],
                    "set_count": len(card["sets"]) - len(deleted["sets"]),
                    "whole_entry": deleted["deleted"],
                    "input_type": origin,
                },
                message_day=day,
            )
            state.pop("draft", None)
            state["current_station"] = card["station"]
            view = await self._station_view(
                domain, owner, card["station"], await domain.dialog_cards(owner, target),
                day, state, "Запись удалена." if deleted["deleted"] else "Подходы удалены.",
                target_day=target,
            )
            if deleted["deleted"]:
                view["buttons"].insert(0, [_button("Восстановить", _cb(day, "u", deleted))])
            return view
        if op in ("r", "y"):
            target = _training_day(_pending_date(state) if op == "y" else None, day)
            if target != day:
                cards = await domain.dialog_cards(owner, target)
            if any(
                c["station_id"] == card["station_id"] and c["date"] == target.isoformat()
                for c in cards
            ):
                return await self._station_view(
                    domain, owner, card["station"], cards, day, state, "За этот день уже есть запись.", target_day=target
                )
            previous = next(
                (
                    c
                    for c in cards
                    if c["station_id"] == card["station_id"] and c["date"] < target.isoformat()
                ),
                None,
            )
            if not previous or previous["id"] != card_id:
                return await self._station_view(
                    domain,
                    owner,
                    card["station"],
                    cards,
                    day,
                    state,
                    "Предыдущая запись изменилась. Используйте свежую кнопку повтора.",
                    target_day=target,
                )
            command = {
                "action": "repeat",
                "station": card["station"],
                "sets": [],
                "session_note": None,
                "next_time": None,
            }
            destination = await domain.get_destination(owner, card["station"], target)
            try:
                destination_revision = int(parts[5])
            except (ValueError, IndexError):
                destination_revision = -1
            if destination_revision != (destination["revision"] if destination else 0):
                return await self._station_view(
                    domain,
                    owner,
                    card["station"],
                    cards,
                    day,
                    state,
                    "Запись уже менялась. Используйте свежую кнопку повтора.",
                    target_day=target,
                )
            if op == "y":
                draft = state.get("draft") or {}
                if (
                    draft.get("kind") != "confirm_repeat"
                    or draft.get("source_id") != card_id
                    or draft.get("source_revision") != revision
                    or draft.get("destination_revision") != destination_revision
                    or len(parts) < 7
                    or parts[6] != draft.get("token")
                ):
                    return await self._station_view(
                        domain,
                        owner,
                        card["station"],
                        cards,
                        day,
                        state,
                        "Подтверждение устарело. Напишите изменение заново.",
                        target_day=target,
                    )
                command = deepcopy(draft["command"])
            state["current_station"] = card["station"]
            saved = await domain.apply(
                owner,
                self._prepare(command, card),
                training_date=target,
                expected_revision=destination_revision,
                source_id=card_id,
                source_revision=revision,
            )
            await self._event(
                storage,
                owner,
                target,
                update_id,
                "entry_saved",
                {
                    "station_id": saved["station_id"],
                    "entry_id": saved["id"],
                    "revision": saved["revision"],
                    "set_count": len(saved["sets"]),
                    "copied": True,
                    "input_type": origin,
                },
                message_day=day,
            )
            state.pop("draft", None)
            state.pop("edit", None)
            return await self._station_view(
                domain, owner, card["station"], await domain.dialog_cards(owner, target),
                day, state, "Записано. Скопированы только рабочие значения подходов.", target_day=target,
            )
        return await self._fresh(domain, owner, day, state, "Кнопка недоступна.")

    async def _persist_error(self, update_id, owner, day, message, input_type):
        async with self.store() as session:
            async with session.begin():
                storage = Storage(session)
                await storage.lock_owner(owner)
                saved = await storage.get_processed(update_id, owner)
                if saved is not None:
                    return saved
                response = _result(message)
                await self._event(
                    storage,
                    owner,
                    day,
                    update_id,
                    "processing_failed",
                    {"reason": message, "input_type": input_type},
                )
                await storage.record_processed(update_id, owner, response)
                return response
