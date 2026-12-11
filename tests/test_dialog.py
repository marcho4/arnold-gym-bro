"""Conversation and stale-button contracts against the migrated PostgreSQL DB."""

import asyncio
from copy import deepcopy
from datetime import date, timedelta
import itertools
import secrets

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.config import database_url
from gym.db import Event, Storage
from gym.dialog import DialogService
from gym.domain import DomainService

D1, D2 = date(2026, 3, 10), date(2026, 3, 11)


def command(action="append", station="Жим у окна", sets=None, **extra):
    return {
        "action": action,
        "station": station,
        "sets": sets or [],
        "session_note": None,
        "next_time": None,
        "question": None,
        **extra,
    }


def full(kg=60, reps=12):
    return {"position": None, "kg": kg, "reps": reps, "load_kind": "kg", "rir": None, "note": None}


def patch(reps=9):
    return {"position": -1, "kg": None, "reps": reps, "load_kind": None, "rir": None, "note": None}


def button(response, label):
    return next(b["data"] for row in response["buttons"] for b in row if b["text"] == label)


class Chat:
    def __init__(self, sessions):
        self.sessions = sessions
        self.owner = 50_000_000_000 + secrets.randbelow(10**10)
        self.ids = itertools.count(secrets.randbelow(10**15))
        self.answers, self.calls = [], []
        self.service = DialogService(sessions, self.parse)

    async def parse(self, text, context):
        self.calls.append((text, context))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return deepcopy(answer)

    async def send(self, text, answer=None, day=D1):
        if answer is not None:
            self.answers.append(answer)
        return await self.service.handle_input(next(self.ids), self.owner, day, text)

    async def click(self, data, day=D1):
        return await self.service.handle_callback(next(self.ids), self.owner, day, data)

    async def cards(self):
        async with self.sessions() as session:
            return await DomainService(session).history(self.owner)


@pytest.fixture
async def chat():
    engine = create_async_engine(database_url())
    try:
        yield Chat(async_sessionmaker(engine, expire_on_commit=False))
    finally:
        await engine.dispose()


async def test_numeric_draft_completes_after_name_and_missing_reps_can_cancel(chat):
    draft = await chat.send(
        "60 на 12", command("clarify", station=None, sets=[full()], question="Какой тренажёр?")
    )
    assert "тренажёр" in draft["text"]
    assert not await chat.cards()
    saved = await chat.send("Жим у окна", command(station="Жим у окна"))
    assert "60 кг × 12" in saved["text"]
    assert len((await chat.cards())[0]["sets"]) == 1
    missing = await chat.send("ещё 70 кг", command(sets=[full(70, None)]))
    assert "повторы" in missing["text"]
    await chat.send("/cancel")
    await chat.click(button(missing, "Отменить ввод"))
    assert len((await chat.cards())[0]["sets"]) == 1


async def test_ambiguous_station_choices_and_stale_selection_never_append_twice(chat):
    await chat.send("жим у окна", command(sets=[full()]))
    await chat.send("жим у двери", command(station="Жим у двери", sets=[full(50)]))
    choice = await chat.send("жим, 70 на 10", command(station="жим", sets=[full(70, 10)]), day=D2)
    assert "Какой тренажёр" in choice["text"]
    assert len(await chat.cards()) == 2
    data = button(choice, "Жим у окна")
    saved = await chat.click(data, D2)
    assert "70 кг × 10" in saved["text"]
    await chat.click(data, D2)
    cards = await chat.cards()
    assert len(cards) == 3 and len(cards[0]["sets"]) == 1
    assert {"Жим у окна", "Жим у двери"} <= set(chat.calls[-1][1]["station_names"])


async def test_partial_implicit_repeat_requires_confirmation_and_plain_yes_uses_no_model(chat):
    await chat.send("первый день", command(sets=[full(), full(70, 10), full(70, 8)]))
    question = await chat.send("Жим у окна, в последнем 9", command(sets=[patch()]), day=D2)
    assert "Остальные подходы" in question["text"]
    assert len(await chat.cards()) == 1
    count = len(chat.calls)
    saved = await chat.send("да", day=D2)
    assert len(chat.calls) == count
    assert "70 кг × 9" in saved["text"]
    assert [s["reps"] for s in (await chat.cards())[0]["sets"]] == [12, 10, 9]


async def test_cancelled_confirmation_is_stale_and_new_draft_has_its_own_token(chat):
    await chat.send("день один", command(sets=[full(), full(70, 8)]))
    first = await chat.send("Жим у окна, последний 9", command(sets=[patch(9)]), day=D2)
    old = button(first, "Да, повторить с изменением")
    await chat.send("/cancel", day=D2)
    newer = await chat.send("Жим у окна, последний 10", command(sets=[patch(10)]), day=D2)
    await chat.click(old, D2)
    assert len(await chat.cards()) == 1
    await chat.click(button(newer, "Да, повторить с изменением"), D2)
    assert (await chat.cards())[0]["sets"][-1]["reps"] == 10


async def test_repeat_button_binds_destination_tombstone_and_old_read_menu_still_works(chat):
    saved = await chat.send("первый день", command(sets=[full()]))
    old_menu = button(saved, "Мои тренажёры")
    menu = await chat.click(old_menu, D2)
    view = await chat.click(button(menu, "Жим у окна"), D2)
    repeat = button(view, "Повторить как тогда")
    copied = await chat.click(repeat, D2)
    undone = await chat.click(button(copied, "Отменить последнее изменение"), D2)
    assert len(await chat.cards()) == 1
    stale = await chat.click(repeat, D2)
    assert "свежую кнопку" in stale["text"]
    assert len(await chat.cards()) == 1
    await chat.click(button(undone, "Повторить как тогда"), D2)
    assert len(await chat.cards()) == 2
    stale_yesterday = await chat.click(button(saved, "Исправить"), D2)
    assert "Жим у окна" in stale_yesterday["text"] and "устарела" in stale_yesterday["text"]


async def test_edit_mode_show_and_day_rollover_never_write(chat):
    saved = await chat.send("день один", command(sets=[full()]))
    response = await chat.send("в последнем 8", command("edit", sets=[patch(8)]))
    assert "нажмите «Исправить»" in response["text"]
    await chat.click(button(saved, "Исправить"))
    await chat.send("покажи жим", command("show"))
    assert (await chat.cards())[0]["revision"] == 1
    await chat.click(button(saved, "Исправить"))
    count = len(chat.calls)
    rollover = await chat.send("теперь 9", day=D2)
    assert "новый день" in rollover["text"]
    assert len(chat.calls) == count
    async with chat.sessions() as session:
        assert (await Storage(session).get_dialog(chat.owner))["state"] == {}


async def test_exact_repeat_is_available_without_model_and_events_have_no_raw_text(chat):
    saved = await chat.send("день один", command(sets=[full()]))
    menu = await chat.click(button(saved, "Мои тренажёры"), D2)
    await chat.click(button(menu, "Жим у окна"), D2)
    count = len(chat.calls)
    result = await chat.send("всё как тогда", day=D2)
    assert "Записано" in result["text"] and len(chat.calls) == count
    async with chat.sessions() as session:
        events = list(
            await session.scalars(
                select(Event).where(Event.user_id == chat.owner).order_by(Event.id)
            )
        )
    assert [e.event_type for e in events] == ["entry_saved", "history_requested", "entry_saved"]
    assert events[-1].properties["input_type"] == "text"
    assert events[-1].properties["copied"] is True
    assert all("день один" not in str(e.properties) for e in events)


async def test_parse_outside_transaction_and_concurrent_state_change_discards_stale_result(chat):
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow_parser(text, context):
        entered.set()
        await release.wait()
        return command(sets=[full()])

    chat.service.parser = slow_parser
    task = asyncio.create_task(chat.send("медленный ввод"))
    await asyncio.wait_for(entered.wait(), timeout=5)
    await asyncio.wait_for(chat.send("/cancel"), timeout=5)
    release.set()
    response = await task
    assert "изменилась" in response["text"]
    assert not await chat.cards()


async def test_failed_parse_is_replayed_after_restart_with_single_failure_event(chat):
    update_id = next(chat.ids)
    chat.answers.append(RuntimeError("provider unavailable"))
    first = await chat.service.handle_input(update_id, chat.owner, D1, "секретный ввод")
    chat.service = DialogService(chat.sessions, chat.parse)
    second = await chat.service.handle_input(update_id, chat.owner, D1, "секретный ввод")
    assert second == first and len(chat.calls) == 1
    async with chat.sessions() as session:
        events = list(await session.scalars(select(Event).where(Event.user_id == chat.owner)))
    assert len(events) == 1 and events[0].event_type == "processing_failed"
    assert "секретный ввод" not in str(events[0].properties)


async def test_multiset_draft_sparse_reply_keeps_completed_sets(chat):
    first = await chat.send(
        "Жим у окна, 60 на 12 потом 70 кг", command(sets=[full(), full(70, None)])
    )
    assert "повторы" in first["text"] and "№2" in first["text"]
    saved = await chat.send(
        "10",
        command(
            station=None,
            sets=[
                {
                    "position": None,
                    "kg": None,
                    "reps": 10,
                    "load_kind": None,
                    "rir": None,
                    "note": None,
                }
            ],
        ),
    )
    assert "Записано" in saved["text"]
    assert [(s["kg"], s["reps"]) for s in (await chat.cards())[0]["sets"]] == [(60, 12), (70, 10)]


async def test_source_and_destination_shown_revisions_guard_plain_text_repeat(chat):
    initial = await chat.send("день один", command(sets=[full()]))
    menu = await chat.click(button(initial, "Мои тренажёры"), D2)
    await chat.click(button(menu, "Жим у окна"), D2)
    async with chat.sessions() as session, session.begin():
        await DomainService(session).apply(
            chat.owner,
            {"action": "edit", "station": "Жим у окна", "sets": [{"position": 1, "reps": 8}]},
            D1,
            expected_revision=1,
        )
    count = len(chat.calls)
    result = await chat.send("всё как тогда", day=D2)
    assert "с момента просмотра" in result["text"]
    assert len(chat.calls) == count and len(await chat.cards()) == 1
    await chat.send("всё как тогда", day=D2)
    assert len(await chat.cards()) == 2


async def test_bodyweight_clarification_discards_draft_kilograms(chat):
    question = await chat.send(
        "Подтягивания 20 кг", command(station="Подтягивания", sets=[full(20, None)])
    )
    assert "повторы" in question["text"]
    saved = await chat.send(
        "Нет, своим весом восемь повторов",
        command(station=None, sets=[dict(full(None, 8), load_kind="bodyweight")]),
    )
    assert "свой вес × 8" in saved["text"]
    (card,) = await chat.cards()
    assert card["sets"][0]["kg"] is None
    assert card["sets"][0]["load_kind"] == "bodyweight"


@pytest.mark.parametrize("count", [1, 2])
async def test_numbered_clarifications_address_unsaved_sets_in_original_order(chat, count):
    await chat.send(
        "Жим у окна, 60 кг" if count == 1 else "Жим у окна, 60 кг и 70 кг",
        command(sets=[full(60 + 10 * i, None) for i in range(count)]),
    )
    saved = await chat.send(
        "Во втором восемь, в первом десять" if count == 2 else "В первом десять",
        command(
            station=None,
            sets=[dict(patch(10 if i == 1 else 8), position=i) for i in reversed(range(1, count + 1))],
        ),
    )
    assert "Записано" in saved["text"]
    (card,) = await chat.cards()
    assert [(s["kg"], s["reps"]) for s in card["sets"]] == [(60, 10), (70, 8)][:count]
    assert [s["position"] for s in card["sets"]] == list(range(1, count + 1))


async def test_history_paginates_beyond_six_dates_and_survives_restart(chat):
    dates = [D1 - timedelta(days=i) for i in range(9)]
    for training_day in reversed(dates):
        saved = await chat.send(
            f"Жим у окна {training_day}",
            command(sets=[full()], training_date=training_day.isoformat()),
        )
    first = await chat.click(button(saved, "Ещё история"))
    labels = {d.isoformat() for d in dates}
    first_dates = [b["text"] for row in first["buttons"] for b in row if b["text"] in labels]
    assert first_dates == [d.isoformat() for d in dates[:5]]
    chat.service = DialogService(chat.sessions, chat.parse)
    second = await chat.click(button(first, "Раньше →"))
    second_dates = [b["text"] for row in second["buttons"] for b in row if b["text"] in labels]
    assert second_dates == [d.isoformat() for d in dates[5:]]
    oldest = await chat.click(button(second, dates[-1].isoformat()))
    assert dates[-1].isoformat() in oldest["text"] and "60 кг × 12" in oldest["text"]
    newer = await chat.click(button(second, "← Новее"))
    assert newer["buttons"] == first["buttons"]
    await chat.click(button(oldest, "Исправить"))
    changed = await chat.send("В последнем восемь", command("edit", station=None, sets=[patch(8)]))
    cards = await chat.cards()
    assert len(cards) == 9
    assert [card["sets"][0]["reps"] for card in cards] == [12] * 8 + [8]
    assert dates[-1].isoformat() in changed["text"]
    await chat.click(button(changed, "Отменить последнее изменение"))
    assert all(card["sets"][0]["reps"] == 12 for card in await chat.cards())


async def test_slash_command_arguments_do_not_reach_the_parser(chat):
    saved = await chat.send("Жим у окна 60 на 12", command(sets=[full()]))
    assert "Записано" in saved["text"]
    menu = await chat.send("/history@ArnoldGymBot ещё")
    assert menu["text"] == "Мои тренажёры"
    welcome = await chat.send("/start from-site")
    assert welcome["text"].startswith("Я Арнольд")
    assert len(chat.calls) == 1


async def test_backdated_events_keep_the_message_day_for_the_pilot_report(chat):
    await chat.send("Вчера жим 60 на 12", command(sets=[full()], training_date=D1.isoformat()), D2)
    async with chat.sessions() as session:
        (saved,) = await session.scalars(select(Event).where(Event.user_id == chat.owner))
    assert saved.event_type == "entry_saved"
    assert saved.properties["training_date"] == D1.isoformat()
    assert saved.properties["message_date"] == D2.isoformat()


def pos(position):
    return {"position": position, "kg": None, "reps": None, "load_kind": None, "rir": None, "note": None}


async def test_delete_whole_entry_needs_confirmation_and_can_be_restored(chat):
    await chat.send("жим", command(sets=[full(), full(70, 8)]))
    asked = await chat.send("удали жим у окна", command("delete"))
    assert "Удалить эту запись целиком?" in asked["text"]
    assert len(await chat.cards()) == 1
    count = len(chat.calls)
    deleted = await chat.send("да")
    assert len(chat.calls) == count
    assert "Запись удалена." in deleted["text"]
    assert await chat.cards() == []
    restored = await chat.click(button(deleted, "Восстановить"))
    assert "Последнее изменение отменено." in restored["text"]
    assert [s["reps"] for s in (await chat.cards())[0]["sets"]] == [12, 8]


async def test_delete_sets_renumbers_and_cancel_or_stale_button_keeps_data(chat):
    await chat.send("жим", command(sets=[full(), full(70, 10), full(70, 8)]))
    first = await chat.send("удали последний подход", command("delete", sets=[pos(-1)]))
    assert "Удалить подход №3?" in first["text"]
    assert "Удаление отменено." in (await chat.send("нет"))["text"]
    stale = await chat.click(button(first, "Да, удалить"))
    assert "устарело" in stale["text"]
    assert len((await chat.cards())[0]["sets"]) == 3
    second = await chat.send("удали второй подход", command("delete", sets=[pos(2)]))
    done = await chat.click(button(second, "Да, удалить"))
    assert "Подходы удалены." in done["text"]
    sets = (await chat.cards())[0]["sets"]
    assert [(s["position"], s["reps"]) for s in sets] == [(1, 12), (2, 8)]
    await chat.click(button(done, "Отменить последнее изменение"))
    assert [s["reps"] for s in (await chat.cards())[0]["sets"]] == [12, 10, 8]


async def test_delete_missing_entry_or_batch_never_writes(chat):
    await chat.send("жим", command(sets=[full()]))
    yesterday = (D1 - timedelta(days=1)).isoformat()
    missing = await chat.send("удали жим за вчера", command("delete", training_date=yesterday))
    assert "нет записи" in missing["text"]
    batch = await chat.send("удали всё", {"commands": [command("delete"), command("delete", "Тяга")]})
    assert "по одной записи" in batch["text"]
    assert len(await chat.cards()) == 1
