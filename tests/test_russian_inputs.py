"""Russian user journeys through aiogram, PostgreSQL and the real AI adapter.

Only Telegram/provider HTTP transports are replaced by the shared wire fixtures.
Provider JSON is explicit here: these tests verify application behavior after
extraction, rather than claiming to measure a live model's language accuracy.
"""

from datetime import timedelta

import pytest

from wire import command, item


@pytest.mark.parametrize("input_kind", ["text", "voice"])
async def test_fact_70_by_8_and_plan_75_remain_separate(chat, input_kind):
    phrase = "Жим сидя: сделал 70 на 8, в следующий раз попробую 75"
    chat.providers["answers"][phrase] = command(
        "append",
        "Жим сидя",
        [item(70, 8, "kg")],
        next_time="Попробую 75 кг",
    )
    chat.providers["transcript"] = phrase
    reply = await chat.send(phrase) if input_kind == "text" else await chat.send(voice={})
    (card,) = await chat.cards()
    assert len(card["sets"]) == 1
    assert (card["sets"][0]["kg"], card["sets"][0]["reps"]) == (70, 8)
    assert card["next_time"] == "Попробую 75 кг"
    assert "1. 70 кг × 8" in reply.text
    assert "На следующий раз: Попробую 75 кг" in reply.text
    assert "75 кг ×" not in reply.text
    (event,) = await chat.events()
    assert event.event_type == "entry_saved"
    assert event.properties["input_type"] == input_kind


async def test_decimal_per_hand_is_not_doubled(chat):
    phrase = "Жим гантелей: по 12,5 на руку, десять повторов"
    chat.providers["answers"][phrase] = command(
        "append",
        "Жим гантелей",
        [item(12.5, 10, "kg_per_hand")],
    )
    reply = await chat.send(phrase)
    (card,) = await chat.cards()
    assert card["sets"][0]["kg"] == 12.5
    assert card["sets"][0]["load_kind"] == "kg_per_hand"
    assert "12.5 кг на руку × 10" in reply.text
    assert "25 кг" not in reply.text


async def test_explicit_bodyweight_and_bare_repetitions_are_distinct(chat):
    bare = "Подтягивания, восемь повторов"
    explicit = "Подтягивания своим весом, восемь повторов"
    chat.providers["answers"].update(
        {
            bare: command("append", "Подтягивания", [item(reps=8)]),
            explicit: command("append", "Подтягивания", [item(reps=8, load_kind="bodyweight")]),
        }
    )
    question = await chat.send(bare)
    assert "вес" in question.text.lower()
    assert not await chat.cards()
    await chat.send("/cancel")
    reply = await chat.send(explicit)
    (card,) = await chat.cards()
    assert card["sets"][0]["kg"] is None
    assert card["sets"][0]["load_kind"] == "bodyweight"
    assert card["sets"][0]["reps"] == 8
    assert "свой вес × 8" in reply.text
    assert "0 кг" not in reply.text


async def test_bare_repetitions_do_not_inherit_the_current_weight(chat):
    first = "Тяга сидя 50 кг на 10"
    bare = "Ещё восемь повторов"
    chat.providers["answers"].update(
        {
            first: command("append", "Тяга сидя", [item(50, 10, "kg")]),
            bare: command("append", sets=[item(reps=8)]),
        }
    )
    await chat.send(first)
    before = await chat.cards()
    reply = await chat.send(bare)
    assert "вес" in reply.text.lower()
    assert await chat.cards() == before
    assert [event.event_type for event in await chat.events()] == [
        "entry_saved",
        "clarification_requested",
    ]


async def test_numbers_before_station_survive_restart_and_station_answer(chat):
    numbers, station = "60 на 10", "Жим сидя"
    chat.providers["answers"].update(
        {
            numbers: command("append", sets=[item(60, 10, "kg")]),
            station: command("show", station),
        }
    )
    question = await chat.send(numbers)
    assert "тренажёр" in question.text.lower()
    assert not await chat.cards()
    chat.restart()
    reply = await chat.send(station)
    (card,) = await chat.cards()
    assert card["station"] == station
    assert [(s["kg"], s["reps"]) for s in card["sets"]] == [(60, 10)]
    assert "1. 60 кг × 10" in reply.text
    assert [event.event_type for event in await chat.events()] == [
        "clarification_requested",
        "entry_saved",
    ]


async def test_partial_numbers_merge_after_restart_but_cancel_discards_them(chat):
    first = "Жим сидя 60 кг на 10"
    partial, answer = "70 кг", "восемь повторов"
    chat.providers["answers"].update(
        {
            first: command("append", "Жим сидя", [item(60, 10, "kg")]),
            partial: command("append", sets=[item(70, load_kind="kg")]),
            answer: command("append", sets=[item(reps=8)]),
        }
    )
    await chat.send(first)
    question = await chat.send(partial)
    assert "повтор" in question.text.lower()
    chat.restart()
    merged = await chat.send(answer)
    (card,) = await chat.cards()
    assert [(s["kg"], s["reps"]) for s in card["sets"]] == [(60, 10), (70, 8)]
    assert "2. 70 кг × 8" in merged.text

    await chat.send(partial)
    chat.restart()
    cancelled = await chat.send("/cancel")
    assert "отменён" in cancelled.text.lower()
    before = await chat.cards()
    chat.restart()
    missing_weight = await chat.send(answer)
    assert "вес" in missing_weight.text.lower()
    assert await chat.cards() == before


@pytest.mark.parametrize("input_kind", ["text", "voice"])
async def test_two_exercises_backdated_replay_and_undated_followup(chat, input_kind):
    first = "Жим сидя 50 на 10"
    multiple = "Вчера жим сидя 55 на 10 и тяга сидя 60 на 12"
    yesterday = "2026-01-05"
    chat.providers["answers"].update(
        {
            first: command("append", "Жим сидя", [item(50, 10, "kg")]),
            multiple: [
                command("append", "Жим сидя", [item(55, 10, "kg")], training_date=yesterday),
                command("append", "Тяга сидя", [item(60, 12, "kg")], training_date=yesterday),
            ],
        }
    )
    await chat.send(first)
    chat.now += timedelta(minutes=2)  # Jan 6 in Moscow, still Jan 5 in UTC
    chat.providers["transcript"] = multiple
    uid = next(chat.ids)
    args = {"text": multiple} if input_kind == "text" else {"voice": {}}
    await chat.send(uid=uid, **args)
    replies = chat.telegram.sent[-2:]
    assert ["Жим сидя" in replies[0].text, "Тяга сидя" in replies[1].text] == [True, True]
    assert all(yesterday in r.text and "Сегодня" not in r.text for r in replies)
    chat.restart()
    await chat.send(uid=uid, **args)
    assert [r.text for r in chat.telegram.sent[-2:]] == [r.text for r in replies]
    assert chat.providers["texts"].count(multiple) == 1
    cards = {c["station"]: c for c in await chat.cards()}
    assert all(c["date"] == yesterday for c in cards.values())
    assert [s["kg"] for s in cards["Жим сидя"]["sets"]] == [50, 55]
    assert [s["kg"] for s in cards["Тяга сидя"]["sets"]] == [60]
    events = await chat.events()
    assert [(e.properties["training_date"], e.properties["input_type"]) for e in events[1:]] == [
        (yesterday, input_kind), (yesterday, input_kind)
    ]
    chat.providers["answers"]["65 на 8"] = command("append", sets=[item(65, 8, "kg")])
    await chat.send("65 на 8")
    current = (await chat.cards())[0]
    assert (current["station"], current["date"], current["sets"][0]["kg"]) == ("Тяга сидя", "2026-01-06", 65)


async def test_dated_batch_clarification_survives_restart_and_can_be_undone(chat):
    phrase = "31 декабря жим 50 на 8, тяга 30 кг и присед 45 на 10"
    target = "2025-12-31"
    chat.providers["answers"][phrase] = [
        command("append", "Жим", [item(50, 8, "kg")], training_date=target),
        command("append", "Тяга", [item(30, load_kind="kg")], training_date=target),
        command("append", "Присед", [item(45, 10, "kg")], training_date=target),
    ]
    question = await chat.send(phrase)
    assert "Тяга" in question.text and "повторы" in question.text
    assert not await chat.cards()
    chat.restart()
    chat.providers["answers"]["12 раз"] = command("append", sets=[item(reps=12)])
    reply = await chat.send("12 раз")
    cards = {c["station"]: c for c in await chat.cards()}
    assert len(cards) == 3 and all(c["date"] == target for c in cards.values())
    assert [(s["kg"], s["reps"]) for s in cards["Тяга"]["sets"]] == [(30, 12)]
    await chat.send(data=chat.button(reply, "Исправить"))
    chat.providers["answers"]["в последнем 9"] = command("edit", sets=[item(reps=9, position=-1)])
    edited = await chat.send("в последнем 9")
    assert target in edited.text and "45 кг × 9" in edited.text
    undone = await chat.send(data=chat.button(edited, "Отменить последнее изменение"))
    assert target in undone.text and "45 кг × 10" in undone.text


async def test_future_date_in_second_exercise_prevents_entire_save(chat):
    phrase = "Жим сегодня и тяга завтра"
    chat.providers["answers"][phrase] = [
        command("append", "Жим", [item(50, 8, "kg")]),
        command("append", "Тяга", [item(40, 12, "kg")], training_date="2026-01-06"),
    ]
    reply = await chat.send(phrase)
    assert "прошедшую дату" in reply.text
    assert not await chat.cards()


@pytest.mark.parametrize(
    "phrase,question",
    [
        ("Тяга сидя шесть плит на десять", "Какой вес в кг соответствует шести плитам?"),
        ("Жим сидя сто фунтов на восемь", "Укажите вес в кг, а не в фунтах."),
        ("Тяга с резинкой двенадцать раз", "Нагрузка резинки не поддерживается. Укажите вес в кг."),
    ],
)
async def test_unsupported_loads_clarify_without_creating_entries(chat, phrase, question):
    chat.providers["answers"][phrase] = command("clarify", question=question)
    reply = await chat.send(phrase)
    assert reply.text == question
    assert not await chat.cards()
    (event,) = await chat.events()
    assert event.event_type == "clarification_requested"


async def test_similar_station_names_and_another_user_remain_separate(chat):
    a = "Жим у окна 50 на 10"
    b = "Жим у двери 70 на 8"
    other = "Жим у окна 40 на 12"
    chat.providers["answers"].update(
        {
            a: command("append", "Жим у окна", [item(50, 10, "kg")]),
            b: command("append", "Жим у двери", [item(70, 8, "kg")]),
            other: command("append", "Жим у окна", [item(40, 12, "kg")]),
        }
    )
    await chat.send(a)
    await chat.send(b)
    second_owner = chat.owner + 1
    await chat.send(f"/allow {second_owner}")
    await chat.send(other, owner=second_owner)
    cards = {card["station"]: card for card in await chat.cards()}
    (foreign,) = await chat.cards(second_owner)
    assert set(cards) == {"Жим у окна", "Жим у двери"}
    assert cards["Жим у окна"]["sets"][0]["kg"] == 50
    assert cards["Жим у двери"]["sets"][0]["kg"] == 70
    assert foreign["sets"][0]["kg"] == 40
    assert len({card["station_id"] for card in [*cards.values(), foreign]}) == 3
    menu = await chat.send("/history")
    chat.button(menu, "Жим у окна")
    chat.button(menu, "Жим у двери")
    foreign_menu = await chat.send("/history", owner=second_owner)
    labels = [button.text for row in foreign_menu.reply_markup.inline_keyboard for button in row]
    assert "Жим у окна" in labels and "Жим у двери" not in labels


async def test_history_in_sentence_is_not_recorded_as_todays_fact(chat):
    previous = "Жим сидя 75 на 8"
    today = "В прошлый раз было 75 на 8, а сегодня жим сидя 70 на 8"
    show = "Покажи прошлую тренировку на жиме сидя"
    chat.providers["answers"].update(
        {
            previous: command("append", "Жим сидя", [item(75, 8, "kg")]),
            today: command("append", "Жим сидя", [item(70, 8, "kg")]),
            show: command("show", "Жим сидя"),
        }
    )
    await chat.send(previous)
    chat.now += timedelta(days=1)
    reply = await chat.send(today)
    current, old = await chat.cards()
    assert [(s["kg"], s["reps"]) for s in current["sets"]] == [(70, 8)]
    assert [(s["kg"], s["reps"]) for s in old["sets"]] == [(75, 8)]
    assert "Сегодня" in reply.text and "В прошлый раз" in reply.text
    before = await chat.cards()
    shown = await chat.send(show)
    assert "75 кг × 8" in shown.text and "2026-01-05" in shown.text
    assert await chat.cards() == before
    assert [event.event_type for event in await chat.events()] == [
        "entry_saved",
        "entry_saved",
        "history_requested",
    ]


async def test_edit_requires_button_even_if_provider_returns_edit(chat):
    first = "Жим сидя 70 на 8"
    correction = "Исправь последний подход на девять повторов"
    chat.providers["answers"].update(
        {
            first: command("append", "Жим сидя", [item(70, 8, "kg", rir=2)]),
            correction: command("edit", sets=[item(reps=9, position=-1)]),
        }
    )
    await chat.send(first)
    before = await chat.cards()
    gated = await chat.send(correction)
    assert "нажмите «Исправить»" in gated.text
    assert await chat.cards() == before
    await chat.send(data=chat.button(gated, "Исправить"))
    chat.restart()
    changed = await chat.send(correction)
    (card,) = await chat.cards()
    assert card["revision"] == 2
    assert (card["sets"][0]["kg"], card["sets"][0]["reps"], card["sets"][0]["rir"]) == (70, 9, 2)
    assert "Исправлено" in changed.text
    before = await chat.cards()
    gated_again = await chat.send(correction)
    assert "нажмите «Исправить»" in gated_again.text
    assert await chat.cards() == before
    assert [event.event_type for event in await chat.events()] == [
        "entry_saved",
        "entry_corrected",
    ]
