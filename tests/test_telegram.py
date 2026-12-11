"""End-to-end tests through Telegram and provider wire fixtures."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

from gym.ai import MAX_VOICE_BYTES
from gym.telegram.replies import ResultSender
from wire import COPY, EDIT, FIRST, command, item


@pytest.mark.parametrize("ending", ["\n", "\n\n", " \n"])
async def test_long_reply_with_trailing_note_whitespace_keeps_buttons(ending):
    message = SimpleNamespace(answer=AsyncMock())
    await ResultSender().send(
        message,
        {
            "text": "а" * 2000 + ending,
            "buttons": [[{"text": "Исправить", "data": "edit"}]],
        },
    )
    replies = message.answer.call_args_list
    assert all(call.args[0].strip() for call in replies)
    assert "".join(call.args[0] for call in replies) == "а" * 2000
    assert replies[-1].kwargs["reply_markup"].inline_keyboard[0][0].callback_data == "edit"


async def test_two_days_voice_repeat_edit_undo_and_metrics(chat):
    first_reply = await chat.send(voice={"file_size": len(chat.telegram.voice)})
    assert "1. 60 кг × 12" in first_reply.text
    (original,) = await chat.cards()
    assert [s["reps"] for s in original["sets"]] == [12, 10, 8]
    assert [s["rir"] for s in original["sets"]] == [None, None, 1]
    assert [s["note"] for s in original["sets"]] == [None, None, "тяжёлый"]
    assert original["next_time"] == "Девять повторов"
    chat.now += timedelta(minutes=2)  # Midnight in Moscow
    menu = await chat.send("/history")
    view = await chat.send(data=chat.button(menu, "Жим у окна"))
    assert "2026-01-05" in view.text and "тяжёлый" in view.text
    chat.button(view, "Повторить как тогда")
    assert await chat.cards() == [original]
    saved = await chat.send(COPY)
    current, old = await chat.cards()
    assert old == original
    assert [(s["kg"], s["reps"]) for s in current["sets"]] == [(60, 12), (70, 10), (70, 9)]
    assert all(s["rir"] is None and s["note"] is None for s in current["sets"])
    assert current["next_time"] is None and current["session_note"] is None
    assert "Сегодня" in saved.text and "В прошлый раз" in saved.text
    await chat.send(data=chat.button(saved, "Исправить"))
    changed = await chat.send(EDIT)
    assert (await chat.cards())[0]["sets"][-1]["reps"] == 8
    undo = chat.button(changed, "Отменить последнее изменение")
    restored = await chat.send(data=undo)
    assert all(
        b.text != "Отменить последнее изменение"
        for row in restored.reply_markup.inline_keyboard
        for b in row
    )
    await chat.send(data=undo)
    current, old = await chat.cards()
    assert current["revision"] == 3 and current["sets"][-1]["reps"] == 9 and old == original
    events = await chat.events()
    assert [e.event_type for e in events] == [
        "entry_saved",
        "history_requested",
        "entry_saved",
        "entry_corrected",
        "entry_undone",
    ]
    assert [e.properties["input_type"] for e in events if e.event_type == "entry_saved"] == [
        "voice",
        "text",
    ]

    report = Path(__file__).resolve().parents[1] / "sql" / "pilot.sql"
    async with chat.sessions() as session:
        rows = (await session.execute(text(report.read_text()))).mappings()
        participant = next(row for row in rows if row["user_id"] == chat.owner)
    assert participant["active_training_dates"] == 2
    assert (
        participant["returned_later_for_history"]
        and participant["saved_after_history_same_station"]
    )


async def test_voice_text_same_content_and_group_ignored(chat):
    assert await chat.send(voice={}, group=True) is None
    await chat.send(voice={})
    owner2 = chat.owner + 1
    await chat.send(f"/allow {owner2}")
    await chat.send(FIRST, owner=owner2)
    (a,) = await chat.cards()
    (b,) = await chat.cards(owner2)
    for field in ("sets", "date", "session_note", "next_time", "station"):
        assert a[field] == b[field]
    assert chat.telegram.downloads == ["file"] and chat.providers["voice"] == 1


async def test_append_replay_and_transport_failure_after_commit(chat):
    await chat.send(FIRST)
    uid = next(chat.ids)
    chat.providers["answers"]["70 на 10"] = command("append", sets=[item(70, 10, "kg")])
    chat.telegram.fail_send = True
    assert await chat.send("70 на 10", uid=uid) is None
    await chat.send("70 на 10", uid=uid)
    (card,) = await chat.cards()
    assert len(card["sets"]) == 4 and card["revision"] == 2 and card["sets"][-1]["reps"] == 10
    assert card["next_time"] == "Девять повторов"
    assert chat.providers["texts"].count("70 на 10") == 1
    assert len(await chat.events()) == 2


async def test_foreign_button_and_stale_double_repeat(chat):
    reply = await chat.send(FIRST)
    edit = chat.button(reply, "Исправить")
    await chat.send(f"/allow {chat.owner + 1}")
    other = await chat.send(data=edit, owner=chat.owner + 1)
    assert "Жим у окна" not in other.text and not await chat.cards(chat.owner + 1)
    chat.now += timedelta(days=1)
    await chat.send(data=edit)
    assert len(await chat.cards()) == 1
    menu = await chat.send("/history")
    previous = await chat.send(data=chat.button(menu, "Жим у окна"))
    copy = chat.button(previous, "Повторить как тогда")
    await chat.send(data=copy)
    await chat.send(data=copy)
    assert [c["revision"] for c in await chat.cards()] == [1, 1]
    assert chat.providers["texts"] == [FIRST]


async def test_button_on_inaccessible_message_still_replies_in_private_chat(chat):
    reply = await chat.send(FIRST)
    menu = chat.button(reply, "Мои тренажёры")
    answer = await chat.send(data=menu, inaccessible=True)
    assert answer is not None and answer.chat_id == chat.owner
    assert answer.text == "Мои тренажёры"
    assert await chat.send(data=menu, inaccessible=True, group=True) is None


@pytest.mark.parametrize(
    "failure", ["duration", "metadata", "actual_size", "broken_audio", "stt_timeout", "schema"]
)
async def test_failure_is_atomic_and_history_available(chat, failure):
    await chat.send(FIRST)
    if failure == "schema":
        chat.providers["answers"]["сломано"] = {"action": "append"}
        reply = await chat.send("сломано")
    else:
        voice = (
            {"duration": 91}
            if failure == "duration"
            else {"file_size": MAX_VOICE_BYTES + 1}
            if failure == "metadata"
            else {}
        )
        if failure == "actual_size":
            chat.telegram.voice = bytes(MAX_VOICE_BYTES + 1)
        if failure == "broken_audio":
            chat.telegram.voice = b"broken"
        chat.providers["fail_stt"] = failure == "stt_timeout"
        reply = await chat.send(voice=voice)
    assert reply is not None and "удалось" in reply.text.lower()
    assert (await chat.cards())[0]["revision"] == 1
    assert [e.event_type for e in await chat.events()] == ["entry_saved", "processing_failed"]
    listing = await chat.send("/history")
    assert "1. 60 кг × 12" in (await chat.send(data=chat.button(listing, "Жим у окна"))).text
    if failure in ("duration", "metadata"):
        assert chat.telegram.downloads == []


async def test_history_question_during_pending_input_never_saves_draft(chat):
    await chat.send(FIRST)
    chat.now += timedelta(days=1)
    chat.providers["answers"]["50 на 7"] = command("append", sets=[item(50, 7, "kg")])
    await chat.send("50 на 7")
    before = await chat.cards()
    question = "Сколько я делал на жиме у окна?"
    chat.providers["answers"][question] = command("show", station="Жим у окна")
    reply = await chat.send(question)
    assert "60 кг × 12" in reply.text
    assert await chat.cards() == before


async def test_station_answer_completes_pending_repeat(chat):
    await chat.send(FIRST)
    chat.now += timedelta(days=1)
    await chat.send("всё как тогда")
    assert len(await chat.cards()) == 1
    chat.providers["answers"]["Жим у окна"] = command("show", station="Жим у окна")
    await chat.send("Жим у окна")
    today, previous = await chat.cards()
    assert [s["reps"] for s in today["sets"]] == [s["reps"] for s in previous["sets"]]
    assert today["next_time"] is None


async def test_sparse_repeat_from_provider_needs_confirmation_for_other_sets(chat):
    await chat.send(FIRST)
    chat.now += timedelta(days=1)
    menu = await chat.send("/history")
    await chat.send(data=chat.button(menu, "Жим у окна"))
    phrase = "В последнем девять"
    chat.providers["answers"][phrase] = command("repeat", sets=[item(reps=9, position=-1)])
    prompt = await chat.send(phrase)
    assert "Остальные подходы" in prompt.text
    assert len(await chat.cards()) == 1
    await chat.send("да")
    assert [s["reps"] for s in (await chat.cards())[0]["sets"]] == [12, 10, 9]


async def test_stranger_is_denied_until_admin_allows_and_after_deny(chat):
    friend = chat.owner + 7
    denied = await chat.send(FIRST, owner=friend)
    assert str(friend) in denied.text and "закрытый" in denied.text
    await chat.send(voice={}, owner=friend)
    assert chat.telegram.downloads == []
    assert not await chat.cards(friend) and chat.providers["texts"] == []

    reply = await chat.send(FIRST)
    edit = chat.button(reply, "Исправить")
    assert await chat.send(data=edit, owner=friend) is None  # buttons are ignored silently

    assert "может пользоваться" in (await chat.send(f"/allow {friend}")).text
    assert "уже есть" in (await chat.send(f"/allow {friend}")).text
    assert str(friend) in (await chat.send("/users")).text
    await chat.send(FIRST, owner=friend)
    assert len(await chat.cards(friend)) == 1

    assert "только администратору" in (await chat.send(f"/allow {friend + 1}", owner=friend)).text
    assert "закрытый" in (await chat.send(FIRST, owner=friend + 1)).text

    assert "закрыт" in (await chat.send(f"/deny {friend}")).text
    assert "закрытый" in (await chat.send(FIRST, owner=friend)).text
    assert "не было" in (await chat.send(f"/deny {friend}")).text
    assert "администратор" in (await chat.send(f"/deny {chat.owner}")).text
    assert "Использование" in (await chat.send("/allow vasya")).text
