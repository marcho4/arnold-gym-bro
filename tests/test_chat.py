import asyncio

import pytest

from gym.application.chat import COACH_FAILED, FAILED, STALE_BUTTON, STALE_QUESTION
from gym.application.ports import CoachError, CoachReply, InterpreterError
from gym.application.views import (
    CancelPending,
    CardView,
    ChooseOption,
    DaysView,
    ExercisesView,
    HistoryView,
    ListDays,
    ListExercises,
    MessageView,
    OpenDay,
    OpenExercise,
    OpenHistory,
    QuestionView,
    Refresh,
    RepeatLast,
    Undo,
)
from gym.presentation.telegram.callbacks import CancelData, decode
from conftest import D1, D2, D3, Harness, op, s, said


def card_of(outcome) -> CardView:
    (view,) = outcome.views
    assert isinstance(view, CardView), view
    return view


async def test_saving_sets_shows_one_card_with_last_time_and_undo(bot):
    first = await bot.say("жим лёжа 60 на 12, 70 на 10", said(
        op("add", "жим лёжа", s(60, 12), s(70, 10, rir=1, note="тяжело")),
    ))
    card = card_of(first)
    assert first.saved and card.live
    assert card.exercise == "Жим лёжа" and card.date == D1
    assert [(x.kg, x.reps) for x in card.entry.sets] == [(60, 12), (70, 10)]
    assert card.entry.sets[1].note == "тяжело" and card.entry.sets[1].rir == 1
    assert card.notices == ("Жим лёжа: +2 подхода",)
    assert card.undo_revision is not None and card.previous is None
    (saved,) = await bot.events("entry_saved")
    assert saved[1]["set_count"] == 2 and saved[1]["input_type"] == "text"
    assert saved[1]["training_date"] == saved[1]["message_date"] == D1.isoformat()
    assert saved[1]["copied"] is False

    second = card_of(await bot.say("жим лёжа 65 на 10", said(op("add", "Жим лёжа", s(65, 10))),
                                   day=D2))
    assert second.date == D2 and second.previous.date == D1
    assert [x.kg for x in second.previous.sets] == [60, 70]


async def test_corrections_are_plain_messages_without_an_edit_mode(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12), s(70, 10), s(70, 8, note="тяжело"))))
    card = card_of(await bot.say("в последнем восемь... то есть девять", said(
        op("update", None, s(position=-1, reps=9)),
    )))
    _, context = bot.interpreter.calls[-1]
    assert context.focus_exercise == "Жим" and len(context.focus.sets) == 3
    assert [(x.kg, x.reps) for x in card.entry.sets] == [(60, 12), (70, 10), (70, 9)]
    assert card.entry.sets[2].note == "тяжело"
    assert card.notices == ("Жим: исправлен подход №3",)
    card = card_of(await bot.say("во втором 72,5", said(op("update", None, s(72.5, position=2)))))
    assert card.entry.sets[1].kg == 72.5
    assert [kind for kind, _ in await bot.events()].count("entry_corrected") == 2


async def test_short_follow_up_goes_to_the_exercise_in_focus(bot):
    await bot.say("жим 60 на 12", said(op("add", "Жим", s(60, 12))))
    card = card_of(await bot.say("ещё 70 на 8", said(op("add", None, s(70, 8)))))
    assert [(x.kg, x.reps) for x in card.entry.sets] == [(60, 12), (70, 8)]
    (entry,) = await bot.entries()
    assert entry.revision == 2


async def test_deleting_sets_is_immediate_and_undo_brings_them_back(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12), s(70, 10), s(80, 5))))
    card = card_of(await bot.say("удали второй", said(op("delete", None, s(position=2)))))
    assert [x.kg for x in card.entry.sets] == [60, 80]
    assert card.notices == ("Жим: удалён подход №2",)
    (deleted,) = await bot.events("entry_deleted")
    assert deleted[1]["whole_entry"] is False and deleted[1]["set_count"] == 1
    restored = card_of(await bot.press(Undo(card.undo_revision)))
    assert [x.kg for x in restored.entry.sets] == [60, 70, 80]
    assert restored.notices[0].startswith("Отменено удаление в «Жим»")
    assert await bot.events("entry_undone")


async def test_whole_entry_delete_and_undo_step_by_step(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12))))
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))))
    card = card_of(await bot.say("удали жим", said(op("delete", "жим"))))
    assert card.notices == (f"Удалена запись «Жим» за {D1:%d.%m}",)
    assert card.undo_revision is not None, "undo must be offered for the deleted entry"
    assert [e.exercise.name for e in await bot.entries()] == ["Тяга"]

    await bot.press(Undo())
    assert sorted(e.exercise.name for e in await bot.entries()) == ["Жим", "Тяга"]
    await bot.press(Undo())
    assert [e.exercise.name for e in await bot.entries()] == ["Жим"]
    await bot.press(Undo())
    assert await bot.entries() == []
    nothing = card_of(await bot.press(Undo()))
    assert nothing.warning == "Отменять нечего."


async def test_an_outdated_undo_button_cannot_undo_a_newer_state(bot):
    first = card_of(await bot.say("жим", said(op("add", "Жим", s(60, 12)))))
    await bot.say("ещё", said(op("add", None, s(70, 10))))
    refused = card_of(await bot.press(Undo(first.undo_revision)))
    assert "уже не отменить" in refused.warning
    (entry,) = await bot.entries()
    assert len(entry.sets) == 2


async def test_repeat_button_copies_working_values_and_spoken_repeat_takes_changes(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12, rir=2, note="легко"), s(70, 8))))
    exercise = (await bot.exercises())["Жим"]
    opened = card_of(await bot.press(OpenExercise(exercise.id), day=D2))
    assert opened.can_repeat and opened.entry is None and opened.previous.date == D1
    repeated = card_of(await bot.press(RepeatLast(exercise.id), day=D2))
    assert [(x.kg, x.reps, x.rir, x.note) for x in repeated.entry.sets] == [
        (60, 12, None, None), (70, 8, None, None)
    ]
    assert repeated.notices == (f"Жим: как {D1:%d.%m}, 2 подхода",)
    assert not repeated.can_repeat
    copied = [p for kind, p in await bot.events("entry_saved") if p["copied"]]
    assert copied and copied[0]["training_date"] == D2.isoformat()

    again = card_of(await bot.press(RepeatLast(exercise.id), day=D2))
    assert "уже есть подходы" in again.warning

    card = card_of(await bot.say("как в прошлый раз но в последнем 9", said(
        op("repeat", "Жим", s(position=-1, reps=9)),
    ), day=D3))
    assert [(x.kg, x.reps) for x in card.entry.sets] == [(60, 12), (70, 9)]


async def test_backdated_entries_keep_the_message_day_and_future_is_refused(bot):
    card = card_of(await bot.say("вчера жим 60 на 10", said(op("add", "Жим", s(60, 10), day=D1)),
                                 day=D2))
    assert card.date == D1 and card.today == D2
    assert card.notices == (f"Жим · {D1:%d.%m}: +1 подход",)
    card = card_of(await bot.say("ещё 70 на 8", said(op("add", None, s(70, 8))), day=D2))
    assert card.date == D1 and len(card.entry.sets) == 2
    for _, properties in await bot.events("entry_saved"):
        assert properties["training_date"] == D1.isoformat()
        assert properties["message_date"] == D2.isoformat()
    refused = card_of(await bot.say("завтра присед", said(op("add", "Присед", s(100, 5), day=D3)),
                                    day=D2))
    assert "ещё не наступило" in refused.warning
    assert {e.exercise.name for e in await bot.entries()} == {"Жим"}


async def test_unnamed_sets_without_focus_ask_with_recent_exercises_as_buttons(bot):
    await bot.say("жим и тяга", said(op("add", "Жим", s(60, 10)), op("add", "Тяга", s(45, 12))))
    asked = (await bot.say("60 на 12", said(op("add", None, s(60, 12))), day=D2)).views[0]
    assert isinstance(asked, QuestionView)
    assert asked.text == "Для какого упражнения?" and set(asked.options) == {"Жим", "Тяга"}
    assert await bot.events("clarification_requested")
    picked = card_of(await bot.press(ChooseOption(asked.pending_id, asked.options.index("Тяга")),
                                     day=D2))
    assert picked.exercise == "Тяга" and [x.kg for x in picked.entry.sets] == [60]
    assert len(bot.interpreter.calls) == 2, "a button choice needs no model call"
    stale = card_of(await bot.press(ChooseOption(asked.pending_id, 0), day=D2))
    assert stale.warning == STALE_QUESTION


async def test_ambiguous_short_name_offers_known_exercises_or_a_new_one(bot):
    await bot.say("два жима", said(op("add", "Жим лёжа", s(60, 10)), op("add", "Жим у окна", s(40, 10))))
    asked = (await bot.say("жим 50 на 10", said(op("add", "жим", s(50, 10))))).views[0]
    assert isinstance(asked, QuestionView)
    assert asked.options == ("Жим лёжа", "Жим у окна", "Новое: Жим")
    card = card_of(await bot.press(ChooseOption(asked.pending_id, asked.options.index("Новое: Жим"))))
    assert card.exercise == "Жим"
    assert set(await bot.exercises()) == {"Жим", "Жим лёжа", "Жим у окна"}


async def test_single_short_match_is_used_and_unknown_name_cannot_be_edited(bot):
    await bot.say("жим у окна", said(op("add", "Жим у окна", s(40, 10))))
    card = card_of(await bot.say("на жиме ещё 45 на 8", said(op("add", "жиме", s(45, 8)))))
    assert card.exercise == "Жим у окна" and len(card.entry.sets) == 2
    missing = card_of(await bot.say("исправь присед", said(op("update", "Присед", s(position=1, reps=5)))))
    assert "Не нашёл упражнение «Присед»" in missing.warning


async def test_model_question_is_remembered_and_the_answer_gets_the_context(bot):
    asked = (await bot.say("жим 60 на", said(question="Сколько повторов?", options=("10", "12")))).views[0]
    assert isinstance(asked, QuestionView) and asked.options == ("10", "12")
    assert await bot.entries() == []

    def answer(text, context):
        assert text == "12"
        assert context.pending.messages == ("жим 60 на",)
        assert context.pending.question == "Сколько повторов?"
        return said(op("add", "Жим", s(60, 12)))

    card = card_of(await bot.say("12", answer))
    assert [(x.kg, x.reps) for x in card.entry.sets] == [(60, 12)]
    await bot.say("ещё", said(op("add", None, s(60, 10))))
    _, context = bot.interpreter.calls[-1]
    assert context.pending is None


async def test_option_button_answers_like_typed_text_and_cancel_needs_no_model(bot):
    asked = (await bot.say("гантели 20 на 10", said(
        question="Это вес одной гантели или общий?", options=("на руку", "общий"),
    ))).views[0]

    def answer(text, context):
        assert text == "на руку" and context.pending.messages == ("гантели 20 на 10",)
        return said(op("add", "Жим гантелей", s(20, 10, load="kg_per_hand")))

    bot.interpreter.answers.append(answer)
    card = card_of(await bot.press(ChooseOption(asked.pending_id, 0)))
    assert card.entry.sets[0].load.value == "kg_per_hand"
    (_, saved), = await bot.events("entry_saved")
    assert saved["input_type"] == "button"

    await bot.say("жим 60", said(question="Сколько повторов?"))
    calls = len(bot.interpreter.calls)
    cancelled = card_of(await bot.say("Отмена!"))
    assert cancelled.notices == ("Ввод отменён.",) and len(bot.interpreter.calls) == calls
    assert card_of(await bot.press(CancelPending())).notices == ("Отменять нечего.",)


async def test_coach_answer_is_remembered_and_shapes_the_next_message(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12))))
    bot.coach.replies.append(CoachReply("План на 3 дня: …", {"goal": "масса", "age": 30}))
    outcome = await bot.say("составь программу, мне 30, цель — масса", said(coach=True))
    (answer,) = outcome.views
    assert isinstance(answer, MessageView) and not answer.live and answer.text == (
        "План на 3 дня: …\n\n✅ В профиль: Возраст: 30 лет; Цель: масса. Открыть: /profile"
    )
    assert not outcome.saved
    _, context, _ = bot.coach.calls[-1]
    assert context.history[0]["exercise"] == "Жим" and context.metrics["totals"]["sets"] == 1
    async with bot.uow(read_only=True) as unit:
        memory = await unit.coach.get(bot.owner)
    assert memory.profile == {"goal": "масса", "age": 30, "age_on": D1.isoformat()}
    assert [t["role"] for t in memory.turns] == ["user", "assistant"]
    assert await bot.events("coach_answered")

    bot.coach.replies.append(CoachReply("Отлично"))
    await bot.say("да, давай", said(coach=True))
    _, context = bot.interpreter.calls[-1]
    assert context.coach_reply == "План на 3 дня: …"
    _, coach_context, _ = bot.coach.calls[-1]
    assert coach_context.profile == {"goal": "масса", "age": 30}
    assert len(coach_context.conversation) == 2


async def test_one_message_can_save_sets_and_ask_the_coach(bot):
    bot.coach.replies.append(CoachReply("Да, пора +2,5 кг."))
    outcome = await bot.say("записал жим 60 на 10, пора повышать?", said(
        op("add", "Жим", s(60, 10)), coach=True,
    ))
    card, answer = outcome.views
    assert isinstance(card, CardView) and isinstance(answer, MessageView)
    assert outcome.saved and answer.text == "Да, пора +2,5 кг."


async def test_model_failures_are_reported_once_and_replayed(bot):
    uid = next(bot.ids)
    failed = await bot.say("жим", InterpreterError("timeout"), uid=uid)
    (message,) = failed.views
    assert message == MessageView(FAILED, live=True)
    again = await bot.say("жим", uid=uid)
    assert again.views == failed.views and len(bot.interpreter.calls) == 1
    assert len(await bot.events("processing_failed")) == 1

    bot.coach.replies.append(CoachError("down"))
    (coach_failed,) = (await bot.say("как дела?", said(coach=True))).views
    assert coach_failed.text == COACH_FAILED
    async with bot.uow(read_only=True) as unit:
        assert (await unit.coach.get(bot.owner)).turns == []


async def test_a_redelivered_update_is_applied_once(bot):
    uid = next(bot.ids)
    await bot.say("жим", said(op("add", "Жим", s(60, 12))), uid=uid)
    replay = await bot.say("жим", uid=uid)
    assert card_of(replay).exercise == "Жим"
    (entry,) = await bot.entries()
    assert len(entry.sets) == 1 and len(bot.interpreter.calls) == 1


async def test_concurrent_deliveries_of_one_update_write_once(uow):
    first, second = Harness(uow), Harness(uow)
    second.owner = first.owner
    first.interpreter.answers.append(said(op("add", "Жим", s(60, 12))))
    second.interpreter.answers.append(said(op("add", "Жим", s(60, 12))))
    uid = next(first.ids)
    await asyncio.gather(first.say("жим", uid=uid), second.say("жим", uid=uid))
    (entry,) = await first.entries()
    assert len(entry.sets) == 1


async def test_an_invalid_part_rejects_the_whole_message(bot):
    card = card_of(await bot.say("жим 60 на 10 и тяга 45", said(
        op("add", "Жим", s(60, 10)), op("add", "Тяга", s(45)),
    )))
    assert card.warning == "Подход 1: сколько повторов?"
    assert await bot.entries() == [] and await bot.exercises() == {}
    assert await bot.events("entry_saved") == []


async def test_focus_expires_with_the_day(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12))))
    asked = (await bot.say("70 на 8", said(op("add", None, s(70, 8))), day=D2)).views[0]
    assert isinstance(asked, QuestionView)
    _, context = bot.interpreter.calls[-1]
    assert context.focus_exercise is None


async def test_spoken_undo_and_moving_sets_between_exercises(bot):
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12), s(50, 10))))
    card = card_of(await bot.say("это была гребля", said(
        op("delete", "Тяга"), op("add", "Гребля", s(45, 12), s(50, 10)),
    )))
    assert card.exercise == "Гребля" and set(await bot.exercises()) == {"Гребля"}
    card = card_of(await bot.say("отмени", said(op("undo"))))
    assert card.notices[0].startswith("Отменено добавление в «Гребля»")
    assert set(await bot.exercises()) == set()
    await bot.say("отмени", said(op("undo")))
    assert set(await bot.exercises()) == {"Тяга"}


async def test_exercise_list_history_pages_and_events(bot):
    names = [f"Упражнение {n}" for n in range(10)]
    await bot.say("много", said(*(op("add", name, s(10, 10)) for name in names)))
    page = (await bot.press(ListExercises())).views[0]
    assert isinstance(page, ExercisesView) and page.total == 10 and len(page.items) == 8
    rest = (await bot.press(ListExercises(8))).views[0]
    assert len(rest.items) == 2

    for day in range(1, 8):
        await bot.say("жим", said(op("add", "Жим", s(60 + day, 10))), day=D1.replace(day=day))
    exercise = (await bot.exercises())["Жим"]
    history = (await bot.press(OpenHistory(exercise.id))).views[0]
    assert isinstance(history, HistoryView) and len(history.entries) == 5 and history.has_more
    assert history.entries[0].date == D1.replace(day=7)
    older = (await bot.press(OpenHistory(exercise.id, 5))).views[0]
    assert len(older.entries) == 2 and not older.has_more
    shown = await bot.events("history_requested")
    assert shown and shown[-1][1]["input_type"] == "button"
    assert shown[-1][1]["station_id"] == exercise.id


async def test_day_overview_refresh_and_live_message_tracking(bot):
    added = card_of(await bot.say("два", said(op("add", "Жим", s(60, 10)), op("add", "Тяга", s(45, 12)))))
    assert added.exercise == "Тяга" and added.others == ()
    day = card_of(await bot.press(OpenDay()))
    assert day.exercise is None and [e.exercise for e in day.others] == ["Жим", "Тяга"]
    refreshed = card_of(await bot.press(Refresh()))
    assert refreshed.warning == STALE_BUTTON and refreshed.exercise == "Тяга" and refreshed.others == ()
    assert await bot.chat.swap_live_message(bot.owner, 10) is None
    assert await bot.chat.swap_live_message(bot.owner, 11) == 10
    assert await bot.chat.swap_live_message(bot.owner, 11) is None


async def test_a_day_shows_every_exercise_and_steps_between_workout_days(bot):
    await bot.say("два", said(op("add", "Жим", s(60, 12), s(70, 10)),
                              op("add", "Тяга", s(45, 12), note="плечо")))
    await bot.say("присед", said(op("add", "Присед", s(100, 5))), day=D3)

    first = card_of(await bot.press(OpenDay(D1), day=D3))
    assert first.exercise is None and first.date == D1 and first.today == D3
    assert [(e.exercise, len(e.sets)) for e in first.others] == [("Жим", 2), ("Тяга", 1)]
    assert first.others[1].session_note == "плечо"
    assert (first.earlier, first.later) == (None, D3)
    rest = card_of(await bot.press(OpenDay(D2), day=D3))
    assert rest.others == () and (rest.earlier, rest.later) == (D1, D3)
    last = card_of(await bot.press(OpenDay(D3), day=D3))
    assert [e.exercise for e in last.others] == ["Присед"] and (last.earlier, last.later) == (D1, None)
    assert card_of(await bot.press(OpenDay(D3), day=D2)).date == D2, "no days from the future"
    empty_today = card_of(await bot.press(OpenDay(), day=D3.replace(day=20)))
    assert (empty_today.earlier, empty_today.later) == (D3, None)

    # Looking around does not move the focus: a short follow-up still goes to the squat.
    card = card_of(await bot.say("ещё", said(op("add", None, s(100, 5))), day=D3))
    assert card.exercise == "Присед" and len(card.entry.sets) == 2


async def test_spoken_day_request_keeps_focus_is_logged_and_replayed(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 12))))
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))), day=D2)
    uid = next(bot.ids)
    shown = await bot.say("что я делал вчера", said(op("day", day=D1)), day=D2, uid=uid)
    card = card_of(shown)
    assert not shown.saved and card.exercise is None and card.date == D1
    assert [e.exercise for e in card.others] == ["Жим"] and card.later == D2
    assert bot.interpreter.calls[-1][1].training_days == (D2, D1)
    (event,) = await bot.events("day_requested")
    assert event[1]["training_date"] == D1.isoformat()
    assert event[1]["message_date"] == D2.isoformat()

    replayed = card_of(await bot.say("что я делал вчера", day=D2, uid=uid))
    assert replayed.date == D1 and replayed.exercise is None
    card = card_of(await bot.say("ещё", said(op("add", None, s(50, 10))), day=D2))
    assert card.exercise == "Тяга" and card.date == D2 and len(card.entry.sets) == 2

    future = card_of(await bot.say("что будет завтра", said(op("day", day=D3)), day=D2))
    assert future.warning == "12.03 ещё не наступило."
    mixed = card_of(await bot.say("ещё и покажи день", said(
        op("add", None, s(55, 10)), op("day"),
    ), day=D2))
    assert mixed.exercise is None and mixed.date == D2 and mixed.notices == ("Тяга: +1 подход",)
    assert mixed.undo_revision is not None


async def test_days_list_groups_the_journal_by_date_and_pages(bot):
    for day in range(1, 10):
        operations = [op("add", "Жим", s(60, 10), s(60, 8))]
        if day % 2:
            operations.append(op("add", "Тяга", s(45, 12)))
        await bot.say("день", said(*operations), day=D1.replace(day=day))
    page = (await bot.press(ListDays(), day=D1.replace(day=20))).views[0]
    assert isinstance(page, DaysView) and page.has_more and page.offset == 0
    assert [item.date.day for item in page.items] == [9, 8, 7, 6, 5, 4, 3]
    assert page.items[0].exercises == ("Жим", "Тяга") and page.items[0].set_count == 3
    assert page.items[1].exercises == ("Жим",) and page.items[1].set_count == 2
    older = (await bot.press(ListDays(7))).views[0]
    assert [item.date.day for item in older.items] == [2, 1] and not older.has_more
    beyond = (await bot.press(ListDays(70))).views[0]
    assert beyond.items == () and beyond.offset == 70


async def test_users_never_see_each_other(uow):
    alice, bob = Harness(uow), Harness(uow)
    await alice.say("жим", said(op("add", "Жим", s(60, 12))))
    exercise = (await alice.exercises())["Жим"]
    foreign = (await bob.press(OpenExercise(exercise.id))).views[0]
    assert isinstance(foreign, ExercisesView) and foreign.notice == "Упражнение не найдено."
    await bob.say("жим", said(op("add", "Жим", s(100, 1))))
    assert [e.sets[0].kg for e in await alice.entries()] == [60]
    assert (await bob.exercises())["Жим"].id != exercise.id
    alice_card = card_of(await alice.press(Refresh()))
    refused = card_of(await bob.press(Undo(alice_card.undo_revision)))
    assert "уже не отменить" in refused.warning


@pytest.mark.parametrize("word", ["нет", "стоп", "Не надо."])
async def test_cancel_words_only_cancel_an_open_question(bot, word):
    await bot.say("жим", said(question="Сколько повторов?"))
    assert card_of(await bot.say(word)).notices == ("Ввод отменён.",)


async def test_mixed_coach_failure_keeps_card_live_and_replay_finishes_coach(bot):
    uid = next(bot.ids)
    bot.coach.replies.append(CoachError("down"))
    outcome = await bot.say(
        "жим 60 на 10, пора повышать?",
        said(op("add", "Жим", s(60, 10)), coach=True),
        uid=uid,
    )
    card, failure = outcome.views
    assert outcome.saved and isinstance(card, CardView) and card.live
    assert failure == MessageView(COACH_FAILED, live=False)
    assert len(await bot.events("processing_failed")) == 1
    async with bot.uow(read_only=True) as unit:
        saved = await unit.updates.get(uid, bot.owner)
    assert saved == {"journal": True, "coach_pending": True}

    # Replay finishes the pending coach answer without re-running interpreter or duplicating sets.
    bot.coach.replies.append(CoachReply("Да, добавь 2,5 кг."))
    finished = await bot.say("жим 60 на 10, пора повышать?", uid=uid)
    replayed_card, answer = finished.views
    assert isinstance(replayed_card, CardView) and replayed_card.exercise == "Жим"
    assert answer == MessageView("Да, добавь 2,5 кг.", live=False)
    (entry,) = await bot.entries()
    assert len(entry.sets) == 1 and len(bot.interpreter.calls) == 1
    async with bot.uow(read_only=True) as unit:
        saved = await unit.updates.get(uid, bot.owner)
    assert saved == {"journal": True, "coach": "Да, добавь 2,5 кг."}

    # A further replay returns the cached coach answer without calling coach again.
    cached = await bot.say("жим 60 на 10, пора повышать?", uid=uid)
    assert cached.views[1] == MessageView("Да, добавь 2,5 кг.", live=False)
    assert len(bot.coach.calls) == 2


@pytest.mark.parametrize("action", [OpenDay(), ListDays(), ListExercises()])
async def test_navigation_clears_pending_question_and_stays_read_only_when_empty(bot, action):
    await bot.say("жим 60", said(question="Сколько повторов?"))
    async with bot.uow(read_only=True) as unit:
        assert (await unit.chat.get(bot.owner)).pending is not None

    await bot.press(action)
    async with bot.uow(read_only=True) as unit:
        assert (await unit.chat.get(bot.owner)).pending is None

    # Fast path: with no pending question, navigation uses only read_only transactions.
    modes: list[bool] = []
    real_uow = bot.chat.uow

    def spy_uow(*, read_only: bool = False):
        modes.append(read_only)
        return real_uow(read_only=read_only)

    bot.chat.uow = spy_uow
    try:
        await bot.press(action)
    finally:
        bot.chat.uow = real_uow
    assert modes == [True]


async def test_stale_cancel_button_does_not_cancel_a_newer_pending_question(bot):
    assert decode(CancelData(pid="a1b2c3").pack()) == CancelPending("a1b2c3")
    assert decode(CancelData().pack()) == CancelPending(None)

    first = (await bot.say("жим 60", said(question="Сколько повторов?"))).views[0]
    second = (await bot.say("тяга 45", said(question="Сколько подходов?"))).views[0]
    assert isinstance(first, QuestionView) and isinstance(second, QuestionView)
    assert first.pending_id != second.pending_id

    stale = card_of(await bot.press(CancelPending(first.pending_id)))
    assert stale.warning == STALE_QUESTION
    async with bot.uow(read_only=True) as unit:
        pending = (await unit.chat.get(bot.owner)).pending
    assert pending is not None and pending.id == second.pending_id

    cancelled = card_of(await bot.press(CancelPending(second.pending_id)))
    assert cancelled.notices == ("Ввод отменён.",)
    again = card_of(await bot.press(CancelPending(second.pending_id)))
    assert again.warning == STALE_QUESTION


async def test_warmup_sets_survive_update_repeat_and_pending_disambiguation(bot):
    card = card_of(await bot.say("разминка и рабочий", said(
        op("add", "Жим", s(40, 12, is_warmup=True), s(60, 10)),
    )))
    assert [(x.kg, x.is_warmup) for x in card.entry.sets] == [(40, True), (60, False)]
    assert card.notices == ("Жим: +2 подхода",)

    # Toggle is_warmup via update (False -> True, then True -> False).
    card = card_of(await bot.say("второй тоже разминочный", said(
        op("update", None, s(position=2, is_warmup=True)),
    )))
    assert [x.is_warmup for x in card.entry.sets] == [True, True]
    card = card_of(await bot.say("второй рабочий", said(
        op("update", None, s(position=2, is_warmup=False)),
    )))
    assert [x.is_warmup for x in card.entry.sets] == [True, False]

    # Repeat preserves is_warmup and allows patching it.
    exercise = (await bot.exercises())["Жим"]
    repeated = card_of(await bot.press(RepeatLast(exercise.id), day=D2))
    assert [(x.kg, x.is_warmup) for x in repeated.entry.sets] == [(40, True), (60, False)]

    patched_repeat = card_of(await bot.say("как в прошлый раз но первый рабочий", said(
        op("repeat", "Жим", s(position=1, is_warmup=False)),
    ), day=D3))
    assert [(x.kg, x.is_warmup) for x in patched_repeat.entry.sets] == [(40, False), (60, False)]

    # Pending exercise choice round-trips is_warmup through Operation.to_dict / from_dict.
    asked = (await bot.say("разминка 30 на 15", said(
        op("add", None, s(30, 15, is_warmup=True)),
    ), day=D3.replace(day=13))).views[0]
    assert isinstance(asked, QuestionView)
    picked = card_of(await bot.press(
        ChooseOption(asked.pending_id, asked.options.index("Жим")),
        day=D3.replace(day=13),
    ))
    assert [(x.kg, x.reps, x.is_warmup) for x in picked.entry.sets] == [(30, 15, True)]
