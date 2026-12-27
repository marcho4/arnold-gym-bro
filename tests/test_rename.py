from gym.application.commands import Action, Operation
from gym.application.journal import STALE_UNDO
from gym.application.views import (
    CardView,
    ChooseOption,
    ExercisesView,
    HistoryView,
    OpenHistory,
    QuestionView,
    RenameExercise,
    Undo,
)
from conftest import D1, D2, D3, op, s, said


def rename(exercise: str | None, new_name: str | None) -> Operation:
    return Operation(Action.RENAME, exercise, new_name=new_name)


def card_of(outcome) -> CardView:
    (view,) = outcome.views
    assert isinstance(view, CardView), view
    return view


def sets_of(entry) -> tuple:
    return tuple((item.kg, item.reps) for item in entry.sets)


async def journal(bot) -> list[tuple]:
    return sorted((e.exercise.name, e.date, sets_of(e)) for e in await bot.entries())


async def test_spoken_rename_changes_the_whole_history_and_undo_restores_it(bot):
    await bot.say("жим", said(op("add", "Жим лежак", s(60, 10))), day=D1)
    await bot.say("жим", said(op("add", "Жим лежак", s(65, 8))), day=D2)
    card = card_of(await bot.say("переименуй в жим лёжа", said(rename(None, "жим лёжа")), day=D2))
    assert card.exercise == "Жим лёжа" and card.date == D2
    assert card.notices == ("Переименовано: «Жим лежак» → «Жим лёжа»",)
    assert card.undo_rename and card.undo_revision is None
    assert set(await bot.exercises()) == {"Жим лёжа"}
    history = (await bot.press(OpenHistory(card.exercise_id), day=D2)).views[0]
    assert isinstance(history, HistoryView) and history.exercise == "Жим лёжа"
    assert len(history.entries) == 2
    ((_, event),) = await bot.events("exercise_renamed")
    assert event["station_id"] == card.exercise_id and event["target_station_id"] is None

    undone = card_of(await bot.press(Undo(rename_id=card.undo_rename), day=D2))
    assert undone.exercise == "Жим лежак"
    assert undone.notices == ("Отменено переименование: снова «Жим лежак»",)
    assert set(await bot.exercises()) == {"Жим лежак"}
    assert await bot.events("exercise_rename_undone")
    # The undo stack goes on with the changes before the rename.
    again = card_of(await bot.press(Undo(), day=D2))
    assert again.notices[0].startswith("Отменено добавление в «Жим лежак»")


async def test_case_or_yo_only_rename_keeps_the_same_exercise(bot):
    card = card_of(await bot.say("жим", said(op("add", "Жим лежа", s(60, 10)))))
    renamed = card_of(await bot.say("переименуй", said(rename(None, "Жим лёжа"))))
    assert renamed.exercise_id == card.exercise_id and renamed.exercise == "Жим лёжа"
    assert set(await bot.exercises()) == {"Жим лёжа"}


async def test_a_taken_name_merges_the_exercises_and_one_undo_splits_them_back(bot):
    await bot.say("жим", said(op("add", "Жим лёжа", s(60, 10))), day=D1)
    await bot.say("жим", said(op("add", "Жим лёжа", s(70, 5))), day=D3)
    await bot.say("жим", said(op("add", "Жим лежак", s(62, 10))), day=D2)
    await bot.say("жим", said(op("add", "Жим лежак", s(75, 3))), day=D3)
    before = await journal(bot)

    card = card_of(await bot.say("переименуй в жим лёжа", said(rename(None, "Жим лёжа")), day=D3))
    assert card.exercise == "Жим лёжа" and card.date == D3
    assert card.notices == ("«Жим лежак» объединено с «Жим лёжа»: 2 записи",)
    # The same day is one entry: the merged sets follow the ones already there.
    assert sets_of(card.entry) == ((70, 5), (75, 3))
    assert set(await bot.exercises()) == {"Жим лёжа"}
    assert await journal(bot) == [
        ("Жим лёжа", D1, ((60, 10),)),
        ("Жим лёжа", D2, ((62, 10),)),
        ("Жим лёжа", D3, ((70, 5), (75, 3))),
    ]
    assert card.undo_rename and card.undo_revision is None

    undone = card_of(await bot.press(Undo(rename_id=card.undo_rename), day=D3))
    assert undone.exercise == "Жим лежак"
    assert undone.notices == ("Отменено объединение «Жим лежак» с «Жим лёжа»",)
    assert await journal(bot) == before
    assert set(await bot.exercises()) == {"Жим лёжа", "Жим лежак"}
    # The merge left no trace in the undo stack: the last add comes next.
    again = card_of(await bot.press(Undo(), day=D3))
    assert again.notices[0].startswith("Отменено добавление в «Жим лежак»")


async def test_a_hidden_namesake_is_revived_quietly(bot):
    await bot.say("гребля", said(op("add", "Гребля", s(40, 10))))
    await bot.say("удали", said(op("delete", "Гребля")))
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))))
    card = card_of(await bot.say("переименуй", said(rename(None, "гребля"))))
    assert card.exercise == "Гребля" and card.notices == ("Переименовано: «Тяга» → «Гребля»",)
    assert await journal(bot) == [("Гребля", D1, ((45, 12),))]
    card_of(await bot.say("отмени", said(op("undo"))))
    assert await journal(bot) == [("Тяга", D1, ((45, 12),))]


async def test_rename_undo_waits_until_later_changes_are_undone(bot):
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))))
    card = card_of(await bot.say("переименуй", said(rename("Тяга", "Тяга блока"))))
    rename_id = card.undo_rename
    later = card_of(await bot.say("ещё", said(op("add", None, s(50, 10)))))
    assert later.undo_revision and later.undo_rename is None

    stale = card_of(await bot.press(Undo(rename_id=rename_id)))
    assert stale.warning == STALE_UNDO and set(await bot.exercises()) == {"Тяга блока"}

    first = card_of(await bot.press(Undo()))
    assert first.notices[0].startswith("Отменено добавление в «Тяга блока»")
    assert first.undo_rename == rename_id
    second = card_of(await bot.say("отмени", said(op("undo"))))
    assert second.notices == ("Отменено переименование: снова «Тяга»",)
    assert set(await bot.exercises()) == {"Тяга"}


async def test_rename_button_asks_offers_similar_names_and_takes_any_answer(bot):
    await bot.say("жим", said(op("add", "Жим лёжа", s(60, 10))), day=D1)
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))), day=D1)
    card = card_of(await bot.say("жим", said(op("add", "Жим лежак", s(62, 8))), day=D2))

    asked = (await bot.press(RenameExercise(card.exercise_id), day=D2)).views[0]
    assert isinstance(asked, QuestionView)
    assert asked.text.startswith("Как назвать «Жим лежак»?")
    assert asked.options == ("Жим лёжа", "Тяга")  # the look-alike first, then recent ones

    # A picked exercise needs neither the classifier nor the interpreter.
    classified, interpreted = len(bot.classifier.calls), len(bot.interpreter.calls)
    picked = card_of(await bot.press(ChooseOption(asked.pending_id, 0), day=D2))
    assert picked.exercise == "Жим лёжа"
    assert picked.notices == ("«Жим лежак» объединено с «Жим лёжа»: 1 запись",)
    assert (len(bot.classifier.calls), len(bot.interpreter.calls)) == (classified, interpreted)

    # A typed or spoken answer goes straight to the interpreter with the question.
    asked = (await bot.press(RenameExercise(picked.exercise_id), day=D2)).views[0]
    answered = card_of(await bot.say(
        "жим штанги лёжа", said(rename("Жим лёжа", "Жим штанги лёжа")), day=D2,
    ))
    assert len(bot.classifier.calls) == classified
    _, context = bot.interpreter.calls[-1]
    assert context.pending.question == "Как назвать «Жим лёжа»?"
    assert answered.exercise == "Жим штанги лёжа"
    assert set(await bot.exercises()) == {"Жим штанги лёжа", "Тяга"}

    # «отмена» drops the question without any model.
    await bot.press(RenameExercise(answered.exercise_id), day=D2)
    cancelled = card_of(await bot.say("отмена", day=D2))
    assert cancelled.notices == ("Ввод отменён.",)
    assert set(await bot.exercises()) == {"Жим штанги лёжа", "Тяга"}


async def test_rename_button_for_a_missing_exercise_lists_exercises(bot):
    view = (await bot.press(RenameExercise(10**15))).views[0]
    assert isinstance(view, ExercisesView) and view.notice == "Упражнение не найдено."


async def test_invalid_renames_save_nothing(bot):
    await bot.say("тяга", said(op("add", "Тяга", s(45, 12))))
    same = card_of(await bot.say("переименуй", said(rename(None, "тяга"))))
    assert same.warning == "Упражнение уже называется «Тяга»."
    empty = card_of(await bot.say("переименуй", said(rename(None, None))))
    assert empty.warning.startswith("Как назвать упражнение?")
    unknown = card_of(await bot.say("переименуй", said(rename("Присед", "Приседания"))))
    assert unknown.warning.startswith("Не нашёл упражнение «Присед»")
    assert set(await bot.exercises()) == {"Тяга"}
    assert not await bot.events("exercise_renamed")
