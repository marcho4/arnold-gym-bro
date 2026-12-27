from datetime import date

import pytest
from aiogram.methods import EditMessageText, SendMessage
from sqlalchemy import text

from gym.application.commands import Action, Interpretation, Operation
from gym.application.ports import CoachReply
from gym.application.profile import NOTHING_NEW, NOTHING_TO_CLEAR, STALE_UNDO
from gym.application.routing import Certainty, Classification, MessageIntent
from gym.application.views import (
    CardView,
    ChooseOption,
    ForgetProfile,
    ListDays,
    MessageView,
    OpenProfile,
    ProfileView,
    QuestionView,
    Undo,
)
from gym.domain.errors import DomainError
from gym.domain.profile import FIELDS, ProfilePatch, current_age, facts, patched
from gym.infrastructure.db.tables import CoachMemoryRow
from gym.presentation.telegram.callbacks import ProfileData, UndoProfileData, decode
from gym.presentation.telegram.render import MAX_TEXT, PROFILE_EXAMPLES, profile as render_profile
from conftest import D1, D2, op, s, said
from test_program import NOW, train
from test_telegram import Telegram


def about(*operations, coach=False, show=False, clear=(), notes=(), forget=(), everything=False,
          **facts_):
    return Interpretation(tuple(operations), coach, profile=ProfilePatch(
        set=facts_, clear=tuple(clear), add_notes=tuple(notes), forget_notes=tuple(forget),
        clear_all=everything, show=show,
    ))


def shown(outcome) -> ProfileView:
    (view,) = outcome.views
    assert isinstance(view, ProfileView), view
    return view


def known(view: ProfileView) -> dict[str, str]:
    return {item.key: item.value for item in view.items if item.value is not None}


async def memory(bot):
    async with bot.uow(read_only=True) as unit:
        return await unit.coach.get(bot.owner)


async def store(bot, profile):
    async with bot.uow() as unit:
        await unit.lock_user(bot.owner)
        saved = await unit.coach.get(bot.owner)
        saved.profile = profile
        await unit.coach.save(bot.owner, saved)


# Rules.


def test_age_grows_with_time_and_old_profiles_stay_as_they_are():
    profile = patched({}, ProfilePatch(set={"age": 27}), date(2026, 3, 10))
    assert current_age(profile, date(2027, 3, 9)) == 27
    assert current_age(profile, date(2027, 3, 10)) == 28
    assert current_age(profile, date(2025, 1, 1)) == 27, "an old message never makes one younger"
    assert current_age({"age": 30}, date(2036, 1, 1)) == 30


def test_only_the_age_is_kept_from_a_birth_year():
    profile = patched({}, ProfilePatch(set={"birth_year": 1999}), date(2026, 3, 10))
    assert profile == {"age": 27, "age_on": "2026-01-01"}
    assert current_age(profile, date(2027, 1, 1)) == 28


@pytest.mark.parametrize("wrong", [
    {"weight_kg": 820}, {"weight_kg": 0}, {"weight_kg": float("nan")}, {"height_cm": 1.8},
    {"age": 5}, {"birth_year": 1800}, {"days_per_week": 8}, {"goal": "а" * 1001},
])
def test_impossible_values_are_refused(wrong):
    with pytest.raises(DomainError):
        patched({}, ProfilePatch(set=wrong), D1)


def test_notes_are_limited_and_not_repeated():
    profile = patched({}, ProfilePatch(add_notes=("Сова", "сова", "жаворонок")), D1)
    assert [n["text"] for n in profile["notes"]] == ["Сова", "жаворонок"]
    with pytest.raises(DomainError, match="не больше 10"):
        patched({}, ProfilePatch(add_notes=tuple(f"n{i}" for i in range(11))), D1)
    with pytest.raises(DomainError, match="№3"):
        patched(profile, ProfilePatch(forget_notes=(3,)), D1)


# Messages.


async def test_facts_are_saved_at_once_and_shown(bot):
    first = await bot.say("рост 180, мне 27", about(height_cm=180, age=27))
    view = shown(first)
    assert first.saved and view.live and view.undo_id
    assert known(view) == {"height_cm": "180 см", "age": "27 лет"}
    assert {item.key for item in view.items} == set(FIELDS), "empty fields are visible too"
    assert view.notices == ("Рост: 180 см", "Возраст: 27 лет")

    await bot.say("вешу 82", about(weight_kg=82.0))
    view = shown(await bot.say("вешу 81 и 5", about(weight_kg=81.5), day=D2))
    assert view.notices == ("Вес: 81,5 кг (было 82 кг)",)
    (weight,) = [item for item in view.items if item.key == "weight_kg"]
    assert weight.stated_on == D2
    same = await bot.say("вешу 81.5", about(weight_kg=81.5), day=D2)
    assert not same.saved and shown(same).notices == (NOTHING_NEW,)
    events = await bot.events("profile_changed")
    assert [e[1]["fields"] for e in events] == [["height_cm", "age"], ["weight_kg"], ["weight_kg"]]
    assert "81" not in str([e[1]["fields"] for e in events]), "events carry no values"


async def test_an_impossible_value_rejects_the_whole_message(bot):
    view = shown(await bot.say("вешу 820, рост 180", about(weight_kg=820, height_cm=180)))
    assert "от 25 до 350 кг" in view.warning and known(view) == {}
    card = (await bot.say("жим 60 на 10, вешу 820", about(op("add", "Жим", s(60, 10)),
                                                            weight_kg=820))).views[0]
    assert isinstance(card, CardView) and "350" in card.warning
    assert await bot.entries() == [] and (await memory(bot)).profile == {}


async def test_notes_are_added_and_removed_by_number(bot):
    view = shown(await bot.say("запомни", about(notes=("болит левое плечо", "сова"))))
    assert [n.text for n in view.notes] == ["болит левое плечо", "сова"]
    assert view.notices == ("Заметка: «болит левое плечо»", "Заметка: «сова»")
    view = shown(await bot.say("плечо прошло", about(forget=(1,))))
    assert [n.text for n in view.notes] == ["сова"]
    _, context = bot.interpreter.calls[-1]
    assert context.profile["notes"][0]["text"] == "болит левое плечо" and context.profile_open
    view = shown(await bot.say("удали заметку 5", about(forget=(5,))))
    assert "№5" in view.warning


async def test_sets_and_body_weight_in_one_message_undo_step_by_step(bot):
    outcome = await bot.say("жим 60 на 10, вешу 82", about(op("add", "Жим", s(60, 10)),
                                                             weight_kg=82))
    (card,) = outcome.views
    assert isinstance(card, CardView) and card.undo_profile and card.undo_revision is None
    assert card.notices == ("Жим: +1 подход", "О себе — вес: 82 кг")
    assert [x.kg for x in card.entry.sets] == [60]

    (card,) = (await bot.press(Undo(profile_id=card.undo_profile))).views
    assert isinstance(card, CardView) and card.exercise == "Жим", "the exercise stays on screen"
    assert card.notices == ("Отменено: вес — не указано",) and card.undo_revision
    assert (await memory(bot)).profile == {} and len(await bot.entries()) == 1
    await bot.press(Undo(card.undo_revision))
    assert await bot.entries() == []


async def test_a_question_about_the_exercise_does_not_lose_the_fact(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 10))))
    asked = (await bot.say("вешу 82, ещё 70 на 8", about(op("add", None, s(70, 8)), weight_kg=82),
                           day=D2)).views[0]
    assert isinstance(asked, QuestionView) and (await memory(bot)).profile == {}
    (card,) = (await bot.press(ChooseOption(asked.pending_id, 0), day=D2)).views
    assert card.exercise == "Жим" and (await memory(bot)).profile["weight_kg"] == 82


async def test_undo_follows_one_order_with_the_journal(bot):
    await bot.say("вешу 80", about(weight_kg=80))
    await bot.say("жим", said(op("add", "Жим", s(60, 10))))
    await bot.say("вешу 82", about(weight_kg=82))
    await bot.say("тяга", said(op("add", "Тяга", s(50, 10))))
    (card,) = (await bot.press(Undo())).views
    assert "«Тяга»" in card.notices[0]
    (card,) = (await bot.say("отмени", said(op("undo")))).views
    assert "Отменено: вес — снова 80 кг" in card.notices
    (card,) = (await bot.press(Undo())).views
    assert "«Жим»" in card.notices[0]
    await bot.press(Undo())
    assert (await memory(bot)).profile == {}
    (card,) = (await bot.press(Undo())).views
    assert card.warning == "Отменять нечего."


async def test_undo_order_counts_exercise_renames(bot):
    await bot.say("жим", said(op("add", "Жим", s(60, 10))))
    await bot.say("вешу 80", about(weight_kg=80))
    await bot.say("переименуй", said(Operation(Action.RENAME, new_name="Жим лёжа")))
    await bot.say("вешу 82", about(weight_kg=82))
    await bot.press(Undo())
    assert (await memory(bot)).profile["weight_kg"] == 80
    assert set(await bot.exercises()) == {"Жим лёжа"}
    await bot.press(Undo())
    assert set(await bot.exercises()) == {"Жим"}
    await bot.press(Undo())
    assert (await memory(bot)).profile == {}


async def test_old_undo_button_does_not_break_newer_data(bot):
    first = shown(await bot.say("вешу 80", about(weight_kg=80)))
    await bot.say("вешу 82", about(weight_kg=82))
    view = shown(await bot.press(Undo(profile_id=first.undo_id)))
    assert view.warning == STALE_UNDO and known(view)["weight_kg"] == "82 кг"


async def test_a_redelivered_fact_is_applied_once_and_shows_the_card_again(bot):
    uid = next(bot.ids)
    await bot.say("запомни: сова", about(notes=("сова",)), uid=uid)
    await bot.say("удали заметки", about(clear=("notes",)))
    view = shown(await bot.say("запомни: сова", uid=uid))
    assert view.notes == () and len(bot.interpreter.calls) == 2
    uid = next(bot.ids)
    await bot.say("вешу 80", about(weight_kg=80))
    await bot.press(ForgetProfile(), uid=uid)
    await bot.say("вешу 81", about(weight_kg=81))
    assert known(shown(await bot.press(ForgetProfile(), uid=uid))) == {"weight_kg": "81 кг"}


# Buttons.


async def test_one_field_one_note_and_everything_can_be_cleared(bot):
    await bot.say("…", about(weight_kg=82, height_cm=180, notes=("сова", "болит плечо")))
    menu = shown(await bot.press(OpenProfile(clearing=True)))
    assert menu.clearing
    view = shown(await bot.press(ForgetProfile(key="weight_kg")))
    assert known(view) == {"height_cm": "180 см"} and view.notices == ("Удалено: вес",)
    assert "weight_on" not in (await memory(bot)).profile
    again = await bot.press(ForgetProfile(key="weight_kg"))
    assert not again.saved and shown(again).warning == NOTHING_TO_CLEAR
    view = shown(await bot.press(ForgetProfile(note_id=menu.notes[0].id)))
    assert [n.text for n in view.notes] == ["болит плечо"]
    assert shown(await bot.press(ForgetProfile(note_id=menu.notes[0].id))).warning
    assert shown(await bot.press(ForgetProfile(key="nonsense"))).warning

    view = shown(await bot.press(ForgetProfile()))
    saved = await memory(bot)
    assert known(view) == {} and saved.profile == {}
    assert len(saved.profile_undo) == 1, "older values are gone together with the profile"
    view = shown(await bot.press(Undo(profile_id=view.undo_id)))
    assert known(view) == {"height_cm": "180 см"} and len(view.notes) == 1
    assert view.undo_id is None


async def test_profile_open_is_known_to_the_models_until_another_screen(bot):
    await bot.press(OpenProfile())
    await bot.say("вес 82", about(weight_kg=82))
    assert bot.classifier.calls[-1][1].profile_open and bot.interpreter.calls[-1][1].profile_open
    await bot.press(ListDays())
    await bot.say("жим", said(op("add", "Жим", s(60, 10))))
    assert not bot.classifier.calls[-1][1].profile_open
    await bot.press(OpenProfile())
    await bot.say("жим", said(op("add", "Жим", s(60, 10))), day=D2)
    assert not bot.classifier.calls[-1][1].profile_open, "it expires with the day"


# One source of truth.


async def test_coach_and_program_get_exactly_what_the_card_shows(bot):
    await store(bot, {"goal": "масса", "age": 30, "sex": "male", "weight_kg": 80, "name": "Иван"})
    view = shown(await bot.press(OpenProfile()))
    assert known(view) == {"goal": "масса", "age": "30 лет", "sex": "мужской",
                           "weight_kg": "80 кг"}, "a profile saved by the previous version"
    bot.coach.replies.append(CoachReply("Ок"))
    outcome = await bot.say("вешу 82, сплю мало, что делать?",
                            about(coach=True, weight_kg=82, notes=("сплю мало",)))
    card, answer = outcome.views
    assert isinstance(card, ProfileView) and isinstance(answer, MessageView) and outcome.saved
    _, context, _ = bot.coach.calls[-1]
    assert context.profile == facts((await memory(bot)).profile, D1) == {
        "weight_kg": 82, "age": 30, "sex": "male", "goal": "масса",
        "weight_stated_on": "2026-03-10", "notes": [{"text": "сплю мало", "date": "2026-03-10"}],
    }
    await train(bot, 1)
    started = await bot.programs.start(bot.owner, 3, NOW, unlimited=False)
    bot.writer.texts.append("программа")
    await bot.programs.run(bot.owner, started.program_id, D1)
    (written,) = bot.writer.calls
    assert {**written.profile, "goal": written.goal} == context.profile


async def test_facts_picked_up_by_the_coach_are_visible_and_undoable(bot):
    bot.classifier.results.append(Classification(MessageIntent.COACH_PROGRAM, Certainty.HIGH, 0.9))
    bot.coach.replies.append(CoachReply("План", {"weight_kg": 82}, ("сова",)))
    (answer,) = (await bot.say("вешу 82, я сова, составь план")).views
    assert "✅ В профиль: Вес: 82 кг; Заметка: «сова»" in answer.text
    assert (await memory(bot)).turns[-1]["content"] == "План"
    view = shown(await bot.say("отмени", said(op("undo"))))
    assert known(view) == {} and view.notes == ()

    bot.coach.replies.append(CoachReply("Хм", {"weight_kg": 8200}))
    (answer,) = (await bot.say("?", said(coach=True))).views
    assert answer.text == "Хм", "a wrong fact does not cost the answer"


async def test_goal_from_the_program_command_is_undoable(bot):
    await bot.programs.set_goal(bot.owner, "масса")
    await bot.programs.set_goal(bot.owner, "сила")
    await bot.programs.set_goal(bot.owner, "сила")
    await bot.press(Undo())
    assert (await memory(bot)).profile == {"goal": "масса"}


async def test_the_previous_version_can_still_insert_coach_rows(bot):
    await bot.press(OpenProfile())
    async with bot.uow() as unit:
        await unit.session.execute(text(
            "INSERT INTO trainer_states (user_id, profile, turns, version, updated_at) "
            "VALUES (:id, '{\"age\": 30}', '[]', 1, now())"
        ), {"id": bot.owner})
    async with bot.uow(read_only=True) as unit:
        assert (await unit.session.get(CoachMemoryRow, bot.owner)).profile_undo == []


# Telegram.


@pytest.fixture
async def tg(uow, ogg):
    telegram = Telegram(uow, ogg)
    async with telegram.http:
        yield telegram


async def test_profile_card_in_telegram(tg):
    await tg.send("/profile")
    empty = tg.wire.sent()[-1]
    assert "👤 О себе" in empty.text and "• Вес: «вешу 82»" in empty.text
    assert set(tg.buttons(empty)) == {"📅 Сегодня"}

    tg.transcript = "вешу 82 запомни <b> болит плечо"
    tg.expect(about(weight_kg=82, notes=("<b> болит плечо",)))
    calls = await tg.send(voice={"file_size": len(tg.wire.voice)})
    (card,) = [c for c in calls if isinstance(c, SendMessage)]
    assert "✅ Вес: 82 кг" in card.text and "Вес: <b>82 кг</b> · 10 мар" in card.text
    assert "1. &lt;b&gt; болит плечо · 10 мар" in card.text and "🎙" in card.text
    assert calls[-1].reaction[0].emoji == "👌"

    calls = await tg.send(data=tg.buttons(card)["🗑 Удалить данные"], message_id=5001)
    (menu,) = [c for c in calls if isinstance(c, EditMessageText)]
    buttons = tg.buttons(menu)
    assert set(buttons) == {"🗑 Вес", "🗑 1. <b> болит плечо", "🗑 Удалить всё", "⬅️ Назад"}
    calls = await tg.send(data=buttons["🗑 Удалить всё"], message_id=5001)
    (cleared,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "✅ Данные о себе удалены" in cleared.text
    calls = await tg.send(data=tg.buttons(cleared)["↩️ Отменить"], message_id=5001)
    (back,) = [c for c in calls if isinstance(c, EditMessageText)]
    assert "82 кг" in back.text

    tg.expect(about(height_cm=180))
    await tg.send("/profile рост 180")
    assert "Рост: <b>180 см</b>" in tg.wire.sent()[-1].text
    said_text, context = tg.app.interpreter.calls[-1]
    assert said_text == "рост 180" and context.profile_open
    assert len(tg.app.classifier.calls) == 1, "the command needs no classifier"


async def test_buttons_fit_telegram_and_a_full_card_fits_a_message(bot):
    assert set(PROFILE_EXAMPLES) == set(FIELDS)
    assert decode(ProfileData().pack()) == OpenProfile()
    assert decode(ProfileData(act="c").pack()) == OpenProfile(clearing=True)
    assert decode(ProfileData(act="a").pack()) == ForgetProfile()
    assert decode(ProfileData(act="d").pack()) == OpenProfile(), "a broken payload deletes nothing"
    assert decode(ProfileData(act="n", key="a1").pack()) == ForgetProfile(note_id="a1")
    assert decode(UndoProfileData(id="a1b2c3").pack()) == Undo(profile_id="a1b2c3")
    for key in FIELDS:
        assert len(ProfileData(act="d", key=key).pack()) <= 64
    texts = {k: "ф" * 500 for k, rule in FIELDS.items() if rule.low is None and k != "sex"}
    view = shown(await bot.say("…", about(**texts, notes=tuple(f"{n}" * 190 for n in range(10)))))
    rendered = render_profile(view)
    assert len(rendered.text) <= MAX_TEXT and rendered.markup
