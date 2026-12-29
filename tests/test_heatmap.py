"""The heatmap service over the real journal."""

from datetime import date, timedelta

from gym.application import heatmap
from gym.application.commands import Action, Operation
from gym.application.heatmap import WEEKS, HeatmapService
from gym.application.views import Undo
from gym.domain.progress import WINDOW_DAYS, ProgressKind
from conftest import Harness, op, s, said

TODAY = date(2026, 3, 12)  # a Thursday
START = date(2025, 11, 10)


def ago(days: int) -> date:
    return TODAY - timedelta(days=days)


async def record(bot, name: str, day: date, *sets):
    return await bot.say("запись", said(op("add", name, *sets, day=day)), day=TODAY)


async def card(bot, today: date = TODAY):
    return await HeatmapService(bot.uow).card(bot.owner, today)


def summary(result) -> list[tuple]:
    return [(day.date, day.exercises, day.level) for day in result.days]


async def test_card_shows_training_days_with_their_progress(bot):
    await record(bot, "Жим лёжа", ago(7), s(60, 12))
    await record(bot, "Присед", ago(7), s(100, 5))
    await record(bot, "Жим лёжа", TODAY, s(65, 8))
    await record(bot, "Присед", TODAY, s(100, 5))
    result = await card(bot)
    assert (result.start, result.today) == (START, TODAY)
    assert result.start.weekday() == 0
    assert (TODAY - result.start).days // 7 == WEEKS - 1
    assert summary(result) == [(ago(7), 2, 1), (TODAY, 2, 2)]
    assert (result.progress_days, result.improvements) == (1, 1)
    (progress,) = result.days[1].progress
    assert (progress.exercise, progress.kind) == ("Жим лёжа", ProgressKind.WEIGHT)


async def test_start_is_the_same_all_week_and_moves_on_monday(bot):
    monday = date(2026, 3, 9)
    await record(bot, "Жим лёжа", monday, s(60, 12))
    assert (await card(bot, monday)).start == START
    assert (await card(bot, monday + timedelta(days=6))).start == START
    assert (await card(bot, monday + timedelta(days=7))).start == START + timedelta(days=7)


async def test_no_trainings_in_range_is_none(bot):
    assert await card(bot) is None
    await record(bot, "Жим лёжа", START - timedelta(days=1), s(60, 12))
    assert await card(bot) is None
    await bot.say("план", said(op("add", "Жим лёжа", day=TODAY, plan="взять 65")), day=TODAY)
    assert await card(bot) is None, "a plan without sets is not a training"


async def test_first_day_is_compared_with_the_90_days_before_the_range(bot):
    await record(bot, "Жим лёжа", START - timedelta(days=WINDOW_DAYS), s(60, 12))
    await record(bot, "Присед", START - timedelta(days=WINDOW_DAYS + 1), s(100, 5))
    await record(bot, "Жим лёжа", START, s(65, 12))
    await record(bot, "Присед", START, s(110, 5))
    result = await card(bot)
    assert summary(result) == [(START, 2, 2)]
    assert result.days[0].progress[0].exercise == "Жим лёжа"


async def test_future_entries_are_left_out(bot):
    await record(bot, "Жим лёжа", ago(1), s(60, 12))
    await record(bot, "Жим лёжа", TODAY, s(65, 12))
    assert summary(await card(bot, ago(1))) == [(ago(1), 1, 1)]


async def test_undo_and_back_dated_entries_change_the_card(bot):
    await record(bot, "Жим лёжа", ago(7), s(60, 12))
    await record(bot, "Жим лёжа", TODAY, s(65, 12))
    assert summary(await card(bot)) == [(ago(7), 1, 1), (TODAY, 1, 2)]
    # A stronger training remembered later takes the progress away, undo returns it.
    await record(bot, "Жим лёжа", ago(3), s(70, 12))
    assert summary(await card(bot)) == [(ago(7), 1, 1), (ago(3), 1, 2), (TODAY, 1, 1)]
    await bot.press(Undo(), day=TODAY)
    assert summary(await card(bot)) == [(ago(7), 1, 1), (TODAY, 1, 2)]
    await bot.press(Undo(), day=TODAY)
    assert summary(await card(bot)) == [(ago(7), 1, 1)]


async def test_merging_exercises_joins_their_history_until_it_is_undone(bot):
    await record(bot, "Жим лёжа", ago(7), s(60, 12))
    await record(bot, "Жим лежак", TODAY, s(65, 12))
    assert summary(await card(bot)) == [(ago(7), 1, 1), (TODAY, 1, 1)]
    merge = Operation(Action.RENAME, "Жим лежак", new_name="Жим лёжа")
    await bot.say("переименуй в жим лёжа", said(merge), day=TODAY)
    assert summary(await card(bot)) == [(ago(7), 1, 1), (TODAY, 1, 2)]
    await bot.press(Undo(), day=TODAY)
    assert summary(await card(bot)) == [(ago(7), 1, 1), (TODAY, 1, 1)]


async def test_users_do_not_see_each_other(bot, uow):
    other = Harness(uow)
    await record(bot, "Жим лёжа", ago(7), s(60, 12))
    assert await card(other) is None
    await record(other, "Жим лёжа", TODAY, s(65, 12))
    assert summary(await card(other)) == [(TODAY, 1, 1)]
    assert summary(await card(bot)) == [(ago(7), 1, 1)]


async def test_a_journal_longer_than_a_page_keeps_its_latest_days(bot, monkeypatch):
    monkeypatch.setattr(heatmap, "PAGE", 2)
    for i in range(5):
        await record(bot, "Жим лёжа", ago(i), s(60, 12))
    assert [day.date for day in (await card(bot)).days] == [ago(i) for i in range(4, -1, -1)]
