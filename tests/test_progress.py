"""Progress against the best results of the last 90 days: pure rules, no database."""

import random
import time
from datetime import date, timedelta

import pytest

from gym.domain.progress import (
    MAX_LEVEL,
    WINDOW_DAYS,
    DayProgress,
    Progress,
    ProgressKind,
    daily_progress,
)
from gym.domain.workout import Entry, Exercise, LoadKind, WorkoutSet

DAY = date(2026, 12, 27)
BENCH = Exercise(1, "Жим лёжа")
KG, BW, PER_HAND = LoadKind.KG, LoadKind.BODYWEIGHT, LoadKind.PER_HAND
WEIGHT, REPS, VOLUME = ProgressKind.WEIGHT, ProgressKind.REPS, ProgressKind.VOLUME


def w(kg, reps, load=KG, warmup=False) -> WorkoutSet:
    return WorkoutSet(reps=reps, load=load, kg=None if load is BW else kg, is_warmup=warmup)


def entry(day: date, *sets: WorkoutSet, exercise=BENCH, deleted=False) -> Entry:
    return Entry(exercise, day, list(sets), deleted=deleted)


def ago(days: int) -> date:
    return DAY - timedelta(days=days)


def progress(today: list[WorkoutSet], *weeks_ago: list[WorkoutSet]) -> Progress | None:
    """Progress of ``today``; each following list is one session a week earlier than the last."""
    past = [entry(DAY - timedelta(weeks=i), *sets) for i, sets in enumerate(weeks_ago, 1)]
    (day,) = daily_progress([*past, entry(DAY, *today)], DAY)
    assert day.date == DAY and len(day.progress) <= 1
    return day.progress[0] if day.progress else None


# Weight.


def test_a_heavier_weight_is_progress_even_with_fewer_reps():
    assert progress([w(60, 12), w(65, 8), w(65, 6)], [w(60, 12), w(60, 10)]) == Progress(
        "Жим лёжа", WEIGHT, KG, 65, 8, 60, 12
    )


def test_a_lighter_weight_is_not_progress():
    assert progress([w(55, 20)], [w(60, 12)]) is None


def test_the_baseline_is_the_best_of_the_window_not_the_previous_session():
    # Back to the old weight after a light week, or above the average: nothing new.
    assert progress([w(60, 10)], [w(50, 10)], [w(60, 10)]) is None
    assert progress([w(60, 10)], [w(40, 10)], [w(50, 10)], [w(65, 5)]) is None


# Repetitions.


def test_more_reps_at_the_same_weight_is_progress():
    assert progress([w(60, 12)], [w(60, 10), w(60, 8)], [w(60, 9)]) == Progress(
        "Жим лёжа", REPS, KG, 60, 12, 60, 10
    )


def test_more_reps_do_not_count_if_a_heavier_set_had_as_many():
    assert progress([w(60, 10)], [w(65, 10)], [w(60, 8)]) is None


def test_previous_reps_come_from_the_best_set_at_the_weight_or_heavier():
    assert progress([w(60, 12)], [w(65, 10)], [w(60, 8)]) == Progress(
        "Жим лёжа", REPS, KG, 60, 12, 65, 10
    )


def test_the_heaviest_improved_weight_is_reported():
    assert progress([w(60, 15), w(80, 6)], [w(60, 12), w(80, 5)]) == Progress(
        "Жим лёжа", REPS, KG, 80, 6, 80, 5
    )


def test_a_new_weight_below_the_top_has_nothing_to_be_compared_with():
    assert progress([w(62.5, 20)], [w(60, 10), w(65, 8)]) is None


# Volume.


def test_an_extra_set_is_progress():
    assert progress([w(60, 12)] * 4, [w(60, 12)] * 3) == Progress(
        "Жим лёжа", VOLUME, KG, 60, 48, 60, 36
    )


def test_volume_is_compared_with_the_best_single_day():
    assert progress([w(60, 12)] * 3, [w(60, 12)], [w(60, 12)] * 3) is None
    # Never with several days together.
    assert progress([w(60, 12)] * 3, [w(60, 12)] * 2, [w(60, 12)] * 2).previous_reps == 24


def test_heavier_past_sets_count_towards_the_volume_to_beat():
    assert progress([w(60, 10)] * 3, [w(65, 10), w(60, 10), w(60, 10)]) is None
    assert progress([w(60, 10)] * 4, [w(65, 10), w(60, 10), w(60, 10)]).previous_reps == 30


def test_an_extra_set_at_a_weight_never_done_before_is_not_progress():
    assert progress([w(65, 5), w(62.5, 5), w(62.5, 5)], [w(65, 5), w(60, 5)]) is None


# Priority and stagnation.


def test_weight_comes_before_reps_and_reps_before_volume():
    assert progress([w(65, 5), w(60, 15), w(60, 15)], [w(60, 12)]).kind is WEIGHT
    assert progress([w(60, 13), w(60, 12), w(60, 12)], [w(60, 12)] * 2).kind is REPS
    # Repetitions at a lighter weight still come before volume at a heavier one.
    today = [w(80, 5), w(80, 5), w(60, 15)]
    assert progress(today, [w(80, 5), w(60, 12)]) == Progress(
        "Жим лёжа", REPS, KG, 60, 15, 60, 12
    )


def test_the_same_or_a_worse_result_is_not_progress():
    assert progress([w(60, 12)] * 3, [w(60, 12)] * 3) is None
    assert progress([w(60, 12), w(60, 10)], [w(60, 12)] * 3) is None


def test_the_first_time_is_a_starting_point():
    assert progress([w(60, 12)]) is None


# Bodyweight and other load kinds.


def test_bodyweight_progress_is_reps_of_the_best_set_then_of_the_day():
    assert progress([w(None, 15, BW)], [w(None, 12, BW), w(None, 12, BW)]) == Progress(
        "Жим лёжа", REPS, BW, None, 15, None, 12
    )
    assert progress([w(None, 12, BW)] * 3, [w(None, 12, BW)] * 2) == Progress(
        "Жим лёжа", VOLUME, BW, None, 36, None, 24
    )
    assert progress([w(None, 12, BW)], [w(None, 12, BW)] * 2) is None


def test_load_kinds_are_never_compared_with_each_other():
    assert progress([w(80, 10)], [w(40, 10, PER_HAND)]) is None
    assert progress([w(80, 10)], [w(None, 5, BW)]) is None
    assert progress([w(None, 20, BW)], [w(40, 10)]) is None


def test_one_progress_per_exercise_with_priority_across_load_kinds():
    today = [w(60, 12), w(22, 8, PER_HAND)]
    past = [w(60, 10), w(20, 8, PER_HAND)]
    assert progress(today, past) == Progress("Жим лёжа", WEIGHT, PER_HAND, 22, 8, 20, 8)


# Warmups, deleted and empty entries.


def test_warmups_count_on_neither_side():
    assert progress([w(100, 3, warmup=True), w(60, 10)], [w(60, 10)]) is None
    assert progress([w(60, 10)], [w(90, 3, warmup=True), w(55, 10)]).previous_kg == 55
    assert progress([w(60, 10)], [w(50, 10, warmup=True)]) is None


def test_a_warmup_only_day_is_a_training_without_progress():
    days = daily_progress([entry(ago(7), w(60, 10)), entry(DAY, w(80, 10, warmup=True))], DAY)
    assert days == [DayProgress(DAY, 1)]
    assert days[0].level == 1


def test_deleted_and_empty_entries_are_ignored():
    pullups = Exercise(2, "Подтягивания")
    entries = [
        entry(ago(14), w(60, 10)),
        entry(ago(7), w(100, 10), deleted=True),
        entry(ago(6)),
        entry(DAY, w(65, 10)),
        entry(DAY, exercise=pullups),
    ]
    (first, last) = daily_progress(entries, ago(30))
    assert (first.date, last.date) == (ago(14), DAY)
    assert last.exercises == 1 and last.progress[0].previous_kg == 60


# The window and the range of days.


@pytest.mark.parametrize("days, compared", [(WINDOW_DAYS, True), (WINDOW_DAYS + 1, False)])
def test_the_window_includes_exactly_90_days(days, compared):
    # As a weaker result it allows progress, as a stronger one it prevents it.
    (day,) = daily_progress([entry(ago(days), w(50, 10)), entry(DAY, w(60, 10))], DAY)
    assert bool(day.progress) is compared
    stronger = [entry(ago(days), w(70, 10)), entry(ago(7), w(50, 10)), entry(DAY, w(60, 10))]
    (day,) = daily_progress(stronger, DAY)
    assert bool(day.progress) is not compared


def test_only_strictly_earlier_days_count():
    entries = [entry(DAY, w(60, 10)), entry(DAY + timedelta(days=1), w(50, 10))]
    assert not any(day.progress for day in daily_progress(entries, DAY))


def test_entries_before_the_start_are_history_only_and_the_start_is_included():
    entries = [entry(ago(8), w(50, 10)), entry(ago(7), w(60, 10)), entry(DAY, w(70, 10))]
    days = daily_progress(entries, ago(7))
    assert [(day.date, day.progress[0].previous_kg) for day in days] == [(ago(7), 50), (DAY, 60)]
    assert daily_progress(entries, DAY + timedelta(days=1)) == []


def test_entries_may_come_in_any_order():
    entries = [entry(ago(7 * i), w(100 - 5 * i, 10)) for i in range(6)]
    expected = daily_progress(entries[::-1], ago(100))
    assert [day.date for day in expected] == [ago(7 * i) for i in range(5, -1, -1)]
    assert [len(day.progress) for day in expected] == [0, 1, 1, 1, 1, 1]
    for seed in range(5):
        shuffled = random.Random(seed).sample(entries, len(entries))
        assert daily_progress(shuffled, ago(100)) == expected


def test_no_entries_no_days():
    assert daily_progress([], DAY) == []


# Level.


@pytest.mark.parametrize("improved, level", [(0, 1), (1, 2), (2, 3), (3, 4), (5, MAX_LEVEL)])
def test_level_grows_with_improved_exercises_up_to_four(improved, level):
    exercises = [Exercise(i, f"Упражнение {i}") for i in range(6)]
    entries = [entry(ago(7), w(50, 10), exercise=e) for e in exercises]
    entries += [
        entry(DAY, w(55 if i < improved else 50, 10), exercise=e)
        for i, e in enumerate(exercises)
    ]
    (day,) = daily_progress(entries, DAY)
    assert (day.exercises, len(day.progress), day.level) == (6, improved, level)


def test_each_exercise_has_its_own_history():
    squat = Exercise(2, "Присед")
    entries = [entry(ago(7), w(60, 10)), entry(DAY, w(100, 10), exercise=squat)]
    (day,) = daily_progress(entries, DAY)
    assert day.progress == ()


def test_a_long_journal_is_fast_enough():
    exercises = [Exercise(i, f"Упражнение {i}") for i in range(20)]
    entries = [
        entry(ago(day), *[w(50 + day % 7 * 5, 8 + day % 5)] * 5, exercise=exercise)
        for day in range(0, 200, 2) for exercise in exercises
    ]
    started = time.perf_counter()
    assert len(daily_progress(entries, ago(200))) == 100
    assert time.perf_counter() - started < 2, "2000 entries must not hold up the event loop"
