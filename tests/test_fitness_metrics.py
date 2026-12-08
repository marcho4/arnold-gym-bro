"""Coach facts preserve journal load conventions and the supplied date window."""

from datetime import date

from gym.fitness_metrics import summarize_workouts


TODAY = date(2026, 3, 10)


def card(day, station="Жим", kind="kg", kg=60, reps=10, **extra):
    return {
        "station": station,
        "date": day,
        "sets": [{"kg": kg, "reps": reps, "load_kind": kind}],
        **extra,
    }


def test_counts_days_across_stations_and_inclusive_recent_windows():
    result = summarize_workouts([
        card("2026-02-10"),  # outside 28 days
        card("2026-02-11"),  # first day of 28 days
        card("2026-03-03"),  # outside seven days
        card("2026-03-04"),
        card("2026-03-10"),
        card("2026-03-10", "Тяга", reps=8),
    ], TODAY)
    assert result["totals"] == {"training_days": 5, "stations": 2, "sets": 6, "repetitions": 58}
    assert result["last_7_days"] == {
        "from": "2026-03-04", "through": "2026-03-10", "training_days": 2,
        "sets": 3, "repetitions": 28,
    }
    assert result["last_28_days"]["sets"] == 5
    assert result["scope"]["first_date"] == "2026-02-10"


def test_future_and_undone_records_do_not_enter_coach_facts():
    result = summarize_workouts([
        card("2026-03-10", kg=65),
        card("2026-03-11", kg=100),
        card("2026-03-09", kg=200, deleted=True),
    ], TODAY)
    assert result["scope"]["supplied_records"] == 3
    assert result["scope"]["included_records"] == 1
    assert result["scope"]["excluded_future_records"] == 1
    assert result["totals"]["sets"] == 1
    group = result["stations"][0]["load_groups"][0]
    assert group["latest_session"]["top_load_kg"] == 65
    assert group["top_load_change_kg"] is None
    assert "no trend" in group["comparison_note"]


def test_same_station_load_kinds_remain_separate_and_bodyweight_has_no_tonnage():
    result = summarize_workouts([
        card("2026-03-01", "Разное", "kg", 40, 10),
        card("2026-03-10", "Разное", "kg", 45, 8),
        card("2026-03-10", "Разное", "kg_per_hand", 20, 10),
        card("2026-03-10", "Разное", "kg_per_side", 15, 10),
        card("2026-03-10", "Разное", "bodyweight", None, 12),
    ], TODAY)
    groups = {item["load_kind"]: item for item in result["stations"][0]["load_groups"]}
    assert len(groups) == 4
    assert groups["kg"]["top_load_change_kg"] == 5
    assert groups["kg"]["latest_session"]["top_load_reps"] == 8
    assert groups["kg_per_hand"]["latest_session"]["load_repetition_sum"] == 200
    assert groups["kg_per_side"]["latest_session"]["load_repetition_sum"] == 150
    assert "not combined load" in groups["kg_per_hand"]["unit"]
    assert "bar weight unknown" in groups["kg_per_side"]["unit"]
    body = groups["bodyweight"]["latest_session"]
    assert body["repetitions"] == 12
    assert body["top_load_kg"] is None and body["load_repetition_sum"] is None
    assert "load_repetition_sum" not in result["totals"]


def test_empty_history_reports_no_measurements_or_trends():
    result = summarize_workouts([], TODAY)
    assert result["scope"]["first_date"] is None and result["scope"]["last_date"] is None
    assert result["totals"] == {"training_days": 0, "stations": 0, "sets": 0, "repetitions": 0}
    assert result["stations"] == []
    assert result["last_7_days"]["sets"] == 0
