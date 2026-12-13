from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from .workout import Entry, LoadKind, WorkoutSet

UNITS = {
    LoadKind.KG: "recorded kg × repetitions",
    LoadKind.PER_HAND: "kg per hand × repetitions; not combined load",
    LoadKind.PER_SIDE: "kg per side × repetitions; bar weight unknown",
    LoadKind.BODYWEIGHT: "repetitions; body mass not recorded",
}


def _session(day: str, sets: list[WorkoutSet], kind: LoadKind) -> dict[str, Any]:
    top = max(sets, key=lambda item: (item.kg or 0, item.reps))
    weighted = kind is not LoadKind.BODYWEIGHT
    return {
        "date": day,
        "sets": len(sets),
        "repetitions": sum(item.reps for item in sets),
        "top_load_kg": top.kg if weighted else None,
        "top_load_reps": top.reps if weighted else None,
        "load_repetition_sum": (
            round(sum(item.kg * item.reps for item in sets), 6) if weighted else None
        ),
        "unit": UNITS[kind],
    }


def summarize_workouts(entries: list[Entry], today: date) -> dict[str, Any]:
    dated = [entry for entry in entries if not entry.deleted]
    active = sorted((entry for entry in dated if entry.date <= today), key=lambda e: e.date)
    all_sets = [item for entry in active for item in entry.sets]
    working_sets = [item for item in all_sets if not item.is_warmup]
    warmup_count = len(all_sets) - len(working_sets)
    by_exercise: dict[str, list[Entry]] = defaultdict(list)
    for entry in active:
        by_exercise[entry.exercise.name].append(entry)

    def recent(days: int) -> dict[str, Any]:
        start = today - timedelta(days=days - 1)
        rows = [entry for entry in active if entry.date >= start]
        sets = [item for entry in rows for item in entry.sets]
        working = [item for item in sets if not item.is_warmup]
        return {
            "from": start.isoformat(),
            "through": today.isoformat(),
            "training_days": len({entry.date for entry in rows}),
            "sets": len(working),
            "warmup_sets": len(sets) - len(working),
            "repetitions": sum(item.reps for item in working),
        }

    exercises = []
    for name, rows in sorted(by_exercise.items()):
        groups: dict[LoadKind, dict[str, list[WorkoutSet]]] = defaultdict(lambda: defaultdict(list))
        exercise_working = 0
        exercise_warmup = 0
        for entry in rows:
            for item in entry.sets:
                if item.is_warmup:
                    exercise_warmup += 1
                else:
                    exercise_working += 1
                    groups[item.load][entry.date.isoformat()].append(item)
        comparisons = []
        for kind, by_day in sorted(groups.items()):
            sessions = [_session(day, items, kind) for day, items in sorted(by_day.items())]
            first, latest = sessions[0], sessions[-1]
            enough = len(sessions) >= 2
            comparisons.append({
                "load_kind": kind.value,
                "unit": UNITS[kind],
                "training_days": len(sessions),
                "first_session": first,
                "latest_session": latest,
                "top_load_change_kg": (
                    round(latest["top_load_kg"] - first["top_load_kg"], 6)
                    if enough and kind is not LoadKind.BODYWEIGHT else None
                ),
                "comparison_note": (
                    "Only one recorded date; no trend can be established."
                    if not enough else
                    "Compare within this load kind only; repetitions, range of motion "
                    "and technique may differ."
                ),
            })
        exercises.append({
            "exercise": name,
            "training_days": len({entry.date for entry in rows}),
            "sets": exercise_working,
            "warmup_sets": exercise_warmup,
            "load_groups": comparisons,
        })

    return {
        "scope": {
            "supplied_records": len(entries),
            "included_records": len(active),
            "excluded_future_records": sum(entry.date > today for entry in dated),
            "first_date": active[0].date.isoformat() if active else None,
            "last_date": active[-1].date.isoformat() if active else None,
            "coverage": "supplied active records only; complete history not verified",
            "warmup_policy": (
                "working sets only in sets, repetitions, top_load and load_repetition_sum; "
                "warmup sets counted in warmup_sets"
            ),
        },
        "totals": {
            "training_days": len({entry.date for entry in active}),
            "exercises": len(exercises),
            "sets": len(working_sets),
            "warmup_sets": warmup_count,
            "repetitions": sum(item.reps for item in working_sets),
        },
        "last_7_days": recent(7),
        "last_28_days": recent(28),
        "exercises": exercises,
    }
