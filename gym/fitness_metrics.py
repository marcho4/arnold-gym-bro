"""Deterministic, unit-aware facts for a coach's journal context.

Only supplied active records on or before ``today`` are described. A caller may
load a bounded history, so these facts never claim to cover a user's lifetime.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any


UNITS = {
    "kg": "recorded kg × repetitions",
    "kg_per_hand": "kg per hand × repetitions; not combined load",
    "kg_per_side": "kg per side × repetitions; bar weight unknown",
    "bodyweight": "repetitions; body mass not recorded",
}


def _session(day: str, sets: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    top = max(sets, key=lambda item: (item.get("kg") or 0, item["reps"]))
    weighted = kind != "bodyweight"
    return {
        "date": day,
        "sets": len(sets),
        "repetitions": sum(item["reps"] for item in sets),
        "top_load_kg": top["kg"] if weighted else None,
        "top_load_reps": top["reps"] if weighted else None,
        "load_repetition_sum": (
            round(sum(item["kg"] * item["reps"] for item in sets), 6) if weighted else None
        ),
        "unit": UNITS[kind],
    }


def summarize_workouts(cards: list[dict[str, Any]], today: date) -> dict[str, Any]:
    """Summarize domain cards without equating different load conventions.

    A training day is a distinct calendar date with at least one active card.
    Seven and 28 day windows include today. The first/latest comparisons are
    restricted to one station and one load kind; a higher load alone is not a
    strength estimate because repetitions and technique can differ.
    """
    dated = [(date.fromisoformat(card["date"]), card) for card in cards if not card.get("deleted")]
    active = [(day, card) for day, card in dated if day <= today]
    active.sort(key=lambda pair: pair[0])
    all_sets = [item for _, card in active for item in card["sets"]]
    by_station = defaultdict(list)
    for day, card in active:
        by_station[card["station"]].append((day, card))

    def recent(days: int) -> dict[str, Any]:
        start = today - timedelta(days=days - 1)
        rows = [(day, card) for day, card in active if day >= start]
        sets = [item for _, card in rows for item in card["sets"]]
        return {
            "from": start.isoformat(),
            "through": today.isoformat(),
            "training_days": len({day for day, _ in rows}),
            "sets": len(sets),
            "repetitions": sum(item["reps"] for item in sets),
        }

    stations = []
    for station, rows in sorted(by_station.items()):
        groups = defaultdict(lambda: defaultdict(list))
        for day, card in rows:
            for item in card["sets"]:
                groups[item["load_kind"]][day.isoformat()].append(item)
        comparisons = []
        for kind, by_day in sorted(groups.items()):
            sessions = [_session(day, items, kind) for day, items in sorted(by_day.items())]
            first, latest = sessions[0], sessions[-1]
            enough = len(sessions) >= 2
            comparisons.append({
                "load_kind": kind,
                "unit": UNITS[kind],
                "training_days": len(sessions),
                "first_session": first,
                "latest_session": latest,
                "top_load_change_kg": (
                    round(latest["top_load_kg"] - first["top_load_kg"], 6)
                    if enough and kind != "bodyweight" else None
                ),
                "comparison_note": (
                    "Only one recorded date; no trend can be established."
                    if not enough else
                    "Compare within this load kind only; repetitions, range of motion and technique may differ."
                ),
            })
        stations.append({
            "station": station,
            "training_days": len({day for day, _ in rows}),
            "sets": sum(len(card["sets"]) for _, card in rows),
            "load_groups": comparisons,
        })

    return {
        "scope": {
            "supplied_records": len(cards),
            "included_records": len(active),
            "excluded_future_records": sum(day > today for day, _ in dated),
            "first_date": active[0][0].isoformat() if active else None,
            "last_date": active[-1][0].isoformat() if active else None,
            "coverage": "supplied active records only; complete history not verified",
        },
        "totals": {
            "training_days": len({day for day, _ in active}),
            "stations": len(stations),
            "sets": len(all_sets),
            "repetitions": sum(item["reps"] for item in all_sets),
        },
        "last_7_days": recent(7),
        "last_28_days": recent(28),
        "stations": stations,
    }
