"""Personal records of a training day and its totals, for the shareable picture."""

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from .workout import Entry, LoadKind, WorkoutSet


class RecordKind(StrEnum):
    WEIGHT = "weight"  # heavier than ever before
    REPS = "reps"      # more repetitions than ever at this weight or heavier


@dataclass(frozen=True)
class Record:
    exercise: str
    kind: RecordKind
    load: LoadKind
    kg: int | float | None          # None for bodyweight
    reps: int
    previous_kg: int | float | None
    previous_reps: int


@dataclass(frozen=True)
class DayTotals:
    """Working sets only: warmups are not part of the result."""

    exercises: int
    working_sets: int
    repetitions: int


def _working(entries: list[Entry]) -> dict[LoadKind, list[WorkoutSet]]:
    groups: dict[LoadKind, list[WorkoutSet]] = defaultdict(list)
    for entry in entries:
        if entry.deleted:
            continue
        for item in entry.sets:
            if not item.is_warmup:
                groups[item.load].append(item)
    return groups


def _most_reps(sets: list[WorkoutSet], kg: int | float) -> int:
    return max(item.reps for item in sets if item.kg == kg)


def _record(name: str, load: LoadKind, today: list[WorkoutSet], past: list[WorkoutSet]):
    if load is LoadKind.BODYWEIGHT:
        best, before = max(i.reps for i in today), max(i.reps for i in past)
        if best > before:
            return Record(name, RecordKind.REPS, load, None, best, None, before)
        return None
    top, before = max(i.kg for i in today), max(i.kg for i in past)
    if top > before:
        return Record(
            name, RecordKind.WEIGHT, load, top, _most_reps(today, top), before,
            _most_reps(past, before),
        )
    # No heavier weight: more repetitions than ever at this weight or above it.
    for kg in sorted({i.kg for i in today}, reverse=True):
        reps = _most_reps(today, kg)
        heavier = [i for i in past if i.kg >= kg]
        if not heavier:
            continue
        best = max(heavier, key=lambda i: (i.reps, -i.kg))
        if reps > best.reps:
            return Record(name, RecordKind.REPS, load, kg, reps, best.kg, best.reps)
    return None


def find_records(day: list[Entry], earlier: dict[int, list[Entry]]) -> list[Record]:
    """At most one record per exercise of ``day``, a weight record first.

    ``earlier`` holds entries of the same exercises keyed by exercise id; only those
    dated before the day count. Working sets are compared within one load kind, and an
    exercise done for the first time sets no record.
    """
    records = []
    for entry in day:
        if entry.deleted:
            continue
        before = [e for e in earlier.get(entry.exercise.id, ()) if e.date < entry.date]
        past = _working(before)
        found = [
            record
            for load, sets in _working([entry]).items()
            if past.get(load)
            and (record := _record(entry.exercise.name, load, sets, past[load])) is not None
        ]
        if found:
            records.append(min(found, key=lambda r: r.kind is not RecordKind.WEIGHT))
    return records


def day_totals(day: list[Entry]) -> DayTotals:
    working = [
        [item for item in entry.sets if not item.is_warmup]
        for entry in day if not entry.deleted
    ]
    return DayTotals(
        exercises=sum(1 for sets in working if sets),
        working_sets=sum(len(sets) for sets in working),
        repetitions=sum(item.reps for sets in working for item in sets),
    )
