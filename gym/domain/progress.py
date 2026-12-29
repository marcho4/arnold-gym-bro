"""Progress of an exercise against its best results of the last 90 days, for the heatmap."""

import datetime
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum

from .workout import Entry, LoadKind

WINDOW_DAYS = 90
MAX_LEVEL = 4


class ProgressKind(StrEnum):
    WEIGHT = "weight"  # heavier than anything in the window, whatever the repetitions
    REPS = "reps"      # more repetitions in one set at the same weight
    VOLUME = "volume"  # more repetitions over all sets at the same weight, e.g. an extra set


@dataclass(frozen=True)
class Progress:
    """One exercise that improved. For VOLUME the numbers are sums over the sets compared."""

    exercise: str
    kind: ProgressKind
    load: LoadKind
    kg: int | float | None          # None for bodyweight
    reps: int
    previous_kg: int | float | None
    previous_reps: int


@dataclass(frozen=True)
class DayProgress:
    """A training day: how many exercises were done and which of them improved."""

    date: datetime.date
    exercises: int
    progress: tuple[Progress, ...] = ()

    @property
    def level(self) -> int:
        """1 for a training without progress, then one step per improved exercise, up to 4."""
        return min(MAX_LEVEL, 1 + len(self.progress))


# Weight and repetitions of the working sets of one day. Bodyweight sets all weigh 0, so
# only their repetitions are compared.
_Session = list[tuple[int | float, int]]


def _most_reps(sets: _Session, kg: int | float) -> int:
    return max(reps for weight, reps in sets if weight == kg)


def _volume(sets: _Session, kg: int | float) -> int:
    return sum([reps for weight, reps in sets if weight >= kg])


def _improvement(
    name: str, load: LoadKind, today: _Session, sessions: list[_Session]
) -> Progress | None:
    """``today`` against the best of the past ``sessions``, all of one load kind."""

    def progress(kind: ProgressKind, kg, reps: int, previous_kg, previous_reps: int) -> Progress:
        if load is LoadKind.BODYWEIGHT:
            kg = previous_kg = None
        return Progress(name, kind, load, kg, reps, previous_kg, previous_reps)

    past = [item for session in sessions for item in session]
    known = {weight for weight, _ in past}
    top, before = max(today)[0], max(known)
    if top > before:
        return progress(
            ProgressKind.WEIGHT, top, _most_reps(today, top), before, _most_reps(past, before)
        )
    # A weight that is new but not the heaviest has nothing to be compared with.
    weights = sorted({weight for weight, _ in today} & known, reverse=True)
    for kg in weights:
        reps = _most_reps(today, kg)
        # As many repetitions with a heavier set were already a better result.
        best = max(r for weight, r in past if weight >= kg)
        if reps > best:
            best_kg = min(weight for weight, r in past if weight >= kg and r == best)
            return progress(ProgressKind.REPS, kg, reps, best_kg, best)
    for kg in weights:
        reps = _volume(today, kg)
        best = max(_volume(session, kg) for session in sessions)
        if reps > best:
            return progress(ProgressKind.VOLUME, kg, reps, kg, best)
    return None


def daily_progress(entries: list[Entry], start: datetime.date) -> list[DayProgress]:
    """Training days from ``start`` on, oldest first. Earlier entries only serve as history.

    Working sets are compared with the best result of the same exercise and load kind in
    the ``WINDOW_DAYS`` days before the day. With no such history the day is a starting
    point, not progress. An exercise improves at most once a day: weight comes before
    repetitions, and repetitions before volume.
    """
    days: dict[datetime.date, dict[int, str]] = defaultdict(dict)  # exercise names by id
    # Working sets by exercise and load kind, then by date.
    history: dict[tuple[int, LoadKind], dict[datetime.date, _Session]] = defaultdict(
        lambda: defaultdict(list)
    )
    for entry in entries:
        if entry.deleted or not entry.sets:
            continue
        days[entry.date][entry.exercise.id] = entry.exercise.name
        for item in entry.sets:
            if not item.is_warmup:
                weight = 0 if item.load is LoadKind.BODYWEIGHT else item.kg
                history[entry.exercise.id, item.load][entry.date].append((weight, item.reps))

    dates = {key: sorted(sessions) for key, sessions in history.items()}

    def improvement(exercise_id: int, name: str, day: datetime.date) -> Progress | None:
        found = []
        for load in LoadKind:
            sessions = history.get((exercise_id, load), {})
            if day not in sessions:
                continue
            trained = dates[exercise_id, load]
            first = bisect_left(trained, day - datetime.timedelta(days=WINDOW_DAYS))
            window = [sessions[date] for date in trained[first:bisect_left(trained, day)]]
            if window and (result := _improvement(name, load, sessions[day], window)):
                found.append(result)
        return min(found, key=lambda item: list(ProgressKind).index(item.kind), default=None)

    return [
        DayProgress(
            date=day,
            exercises=len(names),
            progress=tuple(
                result
                for exercise_id, name in names.items()
                if (result := improvement(exercise_id, name, day)) is not None
            ),
        )
        for day, names in sorted(days.items(), key=lambda item: item[0])
        if day >= start
    ]
