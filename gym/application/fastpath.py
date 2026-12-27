from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
import re

from ..domain.naming import fold_name, normalize_name
from ..domain.workout import Exercise, LoadKind
from .commands import Action, Interpretation, Operation, SetSpec
from .routing import MessageIntent
from .views import Undo, UserAction

UNDO_WORDS = frozenset({"отмени", "отменить", "откати", "откат", "верни как было"})
REPEAT_WORDS = frozenset({"как в прошлый раз", "как прошлый раз", "то же самое"})

MAX_FAST_KG = 1000.0
MAX_FAST_REPS = 200
MAX_FAST_SETS = 12
MAX_CONTINUATION_STEP = 5

_LEAD_MORE_RE = re.compile(r"^ещ[ёе](?:\s*,\s*|\s+)", re.IGNORECASE)
_PAIR_RE = re.compile(
    r"(?P<kg>\d+(?:[.,]\d{1,2})?)"
    r"(?:\s*(?P<unit>кг)\.?)?"
    r"(?:\s+(?P<word_sep>на)\s+|\s*(?P<sym_sep>[xх×*])\s*)"
    r"(?P<reps>\d+)"
    r"(?![0-9A-Za-zА-Яа-яЁё_.])",
    re.IGNORECASE,
)
_BARE_REPS_RE = re.compile(r"(?P<reps>\d+)(?![0-9A-Za-zА-Яа-яЁё_.])")
_DELIM_RE = re.compile(r"(?:\s*[,;\n]+\s*|\s+и\s+)", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zа-яё]+", re.IGNORECASE)

_SHOW_TODAY = frozenset({
    "сегодня",
    "сегодняшняя тренировка",
    "сегодняшнюю тренировку",
    "покажи сегодняшнюю тренировку",
    "покажи тренировку за сегодня",
    "покажи сегодня",
    "что я делал сегодня",
    "что я делала сегодня",
    "что я сегодня делал",
    "что я сегодня делала",
    "что сегодня",
    "тренировка сегодня",
    "тренировка за сегодня",
})
_SHOW_YESTERDAY = frozenset({
    "вчера",
    "вчерашняя тренировка",
    "вчерашнюю тренировку",
    "покажи вчерашнюю тренировку",
    "покажи тренировку за вчера",
    "покажи вчера",
    "что я делал вчера",
    "что я делала вчера",
    "что я вчера делал",
    "что я вчера делала",
    "что было вчера",
    "тренировка вчера",
    "тренировка за вчера",
})
_SHOW_DAY_BEFORE = frozenset({
    "позавчера",
    "позавчерашняя тренировка",
    "позавчерашнюю тренировку",
    "покажи позавчерашнюю тренировку",
    "покажи позавчера",
    "что я делал позавчера",
    "что я делала позавчера",
    "что было позавчера",
    "тренировка позавчера",
})
_SHOW_PREVIOUS_WORKOUT = frozenset({
    "прошлая тренировка",
    "прошлую тренировку",
    "покажи прошлую тренировку",
    "предыдущая тренировка",
    "предыдущую тренировку",
    "покажи предыдущую тренировку",
})
_SHOW_LAST_WORKOUT = frozenset({
    "последняя тренировка",
    "последнюю тренировку",
    "покажи последнюю тренировку",
})

_SHOW_EXERCISE_PREFIXES = (
    "что я делала на ",
    "что я делал на ",
    "что было на ",
    "что было в ",
    "покажи историю ",
    "история упражнения ",
    "история по ",
    "история ",
    "покажи упражнение ",
    "покажи ",
    "открой упражнение ",
    "открой ",
)

_REPEAT_TRIGGER_WORDS = frozenset({
    "повтори",
    "повторить",
    "повторяю",
    "повтор",
    "аналогично",
    "тоже",
    "самое",
    "прошлый",
    "прошлую",
    "прошлое",
    "прошлого",
    "тогда",
    "обычно",
    "дубль",
})
_REPEAT_ALLOWED_WORDS = _REPEAT_TRIGGER_WORDS | frozenset({
    "как",
    "в",
    "то",
    "же",
    "что",
    "раз",
    "так",
    "также",
    "сделал",
    "сделала",
    "тренировка",
    "тренировку",
    "тренировки",
    "сессию",
    "запись",
    "это",
    "ту",
    "и",
    "я",
    "сегодня",
})


@dataclass(frozen=True)
class DirectAction:
    action: UserAction


@dataclass(frozen=True)
class FastInterpretation:
    interpretation: Interpretation


PreJevMatch = DirectAction | FastInterpretation


def _normal(text: str) -> str:
    return " ".join(text.casefold().strip(" .!?…").split())


def _parse_numeric_sets(text: str) -> tuple[SetSpec, ...] | None:
    cleaned = text.strip()
    if cleaned.endswith((".", "!")) and not cleaned.endswith(".."):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        return None
    cleaned = _LEAD_MORE_RE.sub("", cleaned, count=1).strip()
    if not cleaned:
        return None

    sets: list[SetSpec] = []
    pos = 0
    length = len(cleaned)
    current_kg: int | float | None = None
    last_reps: int | None = None

    while pos < length:
        if len(sets) >= MAX_FAST_SETS:
            return None
        pair = _PAIR_RE.match(cleaned, pos)
        if pair is not None:
            raw_kg = pair.group("kg").replace(",", ".")
            try:
                kg_float = float(raw_kg)
                reps = int(pair.group("reps"))
            except ValueError:
                return None
            if not (0 < kg_float <= MAX_FAST_KG and 1 <= reps <= MAX_FAST_REPS):
                return None
            # Reject ambiguous "3x10" / "5x5" / "3 на 10" sets-by-reps notation when no "кг" unit is present.
            if (
                pair.group("unit") is None
                and kg_float <= 5
                and kg_float.is_integer()
            ):
                return None
            kg: int | float = int(kg_float) if kg_float.is_integer() else kg_float
            sets.append(SetSpec(kg=kg, reps=reps, load=LoadKind.KG))
            current_kg = kg
            last_reps = reps
            pos = pair.end()
        elif current_kg is not None and last_reps is not None:
            bare = _BARE_REPS_RE.match(cleaned, pos)
            if bare is None:
                return None
            reps = int(bare.group("reps"))
            if not (1 <= reps <= MAX_FAST_REPS):
                return None
            # Guard against truncated weight like "60 на 12, 70" being misread as 70 reps.
            if reps > last_reps + MAX_CONTINUATION_STEP:
                return None
            sets.append(SetSpec(kg=current_kg, reps=reps, load=LoadKind.KG))
            last_reps = reps
            pos = bare.end()
        else:
            return None

        if pos == length:
            break
        delim = _DELIM_RE.match(cleaned, pos)
        if delim is None:
            return None
        pos = delim.end()
        if pos == length:
            return None

    return tuple(sets) if sets else None


def might_match_numeric_sets(text: str) -> bool:
    """True when ``text`` parses as unambiguous numeric sets (before checking focus LoadKind)."""
    if not text or "?" in text:
        return False
    return _parse_numeric_sets(text) is not None


def match_pre_jev(
    text: str,
    *,
    has_pending: bool,
    coach_spoke_last: bool,
    has_focus: bool,
    focus_date: date | None,
    focus_is_kg: bool,
    today: date,
) -> PreJevMatch | None:
    """Pure deterministic pre-Jev fast-path resolver (zero I/O, zero network calls)."""
    if has_pending or not text or "?" in text:
        return None
    norm = _normal(text)
    if not norm:
        return None
    if norm in UNDO_WORDS:
        return DirectAction(Undo())
    if not has_focus or coach_spoke_last:
        return None
    if focus_date == today and norm in REPEAT_WORDS:
        return FastInterpretation(Interpretation(operations=(Operation(Action.REPEAT),)))
    if focus_is_kg:
        sets = _parse_numeric_sets(text)
        if sets is not None:
            return FastInterpretation(
                Interpretation(operations=(Operation(Action.ADD, sets=sets),))
            )
    return None


def _match_show_day(
    text: str, *, today: date, training_days: tuple[date, ...]
) -> Interpretation | None:
    norm = _normal(text).replace("ё", "е")
    if norm in _SHOW_TODAY:
        return Interpretation(operations=(Operation(Action.DAY, date=today),))
    if norm in _SHOW_YESTERDAY:
        return Interpretation(operations=(Operation(Action.DAY, date=today - timedelta(days=1)),))
    if norm in _SHOW_DAY_BEFORE:
        return Interpretation(operations=(Operation(Action.DAY, date=today - timedelta(days=2)),))
    if norm in _SHOW_PREVIOUS_WORKOUT:
        previous = next((day for day in training_days if day < today), None)
        if previous is not None:
            return Interpretation(operations=(Operation(Action.DAY, date=previous),))
        return None
    if norm in _SHOW_LAST_WORKOUT:
        if training_days:
            return Interpretation(operations=(Operation(Action.DAY, date=training_days[0]),))
        return None
    return None


def _match_show_exercise(text: str, *, exercises: Sequence[Exercise]) -> Interpretation | None:
    if not exercises:
        return None
    cleaned = " ".join(text.strip().rstrip(".!?…").split())
    folded = fold_name(cleaned)
    candidate = cleaned
    for prefix in _SHOW_EXERCISE_PREFIXES:
        if folded.startswith(prefix):
            source = cleaned if len(folded) == len(cleaned) else folded
            candidate = source[len(prefix):].strip()
            break
    candidate = candidate.strip(" «»\"'").strip()
    if not candidate:
        return None

    exact_key = normalize_name(candidate)
    exact = [ex for ex in exercises if normalize_name(ex.name) == exact_key]
    if len(exact) == 1:
        return Interpretation(operations=(Operation(Action.SHOW, exercise=exact[0].name),))
    if len(exact) > 1:
        return None

    fold_key = fold_name(candidate)
    folded_matches = [ex for ex in exercises if fold_name(ex.name) == fold_key]
    if len(folded_matches) == 1:
        return Interpretation(operations=(Operation(Action.SHOW, exercise=folded_matches[0].name),))
    return None


def _match_repeat(
    text: str,
    *,
    today: date,
    exercises: Sequence[Exercise],
    has_focus: bool,
    focus_date: date | None,
) -> Interpretation | None:
    if not has_focus or focus_date != today:
        return None
    if "?" in text or any(ch.isdigit() for ch in text):
        return None
    folded = fold_name(text)
    words = _WORD_RE.findall(folded)
    if not words:
        return None
    # Strict closed whitelist: any unknown exercise name, spoken number, weekday, note,
    # RIR, or modifier falls through to the LLM interpreter.
    if not all(word in _REPEAT_ALLOWED_WORDS for word in words):
        return None
    if not any(word in _REPEAT_TRIGGER_WORDS for word in words):
        return None
    return Interpretation(operations=(Operation(Action.REPEAT),))


def match_post_jev(
    intent: MessageIntent,
    text: str,
    *,
    today: date,
    training_days: tuple[date, ...],
    exercises: Sequence[Exercise],
    has_focus: bool,
    focus_date: date | None,
) -> Interpretation | None:
    """Pure deterministic post-Jev resolver for HIGH-certainty journal intents (no pending)."""
    if not text or not text.strip():
        return None
    if intent is MessageIntent.JOURNAL_SHOW_DAY:
        return _match_show_day(text, today=today, training_days=training_days)
    if intent is MessageIntent.JOURNAL_SHOW_EXERCISE:
        return _match_show_exercise(text, exercises=exercises)
    if intent is MessageIntent.JOURNAL_REPEAT:
        return _match_repeat(
            text,
            today=today,
            exercises=exercises,
            has_focus=has_focus,
            focus_date=focus_date,
        )
    return None
