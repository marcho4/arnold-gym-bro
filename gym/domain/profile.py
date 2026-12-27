"""What a person told about themselves: the rules of the stored profile.

The profile is a plain dict (JSONB). Besides the fields below it holds ``age_on`` and
``weight_on``, the dates those facts were stated, and ``notes``. Profiles saved before these
rules may lack the dates or break the bounds: they are read as they are, and only new values
are checked.
"""

import math
import secrets
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .errors import DomainError

MAX_NOTES = 10
MAX_NOTE = 200
NOTES = "notes"


@dataclass(frozen=True)
class FieldRule:
    label: str
    low: float | None = None     # a number within low..high; text when None
    high: float | None = None
    whole: bool = False
    limit: int = 500             # characters of a text


FIELDS: dict[str, FieldRule] = {
    "height_cm": FieldRule("Рост", 100, 250),
    "weight_kg": FieldRule("Вес", 25, 350),
    "age": FieldRule("Возраст", 10, 100, whole=True),
    "sex": FieldRule("Пол", limit=100),
    "goal": FieldRule("Цель", limit=1000),
    "experience": FieldRule("Опыт"),
    "limitations": FieldRule("Ограничения"),
    "equipment": FieldRule("Оборудование"),
    "days_per_week": FieldRule("Тренировок в неделю", 1, 7, whole=True),
    "session_minutes": FieldRule("Минут на тренировку", 5, 600, whole=True),
    "activity_level": FieldRule("Активность"),
    "diet_preferences": FieldRule("Питание"),
}
# When a fact that goes stale was stated.
STATED_ON = {"age": "age_on", "weight_kg": "weight_on"}


@dataclass(frozen=True)
class ProfilePatch:
    """Changes the user asked for. ``forget_notes`` are 1-based numbers from the card."""

    set: dict[str, Any] = field(default_factory=dict)  # FIELDS, or birth_year for the age
    clear: tuple[str, ...] = ()                        # FIELDS or "notes"
    add_notes: tuple[str, ...] = ()
    forget_notes: tuple[int, ...] = ()
    forget_note_ids: tuple[str, ...] = ()
    clear_all: bool = False
    show: bool = False                                 # only open the profile

    @property
    def changes(self) -> bool:
        return bool(
            self.set or self.clear or self.add_notes or self.forget_notes
            or self.forget_note_ids or self.clear_all
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "set": self.set, "clear": list(self.clear), "add_notes": list(self.add_notes),
            "forget_notes": list(self.forget_notes), "clear_all": self.clear_all,
            "forget_note_ids": list(self.forget_note_ids), "show": self.show,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfilePatch":
        return cls(**{
            key: tuple(value) if isinstance(value, list) else value for key, value in data.items()
        })


def clean(key: str, value: Any) -> Any:
    """A value fit to be stored, or a DomainError that says what is wrong."""
    rule = FIELDS[key]
    if rule.low is None:
        text = " ".join(str(value).split())
        if not text:
            raise DomainError(f"{rule.label}: пустое значение.")
        if len(text) > rule.limit:
            raise DomainError(f"{rule.label}: не длиннее {rule.limit} знаков.")
        return text
    number = float(value)
    if not math.isfinite(number) or not rule.low <= number <= rule.high or (
        rule.whole and number != int(number)
    ):
        unit = {"height_cm": " см", "weight_kg": " кг"}.get(key, "")
        raise DomainError(
            f"{rule.label}: нужно число от {rule.low:g} до {rule.high:g}{unit}. "
            "Ничего не сохранено."
        )
    number = round(number, 1)
    return int(number) if number == int(number) else number


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def current_age(profile: dict[str, Any], today: date) -> Any:
    """The stated age plus the full years since; an old profile without a date stays as is."""
    age, on = profile.get("age"), _date(profile.get("age_on"))
    if not isinstance(age, int) or on is None:
        return age
    return age + max(0, today.year - on.year - ((today.month, today.day) < (on.month, on.day)))


def stated_on(profile: dict[str, Any], key: str) -> date | None:
    return _date(profile.get(STATED_ON.get(key, "")))


def values(profile: dict[str, Any], today: date) -> dict[str, Any]:
    """Every known filled field, in display order, with the age brought up to date."""
    current = {**profile, "age": current_age(profile, today)}
    return {key: current[key] for key in FIELDS if current.get(key) not in (None, "")}


def notes(profile: dict[str, Any]) -> list[dict[str, str]]:
    return [dict(note) for note in profile.get(NOTES) or []]


def facts(profile: dict[str, Any], today: date) -> dict[str, Any]:
    """What every model gets: exactly what the /profile card shows and nothing else."""
    result = values(profile, today)
    if "weight_kg" in result and (on := stated_on(profile, "weight_kg")):
        result["weight_stated_on"] = on.isoformat()
    if saved := notes(profile):
        result[NOTES] = [{"text": note["text"], "date": note["date"]} for note in saved]
    return result


def _set(profile: dict[str, Any], changes: dict[str, Any], today: date) -> None:
    changes = dict(changes)
    born = changes.pop("birth_year", None)
    for key, value in changes.items():
        profile[key] = clean(key, value)
        if key in STATED_ON:
            profile[STATED_ON[key]] = today.isoformat()
    if born is not None and "age" not in changes:
        # Only the age is kept. Without a birthday it grows with the calendar year.
        profile["age"] = clean("age", today.year - born)
        profile["age_on"] = date(today.year, 1, 1).isoformat()


def patched(profile: dict[str, Any], patch: ProfilePatch, today: date) -> dict[str, Any]:
    """The profile after the patch; raises DomainError and changes nothing if it is not valid."""
    result = {} if patch.clear_all else dict(profile)
    for key in patch.clear:
        result.pop(key, None)
        result.pop(STATED_ON.get(key, ""), None)
    saved = notes(result)
    if not patch.clear_all and NOTES not in patch.clear:
        for number in patch.forget_notes:
            if not 1 <= number <= len(saved):
                raise DomainError(f"Заметки №{number} нет. Номера — в карточке /profile.")
    kept = [
        note for number, note in enumerate(saved, 1)
        if number not in patch.forget_notes and note["id"] not in patch.forget_note_ids
    ]
    for text in patch.add_notes:
        text = " ".join(text.split())
        if not text or any(note["text"].casefold() == text.casefold() for note in kept):
            continue
        if len(text) > MAX_NOTE:
            raise DomainError(f"Заметка не длиннее {MAX_NOTE} знаков. Скажите короче.")
        kept.append({"id": secrets.token_hex(3), "text": text, "date": today.isoformat()})
    if len(kept) > MAX_NOTES:
        raise DomainError(
            f"Заметок может быть не больше {MAX_NOTES}. Сначала удалите лишнюю в /profile."
        )
    result.pop(NOTES, None)
    if kept:
        result[NOTES] = kept
    _set(result, patch.set, today)
    return result


@dataclass(frozen=True)
class ProfileRevision:
    """One change of the profile: only the keys it touched, before and after.

    ``last_revision_id`` and ``last_rename_id`` are the newest journal changes at that
    moment, so the profile and the journal share one order of undo.
    """

    id: str
    before: dict[str, Any]
    after: dict[str, Any]
    last_revision_id: int = 0
    last_rename_id: int = 0

    @staticmethod
    def diff(old: dict[str, Any], new: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        keys = [key for key in {**old, **new} if old.get(key) != new.get(key)]
        return (
            {key: old[key] for key in keys if key in old},
            {key: new[key] for key in keys if key in new},
        )

    @property
    def keys(self) -> set[str]:
        return {*self.before, *self.after}

    def can_undo(self, profile: dict[str, Any]) -> bool:
        return all(profile.get(key) == self.after.get(key) for key in self.keys)

    def undo(self, profile: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in profile.items() if k not in self.keys} | self.before
