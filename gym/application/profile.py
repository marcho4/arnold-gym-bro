import secrets
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

from ..domain.errors import DomainError
from ..domain.profile import (
    FIELDS,
    NOTES,
    ProfilePatch,
    ProfileRevision,
    notes,
    patched,
    stated_on,
    values,
)
from ..domain.text import plural
from .ports import CoachMemory, UnitOfWork
from .views import ProfileItem, ProfileNote, ProfileView

UNDO_LIMIT = 20
YEARS = ("год", "года", "лет")
STALE_UNDO = "Это изменение уже не отменить: после него данные о себе менялись."
NOTHING_NEW = "Это уже записано."
NOTHING_TO_CLEAR = "Удалять нечего: этого в профиле уже нет."
SEXES = {"male": "мужской", "female": "женский"}


def _show(key: str, value: Any) -> str:
    if isinstance(value, (int, float)):
        text = f"{value:g}".replace(".", ",")
        if key == "age":
            return plural(int(value), YEARS)
        return text + {"height_cm": " см", "weight_kg": " кг"}.get(key, "")
    return SEXES.get(str(value).casefold(), str(value))


@dataclass(frozen=True)
class ProfileChanged:
    """A saved change of the profile, or one taken back. ``fields`` is empty if nothing changed."""

    fields: tuple[str, ...]
    notices: tuple[str, ...]
    revision_id: str | None = None
    undone: bool = False


class ProfileService:
    """The only writer of the profile, whoever asks: a message, a button, the coach, /program."""

    def change(
        self, memory: CoachMemory, patch: ProfilePatch, today: date,
        last_revision_id: int, last_rename_id: int,
    ) -> ProfileChanged:
        old = memory.profile
        new = patched(old, patch, today)
        before, after = ProfileRevision.diff(old, new)
        if not before and not after:
            only_clears = not patch.set and not patch.add_notes
            return ProfileChanged((), (NOTHING_TO_CLEAR if only_clears else NOTHING_NEW,))
        revision = ProfileRevision(
            secrets.token_hex(3), before, after, last_revision_id, last_rename_id
        )
        # Clearing everything also drops the older values kept for undo.
        past = [] if patch.clear_all else memory.profile_undo
        memory.profile = new
        memory.profile_undo = [*past, asdict(revision)][-UNDO_LIMIT:]
        notices = ("Данные о себе удалены",) if patch.clear_all and not new else tuple(
            self._notices(old, new, revision.keys, today)
        )
        return ProfileChanged(self._fields(revision), notices, revision.id)

    async def change_in(
        self, uow: UnitOfWork, user_id: int, memory: CoachMemory, patch: ProfilePatch, today: date
    ) -> ProfileChanged:
        """Change a loaded memory; the caller saves it."""
        rename = await uow.journal.latest_rename(user_id)
        return self.change(
            memory, patch, today,
            await uow.journal.last_revision_id(user_id), rename.id if rename else 0,
        )

    async def apply(
        self, uow: UnitOfWork, user_id: int, patch: ProfilePatch, today: date
    ) -> ProfileChanged:
        memory = await uow.coach.get(user_id)
        result = await self.change_in(uow, user_id, memory, patch, today)
        if result.fields:
            await uow.coach.save(user_id, memory)
        return result

    async def latest(self, uow: UnitOfWork, user_id: int) -> ProfileRevision | None:
        """The newest change that can still be taken back."""
        memory = await uow.coach.get(user_id)
        for data in reversed(memory.profile_undo):
            revision = ProfileRevision(**data)
            if revision.can_undo(memory.profile):
                return revision
        return None

    async def undo(
        self, uow: UnitOfWork, user_id: int, revision_id: str, today: date
    ) -> ProfileChanged:
        memory = await uow.coach.get(user_id)
        data = next((d for d in memory.profile_undo if d["id"] == revision_id), None)
        revision = ProfileRevision(**data) if data else None
        if revision is None or not revision.can_undo(memory.profile):
            raise DomainError(STALE_UNDO)
        old, memory.profile = memory.profile, revision.undo(memory.profile)
        memory.profile_undo = [d for d in memory.profile_undo if d["id"] != revision_id]
        await uow.coach.save(user_id, memory)
        fields = self._fields(revision)
        if len(fields) > 3:
            notice = "Отменено изменение данных о себе"
        else:
            now = values(memory.profile, today)
            was = values(old, today)
            parts = []
            for key in fields:
                if key == NOTES:
                    parts.append("заметки как были")
                elif key in now:
                    back = "снова " if now[key] != was.get(key) else ""
                    parts.append(f"{FIELDS[key].label.lower()} — {back}{_show(key, now[key])}")
                elif key in FIELDS:
                    parts.append(f"{FIELDS[key].label.lower()} — не указано")
            notice = "Отменено: " + (", ".join(parts) or "удаление данных о себе")
        return ProfileChanged(fields, (notice,), revision.id, undone=True)

    async def view(
        self,
        uow: UnitOfWork,
        user_id: int,
        today: date,
        *,
        notices: tuple[str, ...] = (),
        warning: str | None = None,
        undo_id: str | None = None,
        clearing: bool = False,
        transcript: str | None = None,
    ) -> ProfileView:
        profile = (await uow.coach.get(user_id)).profile
        known = values(profile, today)
        items = tuple(
            ProfileItem(
                key, rule.label, _show(key, known[key]) if key in known else None,
                stated_on(profile, key) if key == "weight_kg" else None,
            )
            for key, rule in FIELDS.items()
        )
        saved = tuple(
            ProfileNote(note["id"], note["text"], date.fromisoformat(note["date"]))
            for note in notes(profile)
        )
        return ProfileView(
            today=today, items=items, notes=saved, notices=notices, warning=warning,
            undo_id=undo_id, clearing=clearing and bool(known or saved), transcript=transcript,
        )

    @staticmethod
    def _fields(revision: ProfileRevision) -> tuple[str, ...]:
        names = {"age_on": "age", "weight_on": "weight_kg"}
        touched = {names.get(key, key) for key in revision.keys}
        # Unknown keys of an old profile have no name to show.
        return tuple(key for key in (*FIELDS, NOTES) if key in touched) or ("other",)

    @staticmethod
    def _notices(old: dict, new: dict, keys: set[str], today: date) -> list[str]:
        before, after = values(old, today), values(new, today)
        lines = []
        for key, rule in FIELDS.items():
            if key not in keys and not (key == "age" and "age_on" in keys) and not (
                key == "weight_kg" and "weight_on" in keys
            ):
                continue
            if key not in after:
                lines.append(f"Удалено: {rule.label.lower()}")
                continue
            line = f"{rule.label}: {_show(key, after[key])}"
            if rule.low is not None and key in before and before[key] != after[key]:
                line += f" (было {_show(key, before[key])})"
            lines.append(line)
        was, now = notes(old), notes(new)
        ids = {note["id"] for note in was}
        kept = {note["id"] for note in now}
        lines += [f"Удалена заметка «{note['text']}»" for note in was if note["id"] not in kept]
        lines += [f"Заметка: «{note['text']}»" for note in now if note["id"] not in ids]
        return lines
