"""Owner-scoped journal mutations. Call inside ``async with session.begin()``.

JSON cards are the only boundary with the AI and dialog layers. ORM objects never
escape this module; every mutation checks a concrete destination/source revision.
"""

from __future__ import annotations

import copy
import math
from datetime import date
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from gym.db import ConflictError, Entry, EntryRevision, Station, Storage, utcnow


class DomainError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


LOAD_KINDS = {"kg", "kg_per_hand", "kg_per_side", "bodyweight"}
SET_FIELDS = {"kg", "reps", "load_kind", "rir", "note"}


def normalize_station(name: str) -> str:
    if not isinstance(name, str):
        raise DomainError("station_required", "Укажите тренажёр или упражнение.")
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > 200:
        raise DomainError(
            "invalid_station", "Название упражнения должно содержать от 1 до 200 символов."
        )
    return cleaned.lower()


def _number(
    value: Any, label: str, minimum: float, maximum: float | None = None, strict: bool = False
) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DomainError("invalid_set", f"{label}: укажите число.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if (
        not finite
        or value < minimum
        or (strict and value == minimum)
        or (maximum is not None and value > maximum)
    ):
        raise DomainError("invalid_set", f"Недопустимое значение: {label}.")
    return value


def validate_set(raw: dict[str, Any], position: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise DomainError("invalid_set", "Подход должен содержать вес и повторы.")
    reps = _number(raw.get("reps"), "Повторы", 0, strict=True)
    if not isinstance(reps, int):
        raise DomainError("invalid_set", "Количество повторов должно быть целым.")
    kind = raw.get("load_kind")
    if kind not in LOAD_KINDS:
        raise DomainError(
            "invalid_set", "Уточните тип нагрузки: кг, на руку, на сторону или свой вес."
        )
    if kind == "bodyweight":
        if raw.get("kg") is not None:
            raise DomainError("invalid_set", "Для своего веса не указывайте килограммы.")
        kg = None
    else:
        kg = _number(raw.get("kg"), "Вес", 0, strict=True)
    rir = raw.get("rir")
    if rir is not None:
        rir = _number(rir, "RIR", 0, 10)
        if not isinstance(rir, int):
            raise DomainError("invalid_set", "RIR должен быть целым числом от 0 до 10.")
    note = raw.get("note")
    if note is not None and not isinstance(note, str):
        raise DomainError("invalid_set", "Заметка к подходу должна быть текстом.")
    return {
        "position": position,
        "kg": kg,
        "reps": int(reps),
        "load_kind": kind,
        "rir": rir,
        "note": note,
    }


def _note(value: Any) -> str | None:
    if value is not None and not isinstance(value, str):
        raise DomainError("invalid_note", "Заметка должна быть текстом.")
    return value


def _patch_sets(sets: list[dict[str, Any]], patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = copy.deepcopy(sets)
    seen = set()
    for patch in patches:
        if not isinstance(patch, dict):
            raise DomainError("invalid_patch", "Укажите номер исправляемого подхода.")
        patch = {key: value for key, value in patch.items() if value is not None}
        if set(patch) - (SET_FIELDS | {"position"}) or not (set(patch) & SET_FIELDS):
            raise DomainError("invalid_patch", "Укажите конкретные поля для исправления подхода.")
        position = patch.get("position")
        if type(position) is int and position == -1:
            position = len(result)
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or position < 1
            or position > len(result)
            or position in seen
        ):
            raise DomainError("invalid_patch", "Укажите существующий уникальный номер подхода.")
        seen.add(position)
        updated = {
            **result[position - 1],
            **{key: value for key, value in patch.items() if key in SET_FIELDS},
        }
        # A load-kind change to bodyweight explicitly removes the numerical load.
        if patch.get("load_kind") == "bodyweight" and "kg" not in patch:
            updated["kg"] = None
        result[position - 1] = validate_set(updated, position)
    return result


class DomainService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.storage = Storage(session)

    async def _station(self, user_id: int, name: str, create: bool = False) -> Station | None:
        normal = normalize_station(name)
        station = (
            await self.session.execute(
                select(Station).where(Station.user_id == user_id, Station.normalized_name == normal)
            )
        ).scalar_one_or_none()
        if station is None and create:
            station = Station(user_id=user_id, name=" ".join(name.split()), normalized_name=normal)
            self.session.add(station)
            await self.session.flush()
        return station

    @staticmethod
    def _card(entry: Entry, station: Station) -> dict[str, Any]:
        return {
            "id": entry.id,
            "station": station.name,
            "station_id": station.id,
            "date": entry.training_date.isoformat(),
            "sets": copy.deepcopy(entry.sets),
            "session_note": entry.session_note,
            "next_time": entry.next_time,
            "revision": entry.revision,
            "deleted": entry.deleted_at is not None,
        }

    async def get_entry(
        self, user_id: int, entry_id: int, include_deleted: bool = False
    ) -> dict[str, Any] | None:
        query = (
            select(Entry, Station)
            .join(Station, Entry.station_id == Station.id)
            .where(Entry.user_id == user_id, Station.user_id == user_id, Entry.id == entry_id)
        )
        if not include_deleted:
            query = query.where(Entry.deleted_at.is_(None))
        row = (await self.session.execute(query)).first()
        return self._card(*row) if row else None

    async def get_destination(
        self, user_id: int, station: str, training_date: date | str, include_deleted: bool = True
    ) -> dict[str, Any] | None:
        station_row = await self._station(user_id, station)
        if station_row is None:
            return None
        day = date.fromisoformat(training_date) if isinstance(training_date, str) else training_date
        entry = await self._find(user_id, station_row.id, day)
        return (
            self._card(entry, station_row)
            if entry and (include_deleted or entry.deleted_at is None)
            else None
        )

    async def history(
        self, user_id: int, station: str | None = None, limit: int = 20, offset: int = 0
    ) -> list[dict[str, Any]]:
        query = (
            select(Entry, Station)
            .join(Station, Entry.station_id == Station.id)
            .where(Entry.user_id == user_id, Station.user_id == user_id, Entry.deleted_at.is_(None))
        )
        if station is not None:
            query = query.where(Station.normalized_name == normalize_station(station))
        rows = (
            await self.session.execute(
                query.order_by(Entry.training_date.desc(), Entry.id.desc()).limit(
                    max(1, min(limit, 1000))
                ).offset(max(0, offset))
            )
        ).all()
        return [self._card(*row) for row in rows]

    async def snapshot(self, user_id: int, training_date: date | str) -> list[dict[str, Any]]:
        day = date.fromisoformat(training_date) if isinstance(training_date, str) else training_date
        rows = (
            await self.session.execute(
                select(Entry, Station)
                .join(Station, Entry.station_id == Station.id)
                .where(
                    Entry.user_id == user_id,
                    Station.user_id == user_id,
                    Entry.training_date == day,
                    Entry.deleted_at.is_(None),
                )
                .order_by(Entry.id)
            )
        ).all()
        return [self._card(*row) for row in rows]

    async def dialog_cards(self, user_id: int, training_date: date | str) -> list[dict[str, Any]]:
        """Six recent dates per personal station, without truncating station lists."""
        day = date.fromisoformat(training_date) if isinstance(training_date, str) else training_date
        ranked = (
            select(
                Entry.id.label("entry_id"),
                func.row_number()
                .over(
                    partition_by=Entry.station_id,
                    order_by=(Entry.training_date.desc(), Entry.id.desc()),
                )
                .label("rank"),
            )
            .where(Entry.user_id == user_id, Entry.deleted_at.is_(None), Entry.training_date <= day)
            .subquery()
        )
        rows = (
            await self.session.execute(
                select(Entry, Station)
                .join(Station, Entry.station_id == Station.id)
                .join(ranked, ranked.c.entry_id == Entry.id)
                .where(Entry.user_id == user_id, Station.user_id == user_id, ranked.c.rank <= 6)
                .order_by(Entry.training_date.desc(), Entry.updated_at.desc(), Entry.id.desc())
            )
        ).all()
        return [self._card(*row) for row in rows]

    async def _find(self, user_id: int, station_id: int, day: date) -> Entry | None:
        return (
            await self.session.execute(
                select(Entry)
                .where(
                    Entry.user_id == user_id,
                    Entry.station_id == station_id,
                    Entry.training_date == day,
                )
                .execution_options(populate_existing=True)
            )
        ).scalar_one_or_none()

    @staticmethod
    def _check_revision(entry: Entry | None, expected: int | None) -> None:
        if expected is not None and (entry.revision if entry else 0) != expected:
            raise ConflictError("Запись уже изменилась. Откройте свежую карточку.")

    async def apply(
        self,
        user_id: int,
        action: dict[str, Any],
        training_date: date | str,
        expected_revision: int | None = None,
        source_id: int | None = None,
        source_revision: int | None = None,
    ) -> dict[str, Any]:
        await self.storage.lock_owner(user_id)
        if hasattr(action, "model_dump"):
            action = action.model_dump(exclude_none=True)
        action = {key: value for key, value in action.items() if value is not None}
        kind = action.get("action")
        if kind not in {"append", "edit", "repeat"}:
            raise DomainError("invalid_action", "Это действие не изменяет журнал.")
        day = date.fromisoformat(training_date) if isinstance(training_date, str) else training_date
        if not isinstance(day, date):
            raise DomainError("invalid_date", "Укажите конкретный день тренировки.")
        station = await self._station(
            user_id, action.get("station"), create=kind in {"append", "repeat"}
        )
        if station is None:
            raise DomainError("not_found", "Запись для этого упражнения не найдена.")
        entry = await self._find(user_id, station.id, day)
        self._check_revision(entry, expected_revision)
        before = self._card(entry, station) if entry else None
        active = entry is not None and entry.deleted_at is None
        session_note = entry.session_note if active else None
        next_time = entry.next_time if active else None
        if kind == "append":
            raw_sets = action.get("sets") or []
            if not isinstance(raw_sets, list) or (
                not raw_sets
                and (
                    not active or not any(action.get(key) for key in ("session_note", "next_time"))
                )
            ):
                raise DomainError("incomplete_sets", "Укажите вес и повторы для каждого подхода.")
            sets = copy.deepcopy(entry.sets) if active else []
            offset = len(sets)
            if any(
                not isinstance(raw, dict) or raw.get("position") is not None for raw in raw_sets
            ):
                raise DomainError("invalid_set", "При добавлении подходов номер не указывается.")
            sets.extend(validate_set(raw, offset + i + 1) for i, raw in enumerate(raw_sets))
        elif kind == "repeat":
            if active:
                raise DomainError(
                    "destination_exists",
                    "В этот день запись уже есть. Добавьте подходы или исправьте её.",
                )
            query = select(Entry).where(
                Entry.user_id == user_id,
                Entry.station_id == station.id,
                Entry.training_date < day,
                Entry.deleted_at.is_(None),
            )
            source = (
                await self.session.execute(
                    query.order_by(Entry.training_date.desc(), Entry.id.desc())
                    .limit(1)
                    .execution_options(populate_existing=True)
                )
            ).scalar_one_or_none()
            if source is None:
                raise DomainError("source_not_found", "Нет более ранней записи для повтора.")
            if source_id is not None and source.id != source_id:
                raise ConflictError("Предыдущая запись изменилась. Откройте свежую карточку.")
            self._check_revision(source, source_revision)
            sets = [
                validate_set(
                    {
                        key: value
                        for key, value in item.items()
                        if key in {"kg", "reps", "load_kind"}
                    },
                    i + 1,
                )
                for i, item in enumerate(source.sets)
            ]
            patches = action.get("sets") or []
            if not isinstance(patches, list):
                raise DomainError("invalid_patch", "Укажите исправления по номерам подходов.")
            sets = _patch_sets(sets, patches)
        else:
            if not active:
                raise DomainError("not_found", "Активная запись за этот день не найдена.")
            sets = copy.deepcopy(entry.sets)
            patches = action.get("sets") or []
            if not isinstance(patches, list):
                raise DomainError("invalid_patch", "Укажите исправления по номерам подходов.")
            if not patches and "session_note" not in action and "next_time" not in action:
                raise DomainError("empty_edit", "Укажите, что нужно исправить.")
            sets = _patch_sets(sets, patches)
        if "session_note" in action:
            added = _note(action["session_note"])
            session_note = (
                ("\n".join(filter(None, (session_note, added))) or None)
                if kind == "append"
                else added
            )
        if "next_time" in action:
            added = _note(action["next_time"])
            next_time = (
                ("\n".join(filter(None, (next_time, added))) or None) if kind == "append" else added
            )
        if entry is None:
            entry = Entry(user_id=user_id, station_id=station.id, training_date=day, revision=0)
            self.session.add(entry)
        entry.sets, entry.session_note, entry.next_time = sets, session_note, next_time
        entry.deleted_at = None
        entry.revision += 1
        entry.updated_at = utcnow()
        await self.session.flush()
        result = self._card(entry, station)
        self.session.add(
            EntryRevision(
                entry_id=entry.id,
                user_id=user_id,
                revision=entry.revision,
                operation=kind,
                before_snapshot=before,
                after_snapshot=result,
            )
        )
        await self.session.flush()
        return result

    async def delete(
        self,
        user_id: int,
        entry_id: int,
        positions: list[int] | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Soft-delete a whole entry, or only the given set positions (renumbered after).

        Removing every set of an entry without notes deletes the entry itself.
        The revision is recorded, so the ordinary undo restores it.
        """
        await self.storage.lock_owner(user_id)
        row = (
            await self.session.execute(
                select(Entry, Station)
                .join(Station, Entry.station_id == Station.id)
                .where(Entry.user_id == user_id, Station.user_id == user_id, Entry.id == entry_id)
                .execution_options(populate_existing=True)
            )
        ).first()
        if row is None or row[0].deleted_at is not None:
            raise DomainError("not_found", "Запись для удаления не найдена.")
        entry, station = row
        self._check_revision(entry, expected_revision)
        before = self._card(entry, station)
        if positions:
            if any(
                type(p) is not int or not 1 <= p <= len(entry.sets) for p in positions
            ) or len(set(positions)) != len(positions):
                raise DomainError("invalid_patch", "Укажите существующие номера подходов.")
            kept = [s for i, s in enumerate(entry.sets, 1) if i not in positions]
            entry.sets = [{**copy.deepcopy(s), "position": i} for i, s in enumerate(kept, 1)]
        if not positions or not entry.sets and not entry.session_note and not entry.next_time:
            entry.sets, entry.session_note, entry.next_time = [], None, None
            entry.deleted_at = utcnow()
        entry.revision += 1
        entry.updated_at = utcnow()
        await self.session.flush()
        result = self._card(entry, station)
        self.session.add(
            EntryRevision(
                entry_id=entry.id,
                user_id=user_id,
                revision=entry.revision,
                operation="delete",
                before_snapshot=before,
                after_snapshot=result,
            )
        )
        await self.session.flush()
        return result

    async def undo_available(self, user_id: int, entry_id: int, expected_revision: int) -> bool:
        query = (
            select(EntryRevision.id)
            .join(Entry, EntryRevision.entry_id == Entry.id)
            .where(
                Entry.user_id == user_id,
                EntryRevision.user_id == user_id,
                Entry.id == entry_id,
                Entry.revision == expected_revision,
                EntryRevision.revision == Entry.revision,
                # A deleted entry can be restored only from its own delete revision.
                or_(Entry.deleted_at.is_(None), EntryRevision.operation == "delete"),
                EntryRevision.operation != "undo",
                EntryRevision.undone_at.is_(None),
            )
        )
        return (await self.session.execute(query)).scalar_one_or_none() is not None

    async def undo(
        self,
        user_id: int,
        station: str,
        training_date: date | str,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        await self.storage.lock_owner(user_id)
        day = date.fromisoformat(training_date) if isinstance(training_date, str) else training_date
        query = (
            select(EntryRevision, Entry, Station)
            .join(Entry, EntryRevision.entry_id == Entry.id)
            .join(Station, Entry.station_id == Station.id)
            .where(
                EntryRevision.user_id == user_id,
                Entry.user_id == user_id,
                Station.user_id == user_id,
                EntryRevision.undone_at.is_(None),
                EntryRevision.operation != "undo",
                EntryRevision.revision == Entry.revision,
                Station.normalized_name == normalize_station(station),
                Entry.training_date == day,
            )
        )
        row = (
            await self.session.execute(
                query.order_by(EntryRevision.id.desc())
                .limit(1)
                .execution_options(populate_existing=True)
            )
        ).first()
        if row is None:
            raise DomainError("nothing_to_undo", "Нет действия, которое можно отменить.")
        revision, entry, station_row = row
        self._check_revision(entry, expected_revision)
        before_undo = self._card(entry, station_row)
        previous = revision.before_snapshot
        if previous is None:
            entry.sets = []
            entry.session_note = None
            entry.next_time = None
            entry.deleted_at = utcnow()
        else:
            entry.sets = copy.deepcopy(previous["sets"])
            entry.session_note, entry.next_time = previous["session_note"], previous["next_time"]
            entry.deleted_at = utcnow() if previous["deleted"] else None
        entry.revision += 1
        entry.updated_at = revision.undone_at = utcnow()
        await self.session.flush()
        result = self._card(entry, station_row)
        self.session.add(
            EntryRevision(
                entry_id=entry.id,
                user_id=user_id,
                revision=entry.revision,
                operation="undo",
                before_snapshot=before_undo,
                after_snapshot=result,
            )
        )
        await self.session.flush()
        return result
