"""PostgreSQL persistence. All writes participate in the caller's transaction."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB, insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


JSON_TYPE = JSONB()
ID_TYPE = BigInteger()


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Station(Base):
    __tablename__ = "stations"
    __table_args__ = (UniqueConstraint("user_id", "normalized_name", name="uq_station_owner_name"),)
    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    normalized_name: Mapped[str] = mapped_column(String(200))


class Entry(Base):
    __tablename__ = "entries"
    __table_args__ = (
        UniqueConstraint(
            "user_id", "station_id", "training_date", name="uq_entry_owner_station_day"
        ),
    )
    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    station_id: Mapped[int] = mapped_column(ForeignKey("stations.id"))
    training_date: Mapped[date] = mapped_column(Date)
    sets: Mapped[list[dict[str, Any]]] = mapped_column(JSON_TYPE, default=list)
    session_note: Mapped[str | None] = mapped_column(Text)
    next_time: Mapped[str | None] = mapped_column(Text)
    revision: Mapped[int] = mapped_column(Integer, default=0)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class EntryRevision(Base):
    __tablename__ = "entry_revisions"
    __table_args__ = (UniqueConstraint("entry_id", "revision", name="uq_entry_revision"),)
    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True)
    entry_id: Mapped[int] = mapped_column(ForeignKey("entries.id"), index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    revision: Mapped[int] = mapped_column(Integer)
    operation: Mapped[str] = mapped_column(String(32))
    before_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSON_TYPE)
    after_snapshot: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE)
    undone_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DayDialog(Base):
    __tablename__ = "day_dialogs"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), primary_key=True)
    training_date: Mapped[date | None] = mapped_column(Date)
    state: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, default=dict)
    version: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ProcessedUpdate(Base):
    __tablename__ = "processed_updates"
    update_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    result: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Event(Base):
    __tablename__ = "events"
    __table_args__ = (Index("ix_event_type_created", "event_type", "created_at"),)
    id: Mapped[int] = mapped_column(ID_TYPE, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    event_type: Mapped[str] = mapped_column(String(64))
    properties: Mapped[dict[str, Any]] = mapped_column(JSON_TYPE, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ConflictError(ValueError):
    code = "conflict"


class Storage:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def lock_owner(self, user_id: int) -> User:
        """The owner lock orders ALL journal/dialog writes, including absent entries."""
        await self.session.execute(
            pg_insert(User)
            .values(id=user_id, created_at=utcnow())
            .on_conflict_do_nothing(index_elements=["id"])
        )
        return (
            await self.session.execute(select(User).where(User.id == user_id).with_for_update())
        ).scalar_one()

    async def get_dialog(self, user_id: int) -> dict[str, Any]:
        row = await self.session.get(DayDialog, user_id)
        return {
            "day": row.training_date.isoformat() if row and row.training_date else None,
            "version": row.version if row else 0,
            "state": dict(row.state) if row else {},
        }

    async def save_dialog(
        self,
        user_id: int,
        day: date | str | None,
        state: dict[str, Any],
        expected_version: int | None = None,
    ) -> dict[str, Any]:
        await self.lock_owner(user_id)
        row = await self.session.get(DayDialog, user_id, populate_existing=True)
        version = row.version if row else 0
        if expected_version is not None and version != expected_version:
            raise ConflictError("Диалог изменился. Повторите действие.")
        if row is None:
            row = DayDialog(user_id=user_id)
            self.session.add(row)
        row.training_date = date.fromisoformat(day) if isinstance(day, str) else day
        row.state, row.version, row.updated_at = dict(state), version + 1, utcnow()
        await self.session.flush()
        return await self.get_dialog(user_id)

    async def get_processed(self, update_id: int, user_id: int) -> dict[str, Any] | None:
        row = await self.session.get(ProcessedUpdate, update_id)
        return dict(row.result) if row and row.user_id == user_id else None

    async def record_processed(self, update_id: int, user_id: int, result: dict[str, Any]) -> None:
        self.session.add(ProcessedUpdate(update_id=update_id, user_id=user_id, result=result))
        await self.session.flush()

    async def add_event(
        self,
        user_id: int,
        day: date | str | None = None,
        update_id: int | None = None,
        kind: str = "",
        payload: dict[str, Any] | None = None,
    ) -> None:
        properties = dict(payload or {})
        if day is not None:
            properties["date"] = str(day)
        if update_id is not None:
            properties["update_id"] = update_id
        self.session.add(Event(user_id=user_id, event_type=kind, properties=properties))
        await self.session.flush()
