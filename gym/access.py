"""Whitelist of Telegram users. Admins come from ADMIN_IDS; friends live in PostgreSQL."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base, utcnow


class AllowedUser(Base):
    __tablename__ = "allowed_users"
    user_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    added_by: Mapped[int] = mapped_column(BigInteger)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Access:
    """Who may use the bot: admins from settings plus friends stored in PostgreSQL."""

    def __init__(self, sessions, admins: frozenset[int]):
        self.sessions = sessions
        self.admins = frozenset(admins)

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins

    async def is_allowed(self, user_id: int) -> bool:
        if self.is_admin(user_id):
            return True
        async with self.sessions() as session:
            return await session.get(AllowedUser, user_id) is not None

    async def allow(self, user_id: int, added_by: int) -> bool:
        """Add a friend. False if they were already on the list."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                pg_insert(AllowedUser)
                .values(user_id=user_id, added_by=added_by, created_at=utcnow())
                .on_conflict_do_nothing(index_elements=["user_id"])
            )
        return result.rowcount > 0

    async def deny(self, user_id: int) -> bool:
        """Remove a friend. False if they were not on the list."""
        async with self.sessions() as session, session.begin():
            result = await session.execute(delete(AllowedUser).where(AllowedUser.user_id == user_id))
        return result.rowcount > 0

    async def friends(self) -> list[int]:
        async with self.sessions() as session:
            return list(
                await session.scalars(select(AllowedUser.user_id).order_by(AllowedUser.created_at))
            )
