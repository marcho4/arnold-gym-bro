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


ADMIN_COMMANDS = {"/allow", "/deny", "/users"}

DENIED = (
    "Это закрытый бот. Ваш Telegram ID: {id}\n"
    "Отправьте его администратору, чтобы получить доступ."
)


class Access:
    def __init__(self, sessions, admins: frozenset[int]):
        self.sessions = sessions
        self.admins = frozenset(admins)

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins

    async def is_allowed(self, user_id: int) -> bool:
        if user_id in self.admins:
            return True
        async with self.sessions() as session:
            return await session.get(AllowedUser, user_id) is not None

    async def handle_command(self, admin: int, text: str) -> str | None:
        """Return a reply for an admin command, or None if the text is not one."""
        parts = text.split()
        if not parts:
            return None
        name = parts[0].split("@", 1)[0].lower()
        if name not in ADMIN_COMMANDS:
            return None
        if not self.is_admin(admin):
            return "Эта команда доступна только администратору."
        if name == "/users":
            return await self._list()
        if len(parts) != 2 or not parts[1].lstrip("-").isdigit():
            return f"Использование: {name} <Telegram ID>, например {name} 123456789"
        target = int(parts[1])
        if target <= 0:
            return "Telegram ID пользователя — положительное число."
        if name == "/allow":
            return await self._allow(admin, target)
        return await self._deny(target)

    async def _allow(self, admin: int, target: int) -> str:
        if target in self.admins:
            return f"{target} — администратор, доступ уже есть."
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                pg_insert(AllowedUser)
                .values(user_id=target, added_by=admin, created_at=utcnow())
                .on_conflict_do_nothing(index_elements=["user_id"])
            )
        if result.rowcount == 0:
            return f"У {target} уже есть доступ."
        return f"Готово: {target} может пользоваться ботом."

    async def _deny(self, target: int) -> str:
        if target in self.admins:
            return f"{target} — администратор. Уберите его из ADMIN_IDS в .env."
        async with self.sessions() as session, session.begin():
            result = await session.execute(
                delete(AllowedUser).where(AllowedUser.user_id == target)
            )
        if result.rowcount == 0:
            return f"{target} не было в списке."
        return f"Доступ для {target} закрыт. Записи дневника сохранены."

    async def _list(self) -> str:
        async with self.sessions() as session:
            rows = list(
                await session.scalars(select(AllowedUser).order_by(AllowedUser.created_at))
            )
        lines = ["Администраторы:", *(f"• {a}" for a in sorted(self.admins))]
        lines.append("Друзья:" if rows else "Друзей пока нет. Добавьте: /allow <Telegram ID>")
        lines += [f"• {row.user_id}" for row in rows]
        return "\n".join(lines)
