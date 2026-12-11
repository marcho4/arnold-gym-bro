"""Whitelist management commands: /allow, /deny, /users."""

from aiogram import Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from ...access import Access
from ..filters import IsAdmin
from .base import HandlerGroup

COMMANDS = ("allow", "deny", "users")


class AdminHandlers(HandlerGroup):
    def __init__(self, access: Access):
        self.access = access
        super().__init__()

    def register(self, router: Router) -> None:
        admin = IsAdmin(self.access)
        router.message.register(self.users, Command("users", ignore_case=True), admin)
        router.message.register(self.allow, Command("allow", ignore_case=True), admin)
        router.message.register(self.deny, Command("deny", ignore_case=True), admin)
        router.message.register(self.not_admin, Command(*COMMANDS, ignore_case=True))

    async def allow(self, message: Message, command: CommandObject) -> None:
        target = await self._target(message, command)
        if target is None:
            return
        if self.access.is_admin(target):
            reply = f"{target} — администратор, доступ уже есть."
        elif await self.access.allow(target, added_by=message.from_user.id):
            reply = f"Готово: {target} может пользоваться ботом."
        else:
            reply = f"У {target} уже есть доступ."
        await message.answer(reply)

    async def deny(self, message: Message, command: CommandObject) -> None:
        target = await self._target(message, command)
        if target is None:
            return
        if self.access.is_admin(target):
            reply = f"{target} — администратор. Уберите его из ADMIN_IDS в .env."
        elif await self.access.deny(target):
            reply = f"Доступ для {target} закрыт. Записи дневника сохранены."
        else:
            reply = f"{target} не было в списке."
        await message.answer(reply)

    async def users(self, message: Message) -> None:
        friends = await self.access.friends()
        lines = ["Администраторы:", *(f"• {a}" for a in sorted(self.access.admins))]
        lines.append("Друзья:" if friends else "Друзей пока нет. Добавьте: /allow <Telegram ID>")
        lines += [f"• {friend}" for friend in friends]
        await message.answer("\n".join(lines))

    async def not_admin(self, message: Message) -> None:
        await message.answer("Эта команда доступна только администратору.")

    @staticmethod
    async def _target(message: Message, command: CommandObject) -> int | None:
        """Parse the single Telegram ID argument, or explain the usage and return None."""
        args = (command.args or "").split()
        name = "/" + command.command.lower()
        if len(args) != 1 or not args[0].lstrip("-").isdigit():
            await message.answer(f"Использование: {name} <Telegram ID>, например {name} 123456789")
            return None
        target = int(args[0])
        if target <= 0:
            await message.answer("Telegram ID пользователя — положительное число.")
            return None
        return target
