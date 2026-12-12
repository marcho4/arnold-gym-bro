"""Who may use the bot: admins from settings plus friends stored in the database."""

from __future__ import annotations

from .ports import UnitOfWorkFactory


class AccessService:
    def __init__(self, uow: UnitOfWorkFactory, admins: frozenset[int]):
        self.uow = uow
        self.admins = frozenset(admins)

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins

    async def is_allowed(self, user_id: int) -> bool:
        if self.is_admin(user_id):
            return True
        async with self.uow(read_only=True) as uow:
            return await uow.access.contains(user_id)

    async def allow(self, user_id: int, added_by: int) -> bool:
        """Add a friend. False if they were already on the list."""
        async with self.uow() as uow:
            return await uow.access.add(user_id, added_by)

    async def deny(self, user_id: int) -> bool:
        """Remove a friend. False if they were not on the list. Their journal stays."""
        async with self.uow() as uow:
            return await uow.access.remove(user_id)

    async def friends(self) -> list[int]:
        async with self.uow(read_only=True) as uow:
            return await uow.access.all()
