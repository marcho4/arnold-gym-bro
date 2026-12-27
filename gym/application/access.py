from collections.abc import Callable
import time

from .ports import UnitOfWorkFactory

DEFAULT_TTL_SECONDS = 30.0
MAX_CACHE_ENTRIES = 4096


class AccessService:
    def __init__(
        self,
        uow: UnitOfWorkFactory,
        admins: frozenset[int],
        *,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_cache_entries: int = MAX_CACHE_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.uow = uow
        self.admins = frozenset(admins)
        self._ttl = max(0.0, float(ttl_seconds))
        self._max_entries = max(1, int(max_cache_entries))
        self._clock = clock
        self._cache: dict[int, tuple[bool, float]] = {}

    def is_admin(self, user_id: int) -> bool:
        return user_id in self.admins

    async def is_allowed(self, user_id: int) -> bool:
        if self.is_admin(user_id):
            return True
        now = self._clock()
        if self._ttl > 0:
            cached = self._cache.get(user_id)
            if cached is not None:
                allowed, expires_at = cached
                if now < expires_at:
                    return allowed
                self._cache.pop(user_id, None)
        async with self.uow(read_only=True) as uow:
            allowed = await uow.access.contains(user_id)
        if self._ttl > 0:
            self._remember(user_id, allowed, self._clock())
        return allowed

    async def allow(self, user_id: int, added_by: int) -> bool:
        """Add a friend. False if they were already on the list."""
        async with self.uow() as uow:
            added = await uow.access.add(user_id, added_by)
        self._cache.pop(user_id, None)
        return added

    async def deny(self, user_id: int) -> bool:
        """Remove a friend. False if they were not on the list. Their journal stays."""
        async with self.uow() as uow:
            removed = await uow.access.remove(user_id)
        self._cache.pop(user_id, None)
        return removed

    async def friends(self) -> list[int]:
        async with self.uow(read_only=True) as uow:
            return await uow.access.all()

    def _remember(self, user_id: int, allowed: bool, now: float) -> None:
        if user_id not in self._cache and len(self._cache) >= self._max_entries:
            expired = [uid for uid, (_, exp) in self._cache.items() if now >= exp]
            for uid in expired:
                self._cache.pop(uid, None)
            if len(self._cache) >= self._max_entries:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest, None)
        self._cache[user_id] = (allowed, now + self._ttl)
