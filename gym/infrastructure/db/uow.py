from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ...application.tracing import span
from .repositories import (
    SqlAccessRepository,
    SqlChatStateRepository,
    SqlCoachMemoryRepository,
    SqlEventLog,
    SqlJournalRepository,
    SqlProgramRepository,
    SqlUpdateLog,
)
from .tables import UserRow, utcnow

READ_TIMEOUT = "3s"


class SqlUnitOfWork:
    """Commits on a clean exit and rolls back on an error.

    A read-only unit runs as ``READ ONLY`` with a statement timeout, so a read path
    can never write and a slow query cannot hold a request forever.
    """

    def __init__(self, sessions: async_sessionmaker[AsyncSession], read_only: bool = False):
        self.sessions, self.read_only = sessions, read_only

    async def __aenter__(self) -> "SqlUnitOfWork":
        self._span = span("db.tx", mode="ro" if self.read_only else "rw")
        self._span.__enter__()
        self.session = self.sessions()
        try:
            if self.read_only:
                await self.session.execute(text("SET TRANSACTION READ ONLY"))
                await self.session.execute(text(f"SET LOCAL statement_timeout = '{READ_TIMEOUT}'"))
        except BaseException as error:
            try:
                await self.session.close()
            finally:
                self._span.__exit__(type(error), error, error.__traceback__)
            raise
        self.journal = SqlJournalRepository(self.session)
        self.chat = SqlChatStateRepository(self.session)
        self.coach = SqlCoachMemoryRepository(self.session)
        self.events = SqlEventLog(self.session)
        self.updates = SqlUpdateLog(self.session)
        self.access = SqlAccessRepository(self.session)
        self.programs = SqlProgramRepository(self.session)
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        try:
            if exc_type is None:
                with span("db.commit"):
                    await self.session.commit()
            else:
                await self.session.rollback()
        finally:
            try:
                await self.session.close()
            finally:
                self._span.__exit__(exc_type, exc, traceback)

    async def lock_user(self, user_id: int) -> None:
        """The owner row lock orders all writes of a user, even to rows not yet created."""
        with span("db.lock_user"):
            await self.session.execute(
                pg_insert(UserRow)
                .values(id=user_id, created_at=utcnow())
                .on_conflict_do_nothing(index_elements=["id"])
            )
            await self.session.execute(
                select(UserRow.id).where(UserRow.id == user_id).with_for_update()
            )

    @asynccontextmanager
    async def savepoint(self) -> AsyncGenerator[None, None]:
        async with self.session.begin_nested():
            yield


class SqlUnitOfWorkFactory:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]):
        self.sessions = sessions

    def __call__(self, *, read_only: bool = False) -> SqlUnitOfWork:
        return SqlUnitOfWork(self.sessions, read_only)
