import asyncio
import logging
from contextlib import suppress
from datetime import date, datetime
from zoneinfo import ZoneInfo

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, Message

from ...application.access import AccessService
from ...application.program import GOAL_SAVED, ProgramService
from ...application.tracing import start_trace
from ...application.views import (
    GenerateProgram,
    Outcome,
    PickProgram,
    ProgramAction,
    ShowProgram,
)
from . import status
from .callbacks import decode_program
from .messenger import Messenger, safe_error

log = logging.getLogger(__name__)


class ProgramHandlers:
    """/program and its buttons. Generation runs in the background: it takes minutes,
    and updates are handled one at a time, so waiting here would stall every chat."""

    def __init__(
        self,
        programs: ProgramService,
        access: AccessService,
        messenger: Messenger,
        zone: ZoneInfo,
        clock,
    ):
        self.programs, self.access, self.messenger = programs, access, messenger
        self.zone, self.clock = zone, clock
        self.tasks: set[asyncio.Task] = set()

    def register(self, router: Router) -> None:
        router.message.register(self.on_command, Command("program", ignore_case=True))
        router.callback_query.register(self.on_button, F.data.startswith("p:"))

    def _now(self) -> datetime:
        return self.clock().astimezone(self.zone)

    async def on_command(self, message: Message, bot: Bot, command: CommandObject) -> None:
        user_id = message.from_user.id
        goal = (command.args or "").strip()
        async with status.working(bot, message, typing=False):
            refused = await self.programs.set_goal(user_id, goal) if goal else None
            saved = bool(goal) and refused is None
            view = await self.programs.overview(
                user_id, self._now(), unlimited=self.access.is_admin(user_id),
                picking=saved, notice=GOAL_SAVED if saved else refused,
            )
        await self.messenger.show(bot, message.chat.id, user_id, Outcome((view,)))
        await status.finish(bot, message, saved=saved)

    async def on_button(self, query: CallbackQuery, bot: Bot) -> None:
        with suppress(TelegramAPIError):
            await query.answer()
        user_id, chat_id = query.from_user.id, query.message.chat.id
        outcome, program_id = await self._act(user_id, decode_program(query.data))
        await self.messenger.show(bot, chat_id, user_id, outcome, edit=query.message.message_id)
        if program_id is not None:
            self._spawn(self._finish(bot, chat_id, user_id, program_id, self._now().date()))

    async def _act(self, user_id: int, action: ProgramAction) -> tuple[Outcome, int | None]:
        now, unlimited = self._now(), self.access.is_admin(user_id)
        if isinstance(action, ShowProgram):
            return await self.programs.show(user_id, now, unlimited=unlimited), None
        if isinstance(action, GenerateProgram):
            started = await self.programs.start(
                user_id, action.days_per_week, now, unlimited=unlimited
            )
            return Outcome((started.view,)), started.program_id
        view = await self.programs.overview(
            user_id, now, unlimited=unlimited, picking=isinstance(action, PickProgram)
        )
        return Outcome((view,)), None

    def _spawn(self, work) -> None:
        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def _finish(
        self, bot: Bot, chat_id: int, user_id: int, program_id: int, today: date
    ) -> None:
        # Outlives the update that asked for it, so it gets a linked trace of its own.
        with start_trace("program", program_id=program_id):
            try:
                outcome = await self.programs.run(user_id, program_id, today)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # the task has no caller to report to
                log.warning("program_task_failed %s", safe_error(error))
                return
            try:
                await self.messenger.show(bot, chat_id, user_id, outcome)
            except asyncio.CancelledError:
                raise
            except TelegramAPIError as error:
                log.info("program_send_failed %s", safe_error(error))
            except Exception as error:  # the task has no caller to report to
                log.warning("program_send_failed %s", safe_error(error))

    async def shutdown(self) -> None:
        """Cancel running background generations and wait for them to finish."""
        for task in list(self.tasks):
            task.cancel()
        if self.tasks:
            await asyncio.gather(*list(self.tasks), return_exceptions=True)

    async def wait(self) -> None:
        """Let running generations finish (for tests)."""
        while self.tasks:
            await asyncio.gather(*list(self.tasks))
