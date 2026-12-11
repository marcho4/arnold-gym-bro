import logging

from aiogram import Router
from aiogram.types import ErrorEvent

from .base import HandlerGroup

log = logging.getLogger(__name__)


class ErrorHandlers(HandlerGroup):
    def register(self, router: Router) -> None:
        router.errors.register(self.on_error)

    async def on_error(self, event: ErrorEvent) -> bool:
        # Transport exceptions may contain URLs or the outgoing message, so log only the type.
        log.warning(
            "update_failed update_id=%d error=%s",
            event.update.update_id,
            type(event.exception).__name__,
        )
        return True
