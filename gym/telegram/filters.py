"""Event filters shared by the routers."""

from aiogram.filters import Filter
from aiogram.types import CallbackQuery, Message

from ..access import Access


class PrivateChat(Filter):
    """Accept only one-to-one chats in which the sender is the chat itself."""

    async def __call__(self, event: Message | CallbackQuery) -> bool:
        if isinstance(event, CallbackQuery):
            # Telegram may attach an InaccessibleMessage (chat and id only). The
            # button data is still valid, and the reply goes to the same chat.
            message = event.message
            return bool(
                message
                and event.data
                and message.chat.type == "private"
                and message.chat.id == event.from_user.id
            )
        user = event.from_user
        return event.chat.type == "private" and user is not None and user.id == event.chat.id


class IsAdmin(Filter):
    def __init__(self, access: Access):
        self.access = access

    async def __call__(self, message: Message) -> bool:
        return message.from_user is not None and self.access.is_admin(message.from_user.id)
