import logging

from aiogram import Bot
from aiogram.exceptions import TelegramAPIError
from aiogram.types import BotCommand, BotCommandScopeAllPrivateChats, BotCommandScopeChat

log = logging.getLogger(__name__)

USER_COMMANDS = [
    BotCommand(command="today", description="Тренировка за сегодня"),
    BotCommand(command="yesterday", description="Тренировка за вчера"),
    BotCommand(command="days", description="Тренировки по дням"),
    BotCommand(command="exercises", description="Мои упражнения и история"),
    BotCommand(command="hitmap", description="Карта прогресса"),
    BotCommand(command="program", description="Программа тренировок под цель"),
    BotCommand(command="profile", description="О себе: рост, вес, цель, заметки"),
    BotCommand(command="undo", description="Отменить последнее изменение"),
    BotCommand(command="cancel", description="Сбросить незаконченный ввод"),
    BotCommand(command="help", description="Что умеет бот и примеры фраз"),
]
ADMIN_COMMANDS = [
    *USER_COMMANDS,
    BotCommand(command="users", description="Кто имеет доступ"),
    BotCommand(command="allow", description="Открыть доступ: /allow <ID>"),
    BotCommand(command="deny", description="Закрыть доступ: /deny <ID>"),
]


async def publish_commands(bot: Bot, admins: frozenset[int]) -> None:
    """A failure here must never stop the bot from answering."""
    try:
        await bot.set_my_commands(USER_COMMANDS, scope=BotCommandScopeAllPrivateChats())
    except TelegramAPIError as error:
        log.warning("set_commands_failed error=%s", type(error).__name__)
    for admin in sorted(admins):
        try:
            await bot.set_my_commands(ADMIN_COMMANDS, scope=BotCommandScopeChat(chat_id=admin))
        except TelegramAPIError as error:
            # An admin who never opened the chat has no chat scope yet.
            log.info("set_admin_commands_failed error=%s", type(error).__name__)
