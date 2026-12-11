"""Entry point: python -m gym.bot"""

import asyncio
import logging

from .config import Settings


async def main() -> None:
    # Imported here so tests can swap aiogram.Bot before the transport loads.
    from .telegram.app import BotApplication

    await BotApplication(Settings.load()).run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main())
