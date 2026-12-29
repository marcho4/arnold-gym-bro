import asyncio

from .application.tracing import configure_logging
from .config import Settings


async def main() -> None:
    # aiogram.Bot is looked up at call time so the smoke test can swap the transport.
    import aiogram

    from .app import run

    await run(Settings.load(), aiogram.Bot)


if __name__ == "__main__":
    configure_logging()
    asyncio.run(main())
