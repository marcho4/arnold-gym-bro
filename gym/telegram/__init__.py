"""Telegram transport: aiogram routers, filters and middleware over the dialog services."""

from .dispatcher import build_dispatcher

__all__ = ["build_dispatcher"]
