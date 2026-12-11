"""Rendering dialog results as Telegram messages."""

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup, MaybeInaccessibleMessage

from .protocols import Result


class ResultSender:
    """Sends a dialog result, splitting long text and attaching buttons to the last part."""

    # Leave room for non-BMP characters below Telegram's 4096 limit.
    MAX_LENGTH = 2000

    async def send(self, target: MaybeInaccessibleMessage, result: Result) -> None:
        if "messages" in result:
            for reply in result["messages"]:
                await self.send(target, reply)
            return
        *head, tail = self._split(result["text"])
        for part in head:
            await target.answer(part)
        await target.answer(tail, reply_markup=self._keyboard(result["buttons"]))

    def _split(self, text: str) -> list[str]:
        # A note may end in newlines. Without trimming, the split can leave an
        # empty final message, which Telegram rejects before attaching the buttons.
        text = text.rstrip()
        parts = []
        while len(text) > self.MAX_LENGTH:
            # Keep set rows together when possible.
            split = text.rfind("\n", 0, self.MAX_LENGTH)
            split = split if split > 0 else self.MAX_LENGTH
            parts.append(text[:split])
            text = text[split:].lstrip("\n")
        return [*parts, text]

    @staticmethod
    def _keyboard(rows: list[list[dict]]) -> InlineKeyboardMarkup | None:
        if not rows:
            return None
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text=item["text"], callback_data=item["data"]) for item in row]
                for row in rows
            ]
        )
