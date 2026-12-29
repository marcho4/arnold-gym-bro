"""The progress heatmap: recent training days, brighter where exercises improved."""

from dataclasses import dataclass
from datetime import date, timedelta

from ..domain.progress import WINDOW_DAYS, DayProgress, daily_progress
from ..domain.workout import Entry
from .ports import HistoryQuery, UnitOfWorkFactory
from .tracing import span

WEEKS = 18
PAGE = 5000  # entries per query; a real journal fits into one


@dataclass(frozen=True)
class HeatmapCard:
    start: date                     # Monday of the first of WEEKS weeks
    today: date                     # falls into the last week
    days: tuple[DayProgress, ...]   # training days only, oldest first, never empty

    @property
    def progress_days(self) -> int:
        return sum(1 for day in self.days if day.progress)

    @property
    def improvements(self) -> int:
        return sum(len(day.progress) for day in self.days)


class HeatmapService:
    def __init__(self, uow: UnitOfWorkFactory):
        self.uow = uow

    async def card(self, user_id: int, today: date) -> HeatmapCard | None:
        """The heatmap ending today, or None when there were no trainings in it."""
        monday = today - timedelta(days=today.weekday())
        start = monday - timedelta(weeks=WEEKS - 1)
        entries = await self._entries(user_id, start - timedelta(days=WINDOW_DAYS), today)
        with span("heatmap.progress", entries=len(entries)):
            days = daily_progress(entries, start)
        return HeatmapCard(start, today, tuple(days)) if days else None

    async def _entries(self, user_id: int, start: date, end: date) -> list[Entry]:
        entries: list[Entry] = []
        async with self.uow(read_only=True) as uow:
            # Search returns the oldest entries first, so a bare limit would cut off the
            # latest trainings: read until a page comes back short.
            while True:
                query = HistoryQuery(start, end, offset=len(entries))
                page = await uow.journal.search(user_id, query, PAGE)
                entries += page
                if len(page) < PAGE:
                    return entries
