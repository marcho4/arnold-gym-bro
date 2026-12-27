"""The shareable picture of a training day: its records, totals and a bold phrase."""

import asyncio
import logging
from dataclasses import asdict, dataclass
from datetime import date

from ..domain.records import DayTotals, Record, day_totals, find_records
from ..domain.workout import Entry
from .ports import HypeContext, HypeError, HypeWriter, UnitOfWorkFactory

log = logging.getLogger(__name__)

PHRASE_TIMEOUT = 15.0  # seconds; the user is waiting with a toast on the screen
SET_LIMIT = 12
WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")

# Used when the model is slow or fails, so the picture always comes.
RECORD_PHRASES = (
    "Рекорд взят. Железо в шоке",
    "Новый максимум. Гриф просит пощады",
    "Рекорд есть. Скромности — нет",
    "Железо сдалось первым",
    "Прошлый я — уже не конкурент",
    "Сильнее, чем вчера. Так и задумано",
)
PLAIN_PHRASES = (
    "Пришёл. Поднял. Ушёл красивым",
    "Диван сегодня скучал зря",
    "План выполнен. Мышцы в курсе",
    "Отговорки остались в раздевалке",
    "Ещё один кирпич в фундамент",
    "Тренировка засчитана. Без вариантов",
)


@dataclass(frozen=True)
class ShareCard:
    date: date
    today: date
    training_number: int
    totals: DayTotals
    records: tuple[Record, ...]
    phrase: str


def fallback_phrase(day: date, has_records: bool) -> str:
    phrases = RECORD_PHRASES if has_records else PLAIN_PHRASES
    return phrases[day.toordinal() % len(phrases)]


def _exercise(entry: Entry) -> dict:
    working = [item for item in entry.sets if not item.is_warmup]
    return {
        "exercise": entry.exercise.name,
        "sets": [
            {"kg": item.kg, "reps": item.reps, "load_kind": item.load.value}
            for item in working[:SET_LIMIT]
        ],
    }


class ShareService:
    def __init__(
        self, uow: UnitOfWorkFactory, writer: HypeWriter, timeout: float = PHRASE_TIMEOUT
    ):
        self.uow, self.writer, self.timeout = uow, writer, timeout

    async def card(self, user_id: int, day: date, today: date) -> ShareCard | None:
        """The picture of ``day``, or None when it has no working sets to show."""
        day = min(day, today)
        async with self.uow(read_only=True) as uow:
            entries = await uow.journal.day_entries(user_id, day)
            totals = day_totals(entries)
            if not totals.working_sets:
                return None
            earlier = {
                entry.exercise.id: await uow.journal.entries_of(user_id, entry.exercise.id)
                for entry in entries
            }
            _, number = await uow.journal.journal_span(user_id, day)
        records = tuple(find_records(entries, earlier))
        context = HypeContext(
            date=day,
            weekday=WEEKDAYS[day.weekday()],
            training_number=number,
            totals=asdict(totals),
            records=[asdict(record) for record in records],
            exercises=[_exercise(entry) for entry in entries if entry.sets],
        )
        return ShareCard(
            date=day,
            today=today,
            training_number=number,
            totals=totals,
            records=records,
            phrase=await self._phrase(context, bool(records)),
        )

    async def _phrase(self, context: HypeContext, has_records: bool) -> str:
        # The model call runs outside the read transaction above.
        try:
            return await asyncio.wait_for(self.writer.phrase(context), self.timeout)
        except (HypeError, TimeoutError) as error:
            log.info("hype_fallback error=%s", type(error).__name__)
            return fallback_phrase(context.date, has_records)
