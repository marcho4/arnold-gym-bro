import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from ..domain.health import mentions_health
from ..domain.metrics import summarize_workouts
from ..domain.profile import FIELDS, ProfilePatch, facts
from .ports import (
    Program,
    ProgramContext,
    ProgramError,
    ProgramWriter,
    UnitOfWork,
    UnitOfWorkFactory,
)
from .profile import ProfileService
from .tracing import span
from .views import HEALTH_BLOCKED, MessageView, Outcome, ProgramView

log = logging.getLogger(__name__)

PERIOD = timedelta(days=30)             # one ready program per period, admins excepted
PENDING_TIMEOUT = timedelta(minutes=30)  # a generation older than this has died
WRITE_TIMEOUT = 20 * 60                  # seconds for the whole model call
MIN_JOURNAL_DAYS = 21                    # below either of these the program is a guess
MIN_TRAINING_DAYS = 6
HISTORY_LIMIT = 300
DETAIL_DAYS = 120
DETAIL_LIMIT = 150
SET_LIMIT = 12
NOTE_LIMIT = 200
PREVIOUS_LIMIT = 8000
MAX_GOAL = FIELDS["goal"].limit
DAY_CHOICES = (2, 3, 4, 5, 6)

NO_PROGRAM = "Сохранённой программы пока нет."
ALREADY = "Программа уже составляется — пришлю, как только будет готова."
STARTED = (
    "Составляю программу. Это займёт несколько минут — пришлю отдельным сообщением. "
    "Пока можно записывать тренировки как обычно."
)
NO_GOAL = "Сначала укажите цель: /program и цель, например «/program набрать мышечную массу»."
FAILED = (
    "Не получилось составить программу. Попытка не списана — попробуйте ещё раз: /program"
)
GOAL_SAVED = "Цель сохранена."


def little_data(first_day: date | None, training_days: int, today: date) -> str | None:
    """Why a program made now would be a guess, or None when the journal is rich enough."""
    journal_days = (today - first_day).days + 1 if first_day else 0
    if journal_days >= MIN_JOURNAL_DAYS and training_days >= MIN_TRAINING_DAYS:
        return None
    return (
        "Программа получится точнее, если сначала 2–3 недели вести дневник: тренер увидит "
        f"ваши рабочие веса, объём и прогресс. Сейчас записано тренировок: {training_days}. "
        "Новую программу можно составить только раз в 30 дней."
    )


def _clip(text: str | None, limit: int) -> str | None:
    return text if text is None or len(text) <= limit else text[: limit - 1] + "…"


@dataclass(frozen=True)
class Started:
    view: ProgramView
    program_id: int | None = None  # set when a generation was started


class ProgramService:
    """A training program for the user's goal, generated at most once in 30 days."""

    def __init__(self, uow: UnitOfWorkFactory, writer: ProgramWriter):
        self.uow, self.writer = uow, writer
        self.profile = ProfileService()

    async def recover(self) -> None:
        """Generations cut off by a restart failed; their attempt is not spent."""
        async with self.uow() as uow:
            await uow.programs.fail_pending()

    async def overview(
        self,
        user_id: int,
        now: datetime,
        *,
        unlimited: bool,
        picking: bool = False,
        notice: str | None = None,
    ) -> ProgramView:
        today = now.date()
        async with self.uow(read_only=True) as uow:
            goal = (await uow.coach.get(user_id)).profile.get("goal") or None
            ready = await uow.programs.latest(user_id, "ready")
            latest = await uow.programs.latest(user_id)
            generating = bool(latest and self._running(latest, now))
            available_on = None
            if ready and not unlimited and ready.created_at + PERIOD > now:
                available_on = (ready.created_at + PERIOD).astimezone(now.tzinfo).date()
            warning = None
            if available_on is None and not generating:
                first_day, training_days = await uow.journal.journal_span(user_id, today)
                warning = little_data(first_day, training_days, today)
        return ProgramView(
            today=today,
            goal=goal,
            program_id=ready.id if ready else None,
            program_date=ready.created_at.astimezone(now.tzinfo).date() if ready else None,
            available_on=available_on,
            generating=generating,
            picking=picking and goal is not None and available_on is None and not generating,
            warning=warning,
            notice=notice,
        )

    async def set_goal(self, user_id: int, goal: str) -> str | None:
        """Save the goal; returns why it was refused, if it was."""
        if mentions_health(goal):
            return HEALTH_BLOCKED
        async with self.uow() as uow:
            await uow.lock_user(user_id)
            patch = ProfilePatch(set={"goal": goal.strip()[:MAX_GOAL]})
            # The goal carries no date, so the exact local day does not matter here.
            await self.profile.apply(uow, user_id, patch, datetime.now(timezone.utc).date())
        return None

    async def show(self, user_id: int, now: datetime, *, unlimited: bool) -> Outcome:
        async with self.uow(read_only=True) as uow:
            ready = await uow.programs.latest(user_id, "ready")
        if ready is None or not ready.text:
            return Outcome((await self.overview(user_id, now, unlimited=unlimited,
                                                notice=NO_PROGRAM),))
        made = ready.created_at.astimezone(now.tzinfo).date()
        head = f"🗓 Программа от {made:%d.%m.%Y}\nЦель: {ready.goal}"
        return Outcome((MessageView(f"{head}\n\n{ready.text}"),))

    async def start(
        self, user_id: int, days_per_week: int | None, now: datetime, *, unlimited: bool
    ) -> Started:
        """Reserve a generation. The model is called later by ``run``, outside any update."""
        if days_per_week is not None and days_per_week not in DAY_CHOICES:
            days_per_week = None
        async with self.uow() as uow:
            await uow.lock_user(user_id)
            goal = (await uow.coach.get(user_id)).profile.get("goal")
            latest = await uow.programs.latest(user_id)
            ready = await uow.programs.latest(user_id, "ready")
            notice, program_id = None, None
            if not goal:
                notice = NO_GOAL
            elif latest and self._running(latest, now):
                notice = ALREADY
            elif ready and not unlimited and ready.created_at + PERIOD > now:
                notice = None  # the view tells when the next one is possible
            else:
                if latest and latest.status == "pending":
                    await uow.programs.finish(latest.id, "failed", None)
                program = await uow.programs.create(
                    user_id, str(goal), days_per_week, self.writer.model, now
                )
                program_id = program.id
                await self._event(uow, user_id, "program_requested", now.date(),
                                  program_id=program.id, days_per_week=days_per_week)
        view = await self.overview(
            user_id, now, unlimited=unlimited, notice=STARTED if program_id else notice
        )
        return Started(view, program_id)

    async def run(self, user_id: int, program_id: int, today: date) -> Outcome:
        """Write the reserved program and store it; a failure releases the attempt."""
        try:
            with span("program.context"):
                context = await self._context(user_id, program_id, today)
            with span("program.write"):
                text = await asyncio.wait_for(self.writer.write(context), WRITE_TIMEOUT)
        except asyncio.CancelledError:
            log.info("program_cancelled program_id=%d", program_id)
            try:
                async with self.uow() as uow:
                    if await uow.programs.finish(program_id, "failed", None):
                        await self._event(
                            uow, user_id, "program_failed", today, program_id=program_id
                        )
            except Exception:
                log.exception("program_cancel_cleanup_failed program_id=%d", program_id)
            raise
        except Exception as error:
            if isinstance(error, (ProgramError, TimeoutError, LookupError)):
                log.info("program_failed program_id=%d error=%s", program_id, type(error).__name__)
            else:
                log.exception("program_failed program_id=%d", program_id)
            async with self.uow() as uow:
                if await uow.programs.finish(program_id, "failed", None):
                    await self._event(uow, user_id, "program_failed", today, program_id=program_id)
            return Outcome((MessageView(FAILED),))
        async with self.uow() as uow:
            saved = await uow.programs.finish(program_id, "ready", text)
            if saved:
                await self._event(uow, user_id, "program_generated", today, program_id=program_id)
        if not saved:
            return Outcome(())
        return Outcome((MessageView(
            f"🗓 Программа готова и сохранена. Открыть её снова: /program\n\n{text}"
        ),))

    async def _context(self, user_id: int, program_id: int, today: date) -> ProgramContext:
        async with self.uow(read_only=True) as uow:
            program = await uow.programs.get(user_id, program_id)
            if program is None or program.status != "pending":
                raise LookupError("no pending program")
            profile = (await uow.coach.get(user_id)).profile
            previous = await uow.programs.latest(user_id, "ready")
            entries = await uow.journal.history(user_id, limit=HISTORY_LIMIT, until=today)
        since = today - timedelta(days=DETAIL_DAYS - 1)
        recent = [entry for entry in entries if entry.date >= since][:DETAIL_LIMIT]
        workouts: list[dict[str, Any]] = []
        for entry in reversed(recent):  # oldest first reads like a diary
            records = [item.record(n) for n, item in enumerate(entry.sets, 1)]
            workouts.append({
                "date": entry.date.isoformat(),
                "exercise": entry.exercise.name,
                "sets": [
                    {key: value for key, value in dict(
                        record, note=_clip(record["note"], NOTE_LIMIT)
                    ).items() if value is not None}
                    for record in records[:SET_LIMIT]
                ],
                "total_sets": len(records),
                "session_note": _clip(entry.session_note, NOTE_LIMIT),
                "plan": _clip(entry.plan, NOTE_LIMIT),
            })
        return ProgramContext(
            today=today,
            goal=program.goal,
            days_per_week=program.days_per_week,
            # Everything /profile shows; the goal is the one the program was requested for.
            profile={k: v for k, v in facts(profile, today).items() if k != "goal"},
            metrics=summarize_workouts(entries, today),
            workouts=workouts,
            workouts_scope={
                "period_from": since.isoformat(),
                "through": today.isoformat(),
                "records_in_period": len([e for e in entries if e.date >= since]),
                "records_included": len(workouts),
                "sets_per_record_limit": SET_LIMIT,
                "metrics_records": len(entries),
            },
            previous_program=_clip(previous.text, PREVIOUS_LIMIT) if previous else None,
        )

    @staticmethod
    def _running(program: Program, now: datetime) -> bool:
        return program.status == "pending" and program.created_at + PENDING_TIMEOUT > now

    @staticmethod
    async def _event(uow: UnitOfWork, user_id: int, kind: str, today: date, **properties):
        await uow.events.add(user_id, kind, {
            "training_date": today.isoformat(),
            "message_date": today.isoformat(),
            "date": today.isoformat(),
            **properties,
        })
