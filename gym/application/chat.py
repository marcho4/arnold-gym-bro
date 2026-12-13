import logging
import secrets
import time
from dataclasses import replace
from datetime import date
from typing import Any

from ..domain.errors import DomainError
from ..domain.workout import Entry, Operation as Op
from .coach import CoachService
from .commands import Action, EntryBrief, Interpretation, InterpretContext, Operation, PendingBrief
from .dispatch import IntentDispatcher, MessageTask, build_default_dispatcher
from .journal import Change, JournalService, NeedExercise, NeedFocus, ShownDay
from .ports import (
    CoachError,
    Interpreter,
    InterpreterError,
    MessageClassifier,
    RouterError,
    UnitOfWork,
    UnitOfWorkFactory,
)
from .routing import Certainty, Classification, MessageIntent, RouteContext
from .state import ChatState, Focus, Pending
from .views import (
    CancelPending,
    CardView,
    ChooseOption,
    DayItem,
    DaysView,
    EntryView,
    ExerciseItem,
    ExercisesView,
    HelpView,
    HistoryView,
    ListDays,
    ListExercises,
    MessageView,
    OpenDay,
    OpenExercise,
    OpenHistory,
    Outcome,
    QuestionView,
    Refresh,
    RepeatLast,
    Undo,
    UserAction,
    View,
)

log = logging.getLogger(__name__)

EXERCISES_PAGE = 8
HISTORY_PAGE = 5
DAYS_PAGE = 7
RECENT_DAYS = 10
MAX_OPTIONS = 6
MAX_PENDING_MESSAGES = 5
MAX_EXERCISE_NAMES = 300
COACH_REPLY_CONTEXT = 800
CANCEL_WORDS = frozenset({"отмена", "отменить", "стоп", "нет", "не надо", "забудь"})

NOT_UNDERSTOOD = (
    "Не понял, что записать. Например: «жим лёжа 60 на 12, 70 на 10». "
    "Вопрос тренеру можно задать обычным текстом."
)
FAILED = "Не получилось разобрать сообщение. Повторите, пожалуйста."
COACH_FAILED = "Тренер сейчас не отвечает. Повторите вопрос чуть позже."
STALE_BUTTON = "Эта кнопка устарела. Вот актуальная карточка."
STALE_QUESTION = "Этот вопрос уже неактуален."

EVENT_OF = {
    Op.APPEND: "entry_saved",
    Op.REPEAT: "entry_saved",
    Op.EDIT: "entry_corrected",
    Op.DELETE: "entry_deleted",
    Op.UNDO: "entry_undone",
}


def _normal(text: str) -> str:
    return " ".join(text.casefold().strip(" .!?…").split())


def _brief(entry: Entry | None) -> EntryBrief | None:
    if entry is None:
        return None
    return EntryBrief(
        exercise=entry.exercise.name,
        date=entry.date,
        sets=tuple(entry.sets),
        session_note=entry.session_note,
        plan=entry.plan,
    )


class _Replayed(Exception):
    """Another delivery of the same update already finished."""


class ChatService:
    def __init__(
        self,
        uow: UnitOfWorkFactory,
        interpreter: Interpreter,
        journal: JournalService,
        coach: CoachService,
        classifier: MessageClassifier,
        dispatcher: IntentDispatcher | None = None,
    ):
        self.uow, self.interpreter, self.journal, self.coach = uow, interpreter, journal, coach
        self.classifier = classifier
        self.dispatcher = dispatcher or build_default_dispatcher(self)

    # Entry points used by the transport.

    async def help(self) -> Outcome:
        return Outcome((HelpView(),))

    async def _replay(
        self, update_id: int, user_id: int, today: date
    ) -> tuple[Outcome, dict[str, Any]] | None:
        async with self.uow(read_only=True) as uow:
            saved = await uow.updates.get(update_id, user_id)
            if saved is None:
                return None
            views: list[View] = []
            if saved.get("failure"):
                views.append(MessageView(saved["failure"], live=True))
            elif saved.get("day"):
                day = date.fromisoformat(saved["day"])
                views.append(await self._card(uow, user_id, today, None, day=day))
            elif saved.get("journal", True):
                state = (await uow.chat.get(user_id)).for_day(today)
                views.append(await self._card(uow, user_id, today, state.focus))
            if saved.get("coach"):
                views.append(MessageView(saved["coach"]))
        return Outcome(tuple(views)), saved

    async def replay(self, update_id: int, user_id: int, today: date) -> Outcome | None:
        """The answer to an update that was already handled, rebuilt from current data."""
        replayed = await self._replay(update_id, user_id, today)
        return replayed[0] if replayed is not None else None

    async def handle_text(
        self,
        update_id: int,
        user_id: int,
        text: str,
        today: date,
        *,
        source: str = "text",
        transcript: str | None = None,
    ) -> Outcome:
        text = text.strip()
        replayed = await self._replay(update_id, user_id, today)
        if replayed is not None:
            outcome, saved = replayed
            if saved.get("coach_pending") and not saved.get("coach"):
                coach_view = await self._coach(
                    update_id, user_id, text, today, source,
                    journal_done=bool(saved.get("journal", True)),
                )
                return Outcome((*outcome.views, coach_view))
            return outcome
        async with self.uow(read_only=True) as uow:
            state = (await uow.chat.get(user_id)).for_day(today)
            cancel = state.pending is not None and _normal(text) in CANCEL_WORDS
            route_ctx = RouteContext(
                has_pending_question=state.pending is not None,
                pending_question=state.pending.question if state.pending else None,
                coach_spoke_last=state.coach_spoke_last,
            )
        if cancel:
            return await self.handle_action(
                update_id, user_id, CancelPending(), today, source=source
            )
        t_jev = time.perf_counter()
        try:
            classification = await self.classifier.classify(text, route_ctx)
            jev_ms = round((time.perf_counter() - t_jev) * 1000)
            log.info(
                "classified update_id=%d source=%s intent=%s actionable=%s certainty=%s conf=%.2f jev_ms=%d",
                update_id, source, classification.intent.value,
                classification.actionable.value, classification.certainty.value,
                classification.confidence, jev_ms,
            )
        except RouterError as error:
            jev_ms = round((time.perf_counter() - t_jev) * 1000)
            log.info(
                "classify_failed update_id=%d source=%s error=%s jev_ms=%d",
                update_id, source, type(error).__name__, jev_ms,
            )
            classification = Classification(MessageIntent.UNCLEAR, Certainty.LOW, 0.0)
        task = MessageTask(
            update_id=update_id,
            user_id=user_id,
            text=text,
            today=today,
            source=source,
            transcript=transcript,
        )
        return await self.dispatcher.dispatch(task, classification)

    # TaskExecutor implementation used by IntentDispatcher strategies.

    async def run_action(self, task: MessageTask, action: UserAction) -> Outcome:
        return await self.handle_action(
            task.update_id, task.user_id, action, task.today, source=task.source
        )

    async def run_coach(self, task: MessageTask, intent: MessageIntent) -> Outcome:
        return await self._execute(
            task.update_id, task.user_id, task.today, task.text,
            Interpretation(coach=True), task.source, task.transcript,
        )

    async def run_journal(self, task: MessageTask, intent: MessageIntent) -> Outcome:
        return await self._interpret_and_execute(task)

    async def run_fallback(self, task: MessageTask) -> Outcome:
        return await self._interpret_and_execute(task)

    async def _interpret_and_execute(self, task: MessageTask) -> Outcome:
        async with self.uow(read_only=True) as uow:
            state = (await uow.chat.get(task.user_id)).for_day(task.today)
            context = await self._context(uow, task.user_id, state, task.today)
        try:
            understood = await self.interpreter.interpret(task.text, context)
        except InterpreterError as error:
            log.info("interpret_failed update_id=%d error=%s", task.update_id, type(error).__name__)
            return await self.fail(task.update_id, task.user_id, task.today, FAILED, task.source)
        return await self._execute(
            task.update_id, task.user_id, task.today, task.text,
            understood, task.source, task.transcript,
        )

    async def handle_action(
        self, update_id: int, user_id: int, action: UserAction, today: date, *, source="button"
    ) -> Outcome:
        if isinstance(action, (ListExercises, ListDays, OpenDay)):
            async with self.uow(read_only=True) as uow:
                has_pending = (await uow.chat.get(user_id)).pending is not None
                if isinstance(action, ListExercises):
                    view: View = await self._exercises(uow, user_id, today, action.offset)
                elif isinstance(action, ListDays):
                    view = await self._days(uow, user_id, today, action.offset)
                else:
                    day = min(action.date or today, today)
                    view = await self._card(uow, user_id, today, None, day=day)
            if has_pending:
                async with self.uow() as uow:
                    await uow.lock_user(user_id)
                    state = await uow.chat.get(user_id)
                    if state.pending is not None:
                        state.pending = None
                        await uow.chat.save(user_id, state)
            return Outcome((view,))
        if isinstance(action, Refresh):
            async with self.uow(read_only=True) as uow:
                state = (await uow.chat.get(user_id)).for_day(today)
                card = await self._card(uow, user_id, today, state.focus, warning=STALE_BUTTON)
                return Outcome((card,))
        replayed = await self.replay(update_id, user_id, today)
        if replayed is not None:
            return replayed
        if isinstance(action, RepeatLast):
            repeat = Operation(Action.REPEAT, exercise_id=action.exercise_id, date=today)
            return await self._execute(
                update_id, user_id, today, "", Interpretation(operations=(repeat,)), source, None
            )
        if isinstance(action, ChooseOption):
            return await self._choose(update_id, user_id, action, today)
        try:
            async with self.uow() as uow:
                await self._begin(uow, update_id, user_id)
                state = (await uow.chat.get(user_id)).for_day(today)
                outcome = await self._act(uow, update_id, user_id, action, today, state, source)
                await uow.chat.save(user_id, state)
                await uow.updates.put(update_id, user_id, {"journal": True})
            return outcome
        except _Replayed:
            return await self.replay(update_id, user_id, today) or Outcome(())

    async def fail(self, update_id: int, user_id: int, today: date, message: str, source: str):
        """Tell the user an input could not be handled, once per update."""
        try:
            async with self.uow() as uow:
                await self._begin(uow, update_id, user_id)
                await self._event(uow, user_id, "processing_failed", update_id, today, today,
                                  reason=message, input_type=source)
                await uow.updates.put(update_id, user_id, {"journal": False, "failure": message})
        except _Replayed:
            return await self.replay(update_id, user_id, today) or Outcome(())
        return Outcome((MessageView(message, live=True),))

    async def swap_live_message(self, user_id: int, message_id: int) -> int | None:
        """Remember the newest working message; returns the one it replaces."""
        async with self.uow() as uow:
            await uow.lock_user(user_id)
            state = await uow.chat.get(user_id)
            previous, state.live_message_id = state.live_message_id, message_id
            await uow.chat.save(user_id, state)
        return previous if previous != message_id else None

    # Message handling.

    async def _execute(
        self,
        update_id: int,
        user_id: int,
        today: date,
        text: str,
        understood: Interpretation,
        source: str,
        transcript: str | None,
    ) -> Outcome:
        views: list[View] = []
        saved = False
        journal = bool(understood.operations or understood.question or not understood.coach)
        if journal:
            try:
                async with self.uow() as uow:
                    await self._begin(uow, update_id, user_id)
                    state = (await uow.chat.get(user_id)).for_day(today)
                    view, saved = await self._journal(
                        uow, update_id, user_id, today, text, understood, source, transcript, state
                    )
                    views.append(view)
                    state.coach_spoke_last = False
                    await uow.chat.save(user_id, state)
                    record: dict[str, Any] = {"journal": True}
                    if understood.coach:
                        record["coach_pending"] = True
                    asked_day = any(o.action is Action.DAY for o in understood.operations)
                    if asked_day and isinstance(view, CardView) and view.exercise is None:
                        record["day"] = view.date.isoformat()  # a replay shows the same day
                    await uow.updates.put(update_id, user_id, record)
            except _Replayed:
                return await self.replay(update_id, user_id, today) or Outcome(())
        if understood.coach:
            views.append(
                await self._coach(update_id, user_id, text, today, source, journal_done=journal)
            )
        return Outcome(tuple(views), saved)

    async def _journal(
        self, uow, update_id, user_id, today, text, understood, source, transcript, state
    ) -> tuple[View, bool]:
        messages = [*(state.pending.messages if state.pending else []), text]
        messages = [m for m in messages if m][-MAX_PENDING_MESSAGES:]
        if not understood.operations:
            if not understood.question:
                return MessageView(NOT_UNDERSTOOD, live=True), False
            state.pending = Pending(
                id=secrets.token_hex(3),
                messages=messages,
                question=understood.question,
                options=[o for o in understood.options if o][:MAX_OPTIONS],
                created_on=today,
            )
            await self._event(uow, user_id, "clarification_requested", update_id, today, today,
                              input_type=source)
            return self._question(state.pending, transcript), False
        try:
            async with uow.savepoint():
                results = await self.journal.apply(
                    uow, user_id, understood.operations, today=today, focus=state.focus
                )
        except NeedFocus as need:
            recent = [exercise for exercise, _ in await uow.journal.exercises(user_id)][:4]
            state.pending = Pending(
                id=secrets.token_hex(3),
                messages=messages,
                question="Для какого упражнения?",
                options=[exercise.name for exercise in recent],
                created_on=today,
                operations=[op.to_dict() for op in understood.operations],
                choice_index=need.index,
                choice_ids=[exercise.id for exercise in recent],
            )
            await self._event(uow, user_id, "clarification_requested", update_id, today, today,
                              input_type=source)
            return self._question(state.pending, transcript), False
        except NeedExercise as need:
            candidates = need.candidates[: MAX_OPTIONS - 1]
            options = [exercise.name for exercise in candidates]
            ids: list[int | None] = [exercise.id for exercise in candidates]
            if need.allow_new:
                options.append(f"Новое: {need.name}")
                ids.append(None)
            state.pending = Pending(
                id=secrets.token_hex(3),
                messages=messages,
                question=f"Какое упражнение — «{need.name}»?",
                options=options,
                created_on=today,
                operations=[op.to_dict() for op in understood.operations],
                choice_index=need.index,
                choice_ids=ids,
                new_name=need.name,
            )
            await self._event(uow, user_id, "clarification_requested", update_id, today, today,
                              input_type=source)
            return self._question(state.pending, transcript), False
        except DomainError as error:
            # The savepoint dropped every change: the whole message is rejected.
            state.pending = None
            card = await self._card(
                uow, user_id, today, state.focus, warning=str(error), transcript=transcript
            )
            return card, False
        state.pending = None
        changes = [result for result in results if isinstance(result, Change)]
        shown_day = None
        for result in results:
            if isinstance(result, Change):
                await self._change_event(uow, update_id, user_id, today, result, source)
                state.focus = Focus(result.entry.exercise.id, result.entry.date, today)
            elif isinstance(result, ShownDay):
                # Looking at another day keeps the exercise in focus for the next set.
                await self._event(uow, user_id, "day_requested", update_id, result.date, today,
                                  input_type=source)
                shown_day = result.date
            else:
                await self._event(uow, user_id, "history_requested", update_id, today, today,
                                  station_id=result.exercise.id, input_type=source)
                state.focus = Focus(result.exercise.id, result.date, today)
        card = await self._card(
            uow, user_id, today, None if shown_day else state.focus,
            day=shown_day,
            notices=[change.notice for change in changes],
            touched={change.entry.id for change in changes},
            transcript=transcript,
        )
        return card, bool(changes)

    async def _coach(
        self, update_id, user_id, text, today, source, *, journal_done: bool = False
    ) -> View:
        try:
            reply = await self.coach.reply(user_id, text, today)
        except CoachError as error:
            log.info("coach_failed update_id=%d error=%s", update_id, type(error).__name__)
            async with self.uow() as uow:
                await uow.lock_user(user_id)
                saved = await uow.updates.get(update_id, user_id)
                if saved is None:
                    await self._event(uow, user_id, "processing_failed", update_id, today, today,
                                      reason=COACH_FAILED, input_type=source)
                    await uow.updates.put(update_id, user_id, {"journal": False,
                                                               "failure": COACH_FAILED})
                elif not saved.get("coach") and not saved.get("failure"):
                    await self._event(uow, user_id, "processing_failed", update_id, today, today,
                                      reason=COACH_FAILED, input_type=source)
            return MessageView(COACH_FAILED, live=not journal_done)
        async with self.uow() as uow:
            await uow.lock_user(user_id)
            saved = await uow.updates.get(update_id, user_id)
            if saved is not None and saved.get("coach"):
                return MessageView(saved["coach"])
            await self.coach.remember(uow, user_id, text, reply)
            state = await uow.chat.get(user_id)
            state.coach_spoke_last = True
            await uow.chat.save(user_id, state)
            await self._event(uow, user_id, "coach_answered", update_id, today, today,
                              input_type=source)
            updated = {"journal": False, **(saved or {}), "coach": reply.answer}
            updated.pop("coach_pending", None)
            await uow.updates.put(update_id, user_id, updated)
        return MessageView(reply.answer)

    async def _choose(self, update_id, user_id, action: ChooseOption, today) -> Outcome:
        async with self.uow(read_only=True) as uow:
            state = (await uow.chat.get(user_id)).for_day(today)
            pending = state.pending
            if pending is None or pending.id != action.pending_id or not (
                0 <= action.index < len(pending.options)
            ):
                card = await self._card(uow, user_id, today, state.focus, warning=STALE_QUESTION)
                return Outcome((card,))
        answer = pending.options[action.index]
        if not pending.operations:
            # A ready answer the model suggested: exactly as if the user typed it.
            return await self.handle_text(update_id, user_id, answer, today, source="button")
        operations = [Operation.from_dict(data) for data in pending.operations]
        chosen = pending.choice_ids[action.index]
        target = operations[pending.choice_index]
        operations[pending.choice_index] = (
            replace(target, exercise_id=chosen) if chosen is not None
            else replace(target, exercise=pending.new_name, new_exercise=True)
        )
        understood = Interpretation(operations=tuple(operations))
        return await self._execute(update_id, user_id, today, answer, understood, "button", None)

    # Button actions that run inside one transaction.

    async def _act(self, uow, update_id, user_id, action, today, state: ChatState, source):
        if isinstance(action, Undo):
            try:
                change = await self.journal.undo(uow, user_id, action.revision_id)
            except DomainError as error:
                return Outcome((await self._card(uow, user_id, today, state.focus,
                                                 warning=str(error)),))
            state.pending = None
            state.focus = Focus(change.entry.exercise.id, change.entry.date, today)
            await self._change_event(uow, update_id, user_id, today, change, source)
            card = await self._card(uow, user_id, today, state.focus, notices=[change.notice],
                                    touched={change.entry.id})
            return Outcome((card,), saved=True)
        if isinstance(action, CancelPending):
            if action.pending_id is not None and (
                state.pending is None or state.pending.id != action.pending_id
            ):
                card = await self._card(uow, user_id, today, state.focus, warning=STALE_QUESTION)
                return Outcome((card,))
            notice = "Ввод отменён." if state.pending else "Отменять нечего."
            state.pending = None
            return Outcome((await self._card(uow, user_id, today, state.focus, notices=[notice]),))
        if isinstance(action, (OpenExercise, OpenHistory)):
            exercise = await uow.journal.exercise(user_id, action.exercise_id)
            if exercise is None:
                view = await self._exercises(uow, user_id, today, 0, "Упражнение не найдено.")
                return Outcome((view,))
            await self._event(uow, user_id, "history_requested", update_id, today, today,
                              station_id=exercise.id, input_type=source)
            day = getattr(action, "date", None) or today
            state.focus = Focus(exercise.id, min(day, today), today)
            if isinstance(action, OpenExercise):
                return Outcome((await self._card(uow, user_id, today, state.focus),))
            offset = max(0, action.offset)
            entries = await uow.journal.history(
                user_id, exercise.id, limit=HISTORY_PAGE + 1, offset=offset
            )
            return Outcome((HistoryView(
                today=today,
                exercise_id=exercise.id,
                exercise=exercise.name,
                entries=tuple(EntryView.of(entry) for entry in entries[:HISTORY_PAGE]),
                offset=offset,
                page_size=HISTORY_PAGE,
                has_more=len(entries) > HISTORY_PAGE,
            ),))
        raise ValueError(f"unsupported action {action!r}")

    # Building blocks.

    async def _begin(self, uow: UnitOfWork, update_id: int, user_id: int) -> None:
        await uow.lock_user(user_id)
        if await uow.updates.get(update_id, user_id) is not None:
            raise _Replayed()

    async def _context(self, uow, user_id, state: ChatState, today) -> InterpretContext:
        exercises = [exercise for exercise, _ in await uow.journal.exercises(user_id)]
        focused = None
        if state.focus:
            focused = await uow.journal.exercise(user_id, state.focus.exercise_id)
        focus_entry = previous = None
        if focused:
            focus_entry = await uow.journal.entry(user_id, focused.id, state.focus.date)
            if focus_entry is not None and not focus_entry.active:
                focus_entry = None
            previous = await uow.journal.previous_entry(user_id, focused.id, state.focus.date)
        day_entries = [
            entry for entry in await uow.journal.day_entries(user_id, today)
            if focus_entry is None or entry.id != focus_entry.id
        ]
        training_days = await uow.journal.training_days(user_id, limit=RECENT_DAYS)
        coach_reply = None
        if state.coach_spoke_last:
            memory = await uow.coach.get(user_id)
            spoken = [turn["content"] for turn in memory.turns if turn.get("role") == "assistant"]
            coach_reply = spoken[-1][:COACH_REPLY_CONTEXT] if spoken else None
        return InterpretContext(
            today=today,
            exercises=tuple(exercise.name for exercise in exercises[:MAX_EXERCISE_NAMES]),
            focus_exercise=focused.name if focused else None,
            focus_date=state.focus.date if focused else None,
            focus=_brief(focus_entry),
            previous=_brief(previous),
            day_entries=tuple(_brief(entry) for entry in day_entries),
            pending=PendingBrief(tuple(state.pending.messages), state.pending.question)
            if state.pending else None,
            coach_reply=coach_reply,
            training_days=tuple(training_days),
        )

    async def _card(
        self,
        uow,
        user_id: int,
        today: date,
        focus: Focus | None,
        *,
        day: date | None = None,
        notices=(),
        warning: str | None = None,
        transcript: str | None = None,
        touched=(),
    ) -> CardView:
        exercise = await uow.journal.exercise(user_id, focus.exercise_id) if focus else None
        day = focus.date if exercise else (day or today)
        entries = await uow.journal.day_entries(user_id, day)
        entry = next((e for e in entries if exercise and e.exercise.id == exercise.id), None)
        previous = (
            await uow.journal.previous_entry(user_id, exercise.id, day) if exercise else None
        )
        latest = await self.journal.latest_undoable(uow, user_id)
        visible = {e.id for e in entries} | set(touched)
        earlier = later = None
        if exercise is None:
            earlier, later = await uow.journal.adjacent_days(user_id, day)
            if later is None and day < today:
                later = today  # the way back to the working day
        return CardView(
            date=day,
            today=today,
            exercise_id=exercise.id if exercise else None,
            exercise=exercise.name if exercise else None,
            entry=EntryView.of(entry) if entry else None,
            previous=EntryView.of(previous) if previous else None,
            others=tuple(EntryView.of(e) for e in entries if e is not entry),
            notices=tuple(notices),
            warning=warning,
            undo_revision=latest.id if latest and latest.entry_id in visible else None,
            can_repeat=bool(
                exercise and previous and day == today and (entry is None or not entry.sets)
            ),
            transcript=transcript,
            earlier=earlier,
            later=later,
        )

    async def _days(self, uow, user_id, today, offset: int) -> DaysView:
        offset = max(0, offset)
        days = await uow.journal.training_days(user_id, limit=DAYS_PAGE + 1, offset=offset)
        shown = days[:DAYS_PAGE]
        by_day: dict[date, list[Entry]] = {}
        for entry in await uow.journal.entries_on(user_id, shown):
            by_day.setdefault(entry.date, []).append(entry)
        return DaysView(
            today=today,
            items=tuple(
                DayItem(
                    date=day,
                    exercises=tuple(entry.exercise.name for entry in by_day.get(day, ())),
                    set_count=sum(len(entry.sets) for entry in by_day.get(day, ())),
                )
                for day in shown
            ),
            offset=offset,
            page_size=DAYS_PAGE,
            has_more=len(days) > DAYS_PAGE,
        )

    async def _exercises(self, uow, user_id, today, offset: int, notice: str | None = None):
        items = await uow.journal.exercises(user_id)
        offset = max(0, min(offset, max(0, len(items) - 1)))
        offset -= offset % EXERCISES_PAGE
        return ExercisesView(
            today=today,
            items=tuple(
                ExerciseItem(exercise.id, exercise.name, last)
                for exercise, last in items[offset: offset + EXERCISES_PAGE]
            ),
            offset=offset,
            total=len(items),
            page_size=EXERCISES_PAGE,
            notice=notice,
        )

    @staticmethod
    def _question(pending: Pending, transcript: str | None) -> QuestionView:
        return QuestionView(
            text=pending.question,
            options=tuple(pending.options),
            pending_id=pending.id,
            transcript=transcript,
        )

    async def _change_event(self, uow, update_id, user_id, today, change: Change, source):
        entry = change.entry
        extra: dict[str, Any] = {}
        if change.operation in (Op.APPEND, Op.REPEAT):
            extra["copied"] = change.operation is Op.REPEAT
        if change.operation is Op.DELETE:
            extra["whole_entry"] = entry.deleted
        await self._event(
            uow, user_id, EVENT_OF[change.operation], update_id, entry.date, today,
            station_id=entry.exercise.id,
            entry_id=entry.id,
            revision=entry.revision,
            set_count=change.set_count,
            input_type=source,
            **extra,
        )

    @staticmethod
    async def _event(uow, user_id, kind, update_id, training_date: date, message_date: date,
                     **properties) -> None:
        # training_date is the workout the event is about; message_date is the local day
        # the user acted. They differ for backdated input («вчера …»).
        await uow.events.add(user_id, kind, {
            "training_date": training_date.isoformat(),
            "message_date": message_date.isoformat(),
            "date": training_date.isoformat(),
            "update_id": update_id,
            **properties,
        })
