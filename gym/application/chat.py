import logging
import secrets
import time
from dataclasses import replace
from datetime import date
from typing import Any

from ..domain.errors import DomainError
from ..domain.health import mentions_health
from ..domain.naming import similar
from ..domain.profile import FIELDS, NOTES, ProfilePatch, ProfileRevision, facts
from ..domain.workout import Entry, Operation as Op, Rename, Revision
from .coach import CoachService
from .commands import Action, EntryBrief, Interpretation, InterpretContext, Operation, PendingBrief
from .dispatch import IntentDispatcher, MessageTask, build_default_dispatcher
from .journal import Change, JournalService, NeedExercise, NeedFocus, Renamed, ShownDay
from .ports import (
    CoachError,
    Interpreter,
    InterpreterError,
    MessageClassifier,
    RouterError,
    UnitOfWork,
    UnitOfWorkFactory,
)
from .profile import ProfileChanged
from .routing import Certainty, Classification, MessageIntent, RouteContext
from .state import ChatState, Focus, Pending
from .views import (
    HEALTH_BLOCKED,
    CancelPending,
    CardView,
    ChooseOption,
    DayItem,
    DaysView,
    EntryView,
    ExerciseItem,
    ExercisesView,
    ForgetProfile,
    HelpView,
    HistoryView,
    ListDays,
    ListExercises,
    MessageView,
    OpenDay,
    OpenExercise,
    OpenHistory,
    OpenProfile,
    Outcome,
    ProfileView,
    QuestionView,
    Refresh,
    RenameExercise,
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
RENAME_OPTIONS = 4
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
            elif saved.get("profile"):
                views.append(await self._profile(uow, user_id, today))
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
        about_me: bool = False,
    ) -> Outcome:
        """``about_me``: the text came with /profile, so it is about the user for sure."""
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
        if mentions_health(text):  # before any model call; the text itself is never kept
            log.info("health_blocked update_id=%d source=%s", update_id, source)
            return await self.fail(update_id, user_id, today, HEALTH_BLOCKED, source)
        async with self.uow(read_only=True) as uow:
            state = (await uow.chat.get(user_id)).for_day(today)
            cancel = state.pending is not None and _normal(text) in CANCEL_WORDS
            renaming = state.pending is not None and state.pending.rename_id is not None
            route_ctx = RouteContext(
                has_pending_question=state.pending is not None,
                pending_question=state.pending.question if state.pending else None,
                coach_spoke_last=state.coach_spoke_last,
                profile_open=state.profile_on is not None,
            )
        if cancel and not about_me:
            return await self.handle_action(
                update_id, user_id, CancelPending(), today, source=source
            )
        if renaming and not about_me:
            # The answer to «Как назвать …?» is a name: the interpreter reads it directly.
            classification = Classification(MessageIntent.JOURNAL_RENAME, Certainty.HIGH, 1.0)
        elif about_me:
            classification = Classification(MessageIntent.COACH_PROFILE, Certainty.HIGH, 1.0)
        else:
            classification = await self._classify(update_id, text, route_ctx, source)
        task = MessageTask(
            update_id=update_id,
            user_id=user_id,
            text=text,
            today=today,
            source=source,
            transcript=transcript,
            about_me=about_me,
        )
        return await self.dispatcher.dispatch(task, classification)

    async def _classify(
        self, update_id: int, text: str, route_ctx: RouteContext, source: str
    ) -> Classification:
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
        return classification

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
        if task.about_me:
            context = replace(context, profile_open=True)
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
                state = await uow.chat.get(user_id)
                left_behind = state.pending is not None or state.profile_on is not None
                if isinstance(action, ListExercises):
                    view: View = await self._exercises(uow, user_id, today, action.offset)
                elif isinstance(action, ListDays):
                    view = await self._days(uow, user_id, today, action.offset)
                else:
                    day = min(action.date or today, today)
                    view = await self._card(uow, user_id, today, None, day=day)
            if left_behind:
                async with self.uow() as uow:
                    await uow.lock_user(user_id)
                    state = await uow.chat.get(user_id)
                    if state.pending is not None or state.profile_on is not None:
                        state.pending = state.profile_on = None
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
                record = {"journal": True}
                if isinstance(outcome.views[0], ProfileView):
                    record["profile"] = True  # a replay shows the same card
                await uow.updates.put(update_id, user_id, record)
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
        journal = bool(
            understood.operations or understood.question or understood.profile
            or not understood.coach
        )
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
                    if isinstance(view, ProfileView):
                        record["profile"] = True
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
        profile_was_open, state.profile_on = state.profile_on is not None, None
        patch = understood.profile
        if not understood.operations and (patch is None or understood.question):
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
                    uow, user_id, understood.operations, today=today, focus=state.focus,
                    profile=patch,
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
                profile=patch.to_dict() if patch else None,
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
                profile=patch.to_dict() if patch else None,
            )
            await self._event(uow, user_id, "clarification_requested", update_id, today, today,
                              input_type=source)
            return self._question(state.pending, transcript), False
        except DomainError as error:
            # The savepoint dropped every change: the whole message is rejected.
            state.pending = None
            if not understood.operations:
                return await self._open_profile(
                    uow, user_id, today, state, warning=str(error), transcript=transcript
                ), False
            card = await self._card(
                uow, user_id, today, state.focus, warning=str(error), transcript=transcript
            )
            return card, False
        state.pending = None
        about_me = [result for result in results if isinstance(result, ProfileChanged)]
        for result in about_me:
            await self._profile_event(uow, update_id, user_id, today, result, source)
        saved = any(
            result.fields if isinstance(result, ProfileChanged)
            else isinstance(result, (Change, Renamed)) for result in results
        )
        if len(about_me) == len(results) and (
            not about_me or not about_me[-1].undone
            or self._undo_shows_profile(state, profile_was_open)
        ):
            view = await self._open_profile(
                uow, user_id, today, state,
                notices=tuple(line for result in about_me for line in result.notices),
                transcript=transcript,
            )
            return view, saved
        shown_day = None
        for result in results:
            if isinstance(result, ProfileChanged):
                continue
            if isinstance(result, Change):
                await self._change_event(uow, update_id, user_id, today, result, source)
                state.focus = Focus(result.entry.exercise.id, result.entry.date, today)
            elif isinstance(result, Renamed):
                await self._rename_event(uow, update_id, user_id, today, result, source)
                state.focus = self._renamed_focus(state.focus, result, today)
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
            notices=[line for result in results for line in self._notices(result)],
            touched={result.entry.id for result in results if isinstance(result, Change)},
            transcript=transcript,
            profile_changed=any(not result.undone for result in about_me),
        )
        return card, saved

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
            learned = await self.coach.remember(uow, user_id, text, reply, today)
            answer = reply.answer
            if learned:
                await self._profile_event(uow, update_id, user_id, today, learned, source)
                answer += "\n\n✅ В профиль: " + "; ".join(learned.notices) + ". Открыть: /profile"
            state = await uow.chat.get(user_id)
            state.coach_spoke_last = True
            await uow.chat.save(user_id, state)
            await self._event(uow, user_id, "coach_answered", update_id, today, today,
                              input_type=source)
            updated = {"journal": False, **(saved or {}), "coach": answer}
            updated.pop("coach_pending", None)
            await uow.updates.put(update_id, user_id, updated)
        return MessageView(answer)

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
        if pending.rename_id is not None:
            # A known exercise was picked as the new name: no model needed.
            rename = Operation(Action.RENAME, exercise_id=pending.rename_id, new_name=answer)
            understood = Interpretation(operations=(rename,))
            return await self._execute(
                update_id, user_id, today, answer, understood, "button", None
            )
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
        understood = Interpretation(
            operations=tuple(operations),
            profile=ProfilePatch.from_dict(pending.profile) if pending.profile else None,
        )
        return await self._execute(update_id, user_id, today, answer, understood, "button", None)

    # Button actions that run inside one transaction.

    async def _act(self, uow, update_id, user_id, action, today, state: ChatState, source):
        profile_was_open, state.profile_on = state.profile_on is not None, None
        if isinstance(action, OpenProfile):
            state.pending = None
            view = await self._open_profile(uow, user_id, today, state, clearing=action.clearing)
            return Outcome((view,))
        if isinstance(action, ForgetProfile):
            return await self._forget(uow, update_id, user_id, action, today, state, source)
        if isinstance(action, Undo):
            try:
                change = await self.journal.undo(
                    uow, user_id, action.revision_id, action.rename_id, action.profile_id,
                    today=today,
                )
            except DomainError as error:
                if action.profile_id is not None:
                    return Outcome((await self._open_profile(
                        uow, user_id, today, state, warning=str(error)
                    ),))
                return Outcome((await self._card(uow, user_id, today, state.focus,
                                                 warning=str(error)),))
            state.pending = None
            if isinstance(change, ProfileChanged):
                await self._profile_event(uow, update_id, user_id, today, change, source)
                if self._undo_shows_profile(state, profile_was_open):
                    view = await self._open_profile(
                        uow, user_id, today, state, notices=change.notices
                    )
                else:
                    view = await self._card(
                        uow, user_id, today, state.focus, notices=change.notices
                    )
                return Outcome((view,), saved=True)
            if isinstance(change, Renamed):
                state.focus = self._renamed_focus(state.focus, change, today)
                await self._rename_event(uow, update_id, user_id, today, change, source)
                card = await self._card(uow, user_id, today, state.focus, notices=[change.notice])
                return Outcome((card,), saved=True)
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
        if isinstance(action, RenameExercise):
            return await self._ask_rename(uow, user_id, action.exercise_id, today, state)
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

    async def _forget(self, uow, update_id, user_id, action: ForgetProfile, today, state, source):
        if action.key is not None:
            known = action.key in FIELDS or action.key == NOTES
            patch = ProfilePatch(clear=(action.key,) if known else ())
        elif action.note_id is not None:
            patch = ProfilePatch(forget_note_ids=(action.note_id,))
        else:
            patch = ProfilePatch(clear_all=True)
        state.pending = None
        result = await self.journal.profile.apply(uow, user_id, patch, today)
        if result.fields:
            await self._profile_event(uow, update_id, user_id, today, result, source)
        view = await self._open_profile(
            uow, user_id, today, state,
            notices=result.notices if result.fields else (),
            warning=None if result.fields else result.notices[0],
        )
        return Outcome((view,), saved=bool(result.fields))

    @staticmethod
    def _undo_shows_profile(state: ChatState, profile_was_open: bool) -> bool:
        """Undoing a fact mentioned together with sets keeps the exercise on the screen."""
        return profile_was_open or state.coach_spoke_last or state.focus is None

    async def _ask_rename(self, uow, user_id, exercise_id, today, state: ChatState) -> Outcome:
        exercise = await uow.journal.exercise(user_id, exercise_id)
        if exercise is None:
            view = await self._exercises(uow, user_id, today, 0, "Упражнение не найдено.")
            return Outcome((view,))
        others = [e for e, _ in await uow.journal.exercises(user_id) if e.id != exercise.id]
        day = state.focus.date if state.focus and state.focus.exercise_id == exercise.id else today
        state.focus = Focus(exercise.id, day, today)
        state.pending = Pending(
            id=secrets.token_hex(3),
            messages=[],
            question=f"Как назвать «{exercise.name}»?",
            options=[e.name for e in similar(exercise.name, others, RENAME_OPTIONS)],
            created_on=today,
            rename_id=exercise.id,
        )
        hint = "Напишите или продиктуйте новое название" + (
            " — или выберите упражнение ниже, чтобы объединить с ним." if others else "."
        )
        return Outcome((QuestionView(
            text=f"{state.pending.question}\n{hint}",
            options=tuple(state.pending.options),
            pending_id=state.pending.id,
        ),))

    @staticmethod
    def _renamed_focus(focus: Focus | None, result: Renamed, today: date) -> Focus:
        if result.date is not None:
            day = result.date
        elif focus and focus.exercise_id in (result.source_id, result.target_id):
            day = focus.date
        else:
            day = today
        return Focus(result.exercise.id, day, today)

    # Building blocks.

    async def _open_profile(self, uow, user_id, today, state: ChatState, **shown) -> ProfileView:
        state.profile_on = today
        return await self._profile(uow, user_id, today, **shown)

    async def _profile(self, uow, user_id, today, **shown) -> ProfileView:
        latest = await self.journal.latest_undoable(uow, user_id)
        undo_id = latest.id if isinstance(latest, ProfileRevision) else None
        return await self.journal.profile.view(uow, user_id, today, undo_id=undo_id, **shown)

    @staticmethod
    def _notices(result) -> tuple[str, ...]:
        if isinstance(result, ProfileChanged):
            return tuple(
                line if result.undone else f"О себе — {line[:1].lower()}{line[1:]}"
                for line in result.notices
            )
        return (result.notice,) if isinstance(result, (Change, Renamed)) else ()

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
        memory = await uow.coach.get(user_id)
        if state.coach_spoke_last:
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
            profile=facts(memory.profile, today),
            profile_open=state.profile_on is not None,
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
        profile_changed: bool = False,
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
        shown = {e.exercise.id for e in entries} | ({exercise.id} if exercise else set())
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
            others=() if exercise else tuple(EntryView.of(e) for e in entries),
            notices=tuple(notices),
            warning=warning,
            undo_revision=(
                latest.id if isinstance(latest, Revision) and latest.entry_id in visible else None
            ),
            undo_rename=(
                latest.id if isinstance(latest, Rename)
                and shown & {latest.exercise_id, latest.target_id} else None
            ),
            undo_profile=(
                latest.id if profile_changed and isinstance(latest, ProfileRevision) else None
            ),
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

    async def _rename_event(self, uow, update_id, user_id, today, result: Renamed, source):
        await self._event(
            uow, user_id, "exercise_rename_undone" if result.undone else "exercise_renamed",
            update_id, today, today,
            station_id=result.source_id,
            target_station_id=result.target_id,
            moved=result.moved,
            input_type=source,
        )

    async def _profile_event(self, uow, update_id, user_id, today, result: ProfileChanged, source):
        if result.fields:  # names only: the values never leave the profile
            await self._event(
                uow, user_id, "profile_change_undone" if result.undone else "profile_changed",
                update_id, today, today, fields=list(result.fields), input_type=source,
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
