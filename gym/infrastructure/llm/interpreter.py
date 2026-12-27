from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
import json
from typing import Any

from pydantic import BaseModel, ValidationError

from ...application.commands import (
    Action,
    EntryBrief,
    Interpretation,
    InterpretContext,
    Operation,
    SetSpec,
)
from ...application.ports import InterpreterError
from ...application.routing import MessageIntent
from ...domain.profile import ProfilePatch
from ...domain.workout import LoadKind, WorkoutSet
from .client import ChatCompletions, GatewayError
from .prompts import (
    INTERPRETER_PROMPT,
    JOURNAL_ADD_PROMPT,
    JOURNAL_EDIT_PROMPT,
    JOURNAL_RENAME_PROMPT,
    JOURNAL_REPEAT_PROMPT,
    JOURNAL_SHOW_DAY_PROMPT,
    JOURNAL_SHOW_EXERCISE_PROMPT,
    PROFILE_PROMPT,
)
from .schemas import (
    AddInterpretModel,
    EditInterpretModel,
    InterpretationModel,
    ProfileFacts,
    ProfileInterpretModel,
    ProfileModel,
    RenameInterpretModel,
    RepeatInterpretModel,
    ShowDayInterpretModel,
    ShowExerciseInterpretModel,
    strict_schema,
)

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
SCHEMA = strict_schema(InterpretationModel)
ADD_SCHEMA = strict_schema(AddInterpretModel)
EDIT_SCHEMA = strict_schema(EditInterpretModel)
REPEAT_SCHEMA = strict_schema(RepeatInterpretModel)
SHOW_DAY_SCHEMA = strict_schema(ShowDayInterpretModel)
SHOW_EXERCISE_SCHEMA = strict_schema(ShowExerciseInterpretModel)
RENAME_SCHEMA = strict_schema(RenameInterpretModel)
PROFILE_SCHEMA = strict_schema(ProfileInterpretModel)
MAX_OPTIONS = 4

JOURNAL_INTENTS: frozenset[MessageIntent] = frozenset({
    MessageIntent.JOURNAL_ADD,
    MessageIntent.JOURNAL_SESSION_NOTE,
    MessageIntent.JOURNAL_UPDATE,
    MessageIntent.JOURNAL_DELETE,
    MessageIntent.JOURNAL_REPEAT,
    MessageIntent.JOURNAL_SHOW_EXERCISE,
    MessageIntent.JOURNAL_SHOW_DAY,
    MessageIntent.JOURNAL_RENAME,
})
FAST_INTERPRETER_INTENTS: frozenset[MessageIntent] = JOURNAL_INTENTS | frozenset({
    MessageIntent.COACH_PROFILE,
})


def _set(item: WorkoutSet, number: int) -> dict[str, Any]:
    data: dict[str, Any] = {"n": number, "kg": item.kg, "reps": item.reps, "load": item.load.value}
    if item.is_warmup:
        data["is_warmup"] = True
    if item.rir is not None:
        data["rir"] = item.rir
    if item.note:
        data["note"] = item.note
    return data


def _entry(brief: EntryBrief) -> dict[str, Any]:
    data: dict[str, Any] = {
        "exercise": brief.exercise,
        "date": brief.date.isoformat(),
        "sets": [_set(item, number) for number, item in enumerate(brief.sets, 1)],
    }
    if brief.session_note:
        data["session_note"] = brief.session_note
    if brief.plan:
        data["plan"] = brief.plan
    return data


def _day(day: date) -> str:
    return f"{day.isoformat()} ({WEEKDAYS[day.weekday()]})"


def _focus_payload(context: InterpretContext) -> dict[str, Any]:
    if context.focus:
        return _entry(context.focus)
    return {
        "exercise": context.focus_exercise,
        "date": (context.focus_date or context.today).isoformat(),
        "sets": [],
    }


def _profile_payload(context: InterpretContext) -> dict[str, Any] | None:
    if not context.profile:
        return None
    profile_data = {**context.profile}
    if notes := context.profile.get("notes"):
        profile_data["notes"] = [{"n": n, **note} for n, note in enumerate(notes, 1)]
    return profile_data


def serialize(context: InterpretContext) -> dict[str, Any]:
    """Only what the model needs to resolve references; nothing about other users."""
    data: dict[str, Any] = {
        "today": _day(context.today),
        "exercises": list(context.exercises),
    }
    if context.training_days:
        data["days"] = [_day(day) for day in context.training_days]
    if context.focus_exercise:
        data["focus"] = _focus_payload(context)
    if context.previous:
        data["previous"] = _entry(context.previous)
    if context.day_entries:
        data["day"] = [_entry(entry) for entry in context.day_entries]
    if context.pending:
        data["pending"] = {
            "question": context.pending.question,
            "messages": list(context.pending.messages),
        }
    if context.coach_reply:
        data["coach_reply"] = context.coach_reply
    if profile_data := _profile_payload(context):
        data["profile"] = profile_data
    if context.profile_open:
        data["profile_open"] = True
    return data


def _serialize_add(context: InterpretContext) -> dict[str, Any]:
    data: dict[str, Any] = {
        "today": _day(context.today),
        "exercises": list(context.exercises),
    }
    if context.focus_exercise:
        data["focus"] = _focus_payload(context)
    return data


def _serialize_edit(context: InterpretContext) -> dict[str, Any]:
    data = _serialize_add(context)
    if context.day_entries:
        data["day"] = [_entry(entry) for entry in context.day_entries]
    return data


def _serialize_repeat(context: InterpretContext) -> dict[str, Any]:
    data = _serialize_add(context)
    if context.previous:
        data["previous"] = _entry(context.previous)
    return data


def _serialize_show_day(context: InterpretContext) -> dict[str, Any]:
    data: dict[str, Any] = {"today": _day(context.today)}
    if context.training_days:
        data["days"] = [_day(day) for day in context.training_days]
    return data


def _serialize_show_exercise(context: InterpretContext) -> dict[str, Any]:
    data: dict[str, Any] = {
        "today": _day(context.today),
        "exercises": list(context.exercises),
    }
    if context.focus_exercise:
        data["focus_exercise"] = context.focus_exercise
    return data


def _serialize_rename(context: InterpretContext) -> dict[str, Any]:
    data: dict[str, Any] = {"exercises": list(context.exercises)}
    if context.focus_exercise:
        data["focus_exercise"] = context.focus_exercise
    if context.pending:
        data["pending"] = {
            "question": context.pending.question,
            "messages": list(context.pending.messages),
        }
    return data


def _serialize_profile(context: InterpretContext) -> dict[str, Any]:
    data: dict[str, Any] = {"today": _day(context.today)}
    if profile_data := _profile_payload(context):
        data["profile"] = profile_data
    if context.profile_open:
        data["profile_open"] = True
    return data


def _clean(value: str | None) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def stated(facts: ProfileFacts) -> dict[str, Any]:
    """The facts that were really stated: no nulls and no blank strings."""
    values = facts.model_dump(include=set(ProfileFacts.model_fields), exclude_none=True)
    return {key: v for key, v in values.items() if not isinstance(v, str) or v.strip()}


def _profile(model: ProfileModel | None) -> ProfilePatch | None:
    """Models may send an object full of nulls instead of null: that is no patch either."""
    if model is None:
        return None
    patch = ProfilePatch(
        set=stated(model),
        clear=tuple(key for key in model.clear if key != "all"),
        add_notes=tuple(note for note in map(_clean, model.add_notes) if note),
        forget_notes=tuple(model.remove_notes),
        clear_all="all" in model.clear,
        show=model.show,
    )
    return patch if patch.changes or patch.show else None


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise InterpreterError("model returned an invalid date") from exc


def _question_result(
    question: str | None, options: list[str], *, coach: bool
) -> Interpretation | None:
    cleaned = _clean(question)
    if not cleaned:
        return None
    # An unsure model saves nothing: the question comes first.
    cleaned_options = tuple(o for o in (_clean(option) for option in options) if o)
    return Interpretation((), coach, cleaned, cleaned_options[:MAX_OPTIONS])


def _set_spec(item: Any, *, position: int | None) -> SetSpec:
    return SetSpec(
        position=position,
        kg=item.kg,
        reps=item.reps,
        load=LoadKind(item.load) if item.load else None,
        rir=item.rir,
        note=_clean(item.note),
        is_warmup=item.is_warmup,
    )


def convert(parsed: InterpretationModel) -> Interpretation:
    operations = []
    for op in parsed.operations:
        day = _parse_date(op.date)
        operations.append(Operation(
            action=Action(op.action),
            exercise=_clean(op.exercise),
            date=day,
            sets=tuple(_set_spec(item, position=item.position) for item in op.sets),
            session_note=_clean(op.session_note),
            plan=_clean(op.plan),
            new_name=_clean(op.new_name),
        ))
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    return Interpretation(tuple(operations), parsed.coach, profile=_profile(parsed.profile))


def _convert_add(parsed: AddInterpretModel) -> Interpretation:
    operations = []
    for op in parsed.operations:
        day = _parse_date(op.date)
        operations.append(Operation(
            action=Action.ADD,
            exercise=_clean(op.exercise),
            date=day,
            sets=tuple(_set_spec(item, position=None) for item in op.sets),
            session_note=_clean(op.session_note),
            plan=_clean(op.plan),
        ))
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    return Interpretation(tuple(operations), parsed.coach)


def _convert_edit(parsed: EditInterpretModel) -> Interpretation:
    operations = []
    for op in parsed.operations:
        day = _parse_date(op.date)
        operations.append(Operation(
            action=Action(op.action),
            exercise=_clean(op.exercise),
            date=day,
            sets=tuple(_set_spec(item, position=item.position) for item in op.sets),
            session_note=_clean(op.session_note),
            plan=_clean(op.plan),
        ))
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    return Interpretation(tuple(operations), parsed.coach)


def _convert_repeat(parsed: RepeatInterpretModel) -> Interpretation:
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    day = _parse_date(parsed.date)
    op = Operation(
        action=Action.REPEAT,
        exercise=_clean(parsed.exercise),
        date=day,
        sets=tuple(_set_spec(item, position=item.position) for item in parsed.sets),
    )
    return Interpretation((op,), parsed.coach)


def _convert_show_day(parsed: ShowDayInterpretModel) -> Interpretation:
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    day = _parse_date(parsed.date)
    return Interpretation((Operation(action=Action.DAY, exercise=None, date=day),), parsed.coach)


def _convert_show_exercise(parsed: ShowExerciseInterpretModel) -> Interpretation:
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    day = _parse_date(parsed.date)
    op = Operation(action=Action.SHOW, exercise=_clean(parsed.exercise), date=day)
    return Interpretation((op,), parsed.coach)


def _convert_rename(parsed: RenameInterpretModel) -> Interpretation:
    asked = _question_result(parsed.question, parsed.options, coach=False)
    if asked is not None:
        return asked
    op = Operation(
        action=Action.RENAME,
        exercise=_clean(parsed.exercise),
        new_name=_clean(parsed.new_name),
    )
    return Interpretation((op,), False)


def _convert_profile(parsed: ProfileInterpretModel) -> Interpretation:
    asked = _question_result(parsed.question, parsed.options, coach=parsed.coach)
    if asked is not None:
        return asked
    return Interpretation((), parsed.coach, profile=_profile(parsed.profile))


@dataclass(frozen=True)
class _InterpretSpec:
    prompt: str
    schema_name: str
    schema: dict[str, Any]
    model: type[BaseModel]
    serialize: Callable[[InterpretContext], dict[str, Any]]
    convert: Callable[[Any], Interpretation]


_FULL_SPEC = _InterpretSpec(
    prompt=INTERPRETER_PROMPT,
    schema_name="gym_message_v6",
    schema=SCHEMA,
    model=InterpretationModel,
    serialize=serialize,
    convert=convert,
)
_ADD_SPEC = _InterpretSpec(
    prompt=JOURNAL_ADD_PROMPT,
    schema_name="gym_add_v1",
    schema=ADD_SCHEMA,
    model=AddInterpretModel,
    serialize=_serialize_add,
    convert=_convert_add,
)
_EDIT_SPEC = _InterpretSpec(
    prompt=JOURNAL_EDIT_PROMPT,
    schema_name="gym_edit_v1",
    schema=EDIT_SCHEMA,
    model=EditInterpretModel,
    serialize=_serialize_edit,
    convert=_convert_edit,
)
_REPEAT_SPEC = _InterpretSpec(
    prompt=JOURNAL_REPEAT_PROMPT,
    schema_name="gym_repeat_v1",
    schema=REPEAT_SCHEMA,
    model=RepeatInterpretModel,
    serialize=_serialize_repeat,
    convert=_convert_repeat,
)
_SHOW_DAY_SPEC = _InterpretSpec(
    prompt=JOURNAL_SHOW_DAY_PROMPT,
    schema_name="gym_show_day_v1",
    schema=SHOW_DAY_SCHEMA,
    model=ShowDayInterpretModel,
    serialize=_serialize_show_day,
    convert=_convert_show_day,
)
_SHOW_EXERCISE_SPEC = _InterpretSpec(
    prompt=JOURNAL_SHOW_EXERCISE_PROMPT,
    schema_name="gym_show_exercise_v1",
    schema=SHOW_EXERCISE_SCHEMA,
    model=ShowExerciseInterpretModel,
    serialize=_serialize_show_exercise,
    convert=_convert_show_exercise,
)
_RENAME_SPEC = _InterpretSpec(
    prompt=JOURNAL_RENAME_PROMPT,
    schema_name="gym_rename_v1",
    schema=RENAME_SCHEMA,
    model=RenameInterpretModel,
    serialize=_serialize_rename,
    convert=_convert_rename,
)
_PROFILE_SPEC = _InterpretSpec(
    prompt=PROFILE_PROMPT,
    schema_name="gym_profile_v1",
    schema=PROFILE_SCHEMA,
    model=ProfileInterpretModel,
    serialize=_serialize_profile,
    convert=_convert_profile,
)

_SLIM_SPECS: dict[MessageIntent, _InterpretSpec] = {
    MessageIntent.JOURNAL_ADD: _ADD_SPEC,
    MessageIntent.JOURNAL_SESSION_NOTE: _ADD_SPEC,
    MessageIntent.JOURNAL_UPDATE: _EDIT_SPEC,
    MessageIntent.JOURNAL_DELETE: _EDIT_SPEC,
    MessageIntent.JOURNAL_REPEAT: _REPEAT_SPEC,
    MessageIntent.JOURNAL_SHOW_DAY: _SHOW_DAY_SPEC,
    MessageIntent.JOURNAL_SHOW_EXERCISE: _SHOW_EXERCISE_SPEC,
    MessageIntent.JOURNAL_RENAME: _RENAME_SPEC,
    MessageIntent.COACH_PROFILE: _PROFILE_SPEC,
}


class LlmInterpreter:
    def __init__(
        self,
        completions: ChatCompletions,
        *,
        fast_completions: ChatCompletions | None = None,
        intent_completions: Mapping[MessageIntent, ChatCompletions] | None = None,
    ):
        self.completions = completions
        self.fast_completions = fast_completions
        self.intent_completions = dict(intent_completions) if intent_completions else {}

    def _completions_for(
        self, intent: MessageIntent | None, context: InterpretContext
    ) -> ChatCompletions:
        if intent is not None and intent in self.intent_completions:
            return self.intent_completions[intent]
        if (
            intent in FAST_INTERPRETER_INTENTS
            and context.pending is None
            and self.fast_completions is not None
        ):
            return self.fast_completions
        return self.completions

    @staticmethod
    def _spec_for(intent: MessageIntent | None, context: InterpretContext) -> _InterpretSpec:
        if intent is None or intent not in _SLIM_SPECS:
            return _FULL_SPEC
        if context.pending is not None and intent is not MessageIntent.JOURNAL_RENAME:
            return _FULL_SPEC
        if context.profile_open and intent is not MessageIntent.COACH_PROFILE:
            return _FULL_SPEC
        if (
            intent is MessageIntent.COACH_PROFILE
            and not context.profile_open
            and context.focus_exercise is not None
        ):
            return _FULL_SPEC
        return _SLIM_SPECS[intent]

    async def interpret(
        self,
        text: str,
        context: InterpretContext,
        *,
        intent: MessageIntent | None = None,
    ) -> Interpretation:
        spec = self._spec_for(intent, context)
        completions = self._completions_for(intent, context)
        payload = json.dumps(
            {"message": text, "context": spec.serialize(context)},
            ensure_ascii=False,
            allow_nan=False,
        )
        try:
            choice = await completions.create(
                [
                    {"role": "system", "content": spec.prompt},
                    {"role": "user", "content": payload},
                ],
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": spec.schema_name,
                        "strict": True,
                        "schema": spec.schema,
                    },
                },
            )
            if choice.get("finish_reason") not in (None, "stop"):
                raise ValueError("incomplete generation")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
            parsed = spec.model.model_validate_json(content)
        except (GatewayError, ValidationError, ValueError, KeyError, TypeError) as exc:
            raise InterpreterError("could not interpret the message") from exc
        return spec.convert(parsed)
