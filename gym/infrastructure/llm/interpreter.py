import json
from datetime import date
from typing import Any

from pydantic import ValidationError

from ...application.commands import (
    Action,
    EntryBrief,
    Interpretation,
    InterpretContext,
    Operation,
    SetSpec,
)
from ...application.ports import InterpreterError
from ...domain.profile import ProfilePatch
from ...domain.workout import LoadKind, WorkoutSet
from .client import ChatCompletions, GatewayError
from .prompts import INTERPRETER_PROMPT
from .schemas import InterpretationModel, ProfileFacts, ProfileModel, strict_schema

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
SCHEMA = strict_schema(InterpretationModel)
MAX_OPTIONS = 4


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


def serialize(context: InterpretContext) -> dict[str, Any]:
    """Only what the model needs to resolve references; nothing about other users."""
    data: dict[str, Any] = {
        "today": _day(context.today),
        "exercises": list(context.exercises),
    }
    if context.training_days:
        data["days"] = [_day(day) for day in context.training_days]
    if context.focus_exercise:
        data["focus"] = _entry(context.focus) if context.focus else {
            "exercise": context.focus_exercise,
            "date": context.focus_date.isoformat(),
            "sets": [],
        }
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
    if context.profile:
        data["profile"] = {**context.profile}
        if notes := context.profile.get("notes"):
            data["profile"]["notes"] = [{"n": n, **note} for n, note in enumerate(notes, 1)]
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


def convert(parsed: InterpretationModel) -> Interpretation:
    operations = []
    for op in parsed.operations:
        try:
            day = date.fromisoformat(op.date) if op.date else None
        except ValueError as exc:
            raise InterpreterError("model returned an invalid date") from exc
        operations.append(Operation(
            action=Action(op.action),
            exercise=_clean(op.exercise),
            date=day,
            sets=tuple(
                SetSpec(
                    position=item.position,
                    kg=item.kg,
                    reps=item.reps,
                    load=LoadKind(item.load) if item.load else None,
                    rir=item.rir,
                    note=_clean(item.note),
                    is_warmup=item.is_warmup,
                )
                for item in op.sets
            ),
            session_note=_clean(op.session_note),
            plan=_clean(op.plan),
            new_name=_clean(op.new_name),
        ))
    question = _clean(parsed.question)
    if question:
        # An unsure model saves nothing: the question comes first.
        options = tuple(o for o in (_clean(option) for option in parsed.options) if o)
        return Interpretation((), parsed.coach, question, options[:MAX_OPTIONS])
    return Interpretation(tuple(operations), parsed.coach, profile=_profile(parsed.profile))


class LlmInterpreter:
    def __init__(self, completions: ChatCompletions):
        self.completions = completions

    async def interpret(self, text: str, context: InterpretContext) -> Interpretation:
        payload = json.dumps(
            {"message": text, "context": serialize(context)}, ensure_ascii=False, allow_nan=False
        )
        try:
            choice = await self.completions.create(
                [
                    {"role": "system", "content": INTERPRETER_PROMPT},
                    {"role": "user", "content": payload},
                ],
                temperature=0,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "gym_message_v6", "strict": True, "schema": SCHEMA},
                },
            )
            if choice.get("finish_reason") not in (None, "stop"):
                raise ValueError("incomplete generation")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
            parsed = InterpretationModel.model_validate_json(content)
        except (GatewayError, ValidationError, ValueError, KeyError, TypeError) as exc:
            raise InterpreterError("could not interpret the message") from exc
        return convert(parsed)
