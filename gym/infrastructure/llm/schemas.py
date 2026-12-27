from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LoadName = Literal["kg", "kg_per_hand", "kg_per_side", "bodyweight"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetModel(_Model):
    position: int | None = Field(description="1-based recorded set, -1 = last; null for new sets")
    kg: float | None
    reps: int | None
    load: LoadName | None
    rir: int | None = Field(description="reps in reserve, 0..10")
    note: str | None
    is_warmup: bool | None = Field(
        description="true if warmup set, false if working set; null if unchanged in update/repeat"
    )


class OperationModel(_Model):
    action: Literal["add", "update", "delete", "repeat", "show", "day", "undo", "rename"]
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = today or the focus date")
    sets: list[SetModel]
    session_note: str | None
    plan: str | None
    new_name: str | None = Field(
        default=None, description="rename only: the new exercise name; else null"
    )


class ProfileFacts(_Model):
    """Facts the user stated explicitly; null keeps the stored value.

    Bounds are checked by the domain, so a slip is explained instead of failing the message.
    """

    goal: str | None
    age: int | None = Field(description="full years, as stated")
    birth_year: int | None = Field(
        default=None, description="year of birth when stated instead of the age; never the date"
    )
    height_cm: float | None
    weight_kg: float | None = Field(description="current body weight, never a barbell")
    sex: Literal["мужской", "женский"] | None
    experience: str | None
    days_per_week: int | None
    session_minutes: int | None
    equipment: str | None
    diet_preferences: str | None
    activity_level: str | None


class ProfileArgs(ProfileFacts):
    """The coach's update_profile tool."""

    note: str | None = Field(
        default=None, description="a fact the user asked to remember that fits no other field"
    )


ClearName = Literal[
    "goal", "age", "height_cm", "weight_kg", "sex", "experience", "days_per_week",
    "session_minutes", "equipment", "diet_preferences", "activity_level",
    "notes", "all",
]


class ProfileModel(ProfileFacts):
    show: bool = Field(description="true when the user asks to see what is saved about them")
    add_notes: list[str]
    remove_notes: list[int] = Field(description="numbers n of the notes to delete")
    clear: list[ClearName]


class InterpretationModel(_Model):
    operations: list[OperationModel]
    coach: bool
    question: str | None
    options: list[str]
    profile: ProfileModel | None = Field(
        default=None, description="facts about the user themselves; null when there are none"
    )


class AddSetModel(_Model):
    kg: float | None
    reps: int | None
    load: LoadName | None
    rir: int | None = Field(description="reps in reserve, 0..10")
    note: str | None
    is_warmup: bool = Field(description="true if explicitly warmup, else false")


class AddOperationModel(_Model):
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = today or the focus date")
    sets: list[AddSetModel]
    session_note: str | None
    plan: str | None


class AddInterpretModel(_Model):
    operations: list[AddOperationModel]
    coach: bool
    question: str | None
    options: list[str]


class EditOperationModel(_Model):
    action: Literal["update", "delete", "add"]
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = today or the focus date")
    sets: list[SetModel]
    session_note: str | None
    plan: str | None


class EditInterpretModel(_Model):
    operations: list[EditOperationModel]
    coach: bool
    question: str | None
    options: list[str]


class RepeatInterpretModel(_Model):
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = today")
    sets: list[SetModel]
    coach: bool
    question: str | None
    options: list[str]


class ShowDayInterpretModel(_Model):
    date: str | None = Field(description="YYYY-MM-DD; null = today")
    coach: bool
    question: str | None
    options: list[str]


class ShowExerciseInterpretModel(_Model):
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = latest or today")
    coach: bool
    question: str | None
    options: list[str]


class RenameInterpretModel(_Model):
    exercise: str | None
    new_name: str | None
    question: str | None
    options: list[str]


class ProfileInterpretModel(_Model):
    profile: ProfileModel | None
    coach: bool
    question: str | None
    options: list[str]


class HistoryQueryArgs(_Model):
    start_date: date
    end_date: date
    exercise: str | None = Field(max_length=200, description="exact exercise name or null")
    offset: int = Field(ge=0, le=10000)


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Strict structured outputs need every property required and no extras."""
    schema = model.model_json_schema()

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            # Length limits are checked by pydantic; some providers reject them in schemas.
            for key in ("default", "title", "maxLength", "minLength"):
                if not isinstance(node.get(key), dict):
                    node.pop(key, None)
            if node.get("type") == "object":
                node["required"] = list(node.get("properties", {}))
                node["additionalProperties"] = False
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema
