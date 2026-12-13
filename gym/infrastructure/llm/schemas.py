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
    action: Literal["add", "update", "delete", "repeat", "show", "day", "undo"]
    exercise: str | None
    date: str | None = Field(description="YYYY-MM-DD; null = today or the focus date")
    sets: list[SetModel]
    session_note: str | None
    plan: str | None


class InterpretationModel(_Model):
    operations: list[OperationModel]
    coach: bool
    question: str | None
    options: list[str]


class HistoryQueryArgs(_Model):
    start_date: date
    end_date: date
    exercise: str | None = Field(max_length=200, description="exact exercise name or null")
    offset: int = Field(ge=0, le=10000)


class ProfileArgs(_Model):
    """Only facts the user stated explicitly; null keeps the stored value."""

    goal: str | None = Field(max_length=1000)
    age: int | None = Field(ge=1, le=120)
    height_cm: float | None = Field(gt=0, le=300, allow_inf_nan=False)
    weight_kg: float | None = Field(gt=0, le=700, allow_inf_nan=False)
    sex: str | None = Field(max_length=100)
    experience: str | None = Field(max_length=1000)
    days_per_week: int | None = Field(ge=1, le=7)
    session_minutes: int | None = Field(ge=1, le=600)
    equipment: str | None = Field(max_length=2000)
    limitations: str | None = Field(max_length=2000)
    diet_preferences: str | None = Field(max_length=2000)
    activity_level: str | None = Field(max_length=1000)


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
