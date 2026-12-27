from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any


@dataclass
class Focus:
    """The exercise and date that implicit references («ещё 70 на 8») point at."""

    exercise_id: int
    date: date
    set_on: date  # the local day the focus was chosen; it expires with that day


@dataclass
class Pending:
    """A question the bot asked and is waiting to be answered."""

    id: str
    messages: list[str]
    question: str
    options: list[str]
    created_on: date
    # Exercise choice: operations wait for the user to pick one of ``choice_ids``.
    operations: list[dict[str, Any]] = field(default_factory=list)
    choice_index: int | None = None
    choice_ids: list[int | None] = field(default_factory=list)
    new_name: str | None = None
    # Renaming: the answer is the new name of this exercise.
    rename_id: int | None = None
    # A ProfilePatch from the same message, saved together with the operations.
    profile: dict[str, Any] | None = None


@dataclass
class ChatState:
    focus: Focus | None = None
    pending: Pending | None = None
    live_message_id: int | None = None
    coach_spoke_last: bool = False
    profile_on: date | None = None  # the day /profile was opened, while it is the last card

    def for_day(self, today: date) -> "ChatState":
        """Drop a focus chosen on an earlier day and questions older than a day."""
        focus = self.focus if self.focus and self.focus.set_on == today else None
        pending = self.pending
        if pending and pending.created_on < today - timedelta(days=1):
            pending = None
        profile_on = self.profile_on if self.profile_on == today else None
        return ChatState(
            focus, pending, self.live_message_id, self.coach_spoke_last, profile_on
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.focus:
            data["focus"].update(
                date=self.focus.date.isoformat(), set_on=self.focus.set_on.isoformat()
            )
        if self.pending:
            data["pending"]["created_on"] = self.pending.created_on.isoformat()
        data["profile_on"] = self.profile_on.isoformat() if self.profile_on else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ChatState":
        data = data or {}
        focus = data.get("focus")
        pending = data.get("pending")
        return cls(
            focus=Focus(
                exercise_id=focus["exercise_id"],
                date=date.fromisoformat(focus["date"]),
                set_on=date.fromisoformat(focus["set_on"]),
            ) if focus else None,
            pending=Pending(
                **{**pending, "created_on": date.fromisoformat(pending["created_on"])}
            ) if pending else None,
            live_message_id=data.get("live_message_id"),
            coach_spoke_last=bool(data.get("coach_spoke_last")),
            profile_on=date.fromisoformat(data["profile_on"]) if data.get("profile_on") else None,
        )
