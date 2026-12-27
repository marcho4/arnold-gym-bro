from dataclasses import dataclass, field
from enum import StrEnum


class MessageIntent(StrEnum):
    # Journal CRUD & control
    JOURNAL_ADD = "journal_add"
    JOURNAL_SESSION_NOTE = "journal_session_note"
    JOURNAL_UPDATE = "journal_update"
    JOURNAL_DELETE = "journal_delete"
    JOURNAL_REPEAT = "journal_repeat"
    JOURNAL_SHOW_EXERCISE = "journal_show_exercise"
    JOURNAL_SHOW_DAY = "journal_show_day"
    JOURNAL_RENAME = "journal_rename"
    JOURNAL_UNDO = "journal_undo"
    CANCEL = "cancel"

    # Coach features
    COACH_PROGRESS = "coach_progress"
    COACH_PROGRAM = "coach_program"
    COACH_TECHNIQUE = "coach_technique"
    COACH_NUTRITION = "coach_nutrition"
    COACH_RECOVERY = "coach_recovery"
    COACH_PROFILE = "coach_profile"  # facts about the user: state, change, clear or show
    COACH_GENERAL = "coach_general"

    # Other
    MIXED = "mixed"
    UNCLEAR = "unclear"


class Certainty(StrEnum):
    HIGH = "high"   # safe to act on the classified intent
    LOW = "low"     # treat as UNCLEAR: fall back to the full interpreter


@dataclass(frozen=True)
class RouteContext:
    """The little the classifier needs; no journal data leaves the app on this path."""

    has_pending_question: bool = False
    pending_question: str | None = None
    coach_spoke_last: bool = False
    profile_open: bool = False      # the /profile card is what the user looks at


@dataclass(frozen=True)
class Classification:
    intent: MessageIntent
    certainty: Certainty
    confidence: float                               # the model's confidence, 0..1
    probabilities: dict[MessageIntent, float] = field(default_factory=dict)

    @property
    def actionable(self) -> MessageIntent:
        """The intent to act on: an unsure decision always falls back to UNCLEAR."""
        return self.intent if self.certainty is Certainty.HIGH else MessageIntent.UNCLEAR
