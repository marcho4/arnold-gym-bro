from dataclasses import dataclass, field
from enum import StrEnum


class Route(StrEnum):
    JOURNAL = "journal"    # record, fix, delete or show workouts → full interpreter
    COACH = "coach"        # only a question or chat for the coach → skip the interpreter
    MIXED = "mixed"        # a workout and a coach question together → full interpreter
    UNDO = "undo"          # take back the latest change («отмени последнее»)
    CANCEL = "cancel"      # drop the open question («не надо», «забудь»)
    UNCLEAR = "unclear"    # noise or not about training → full interpreter decides


class MessageIntent(StrEnum):
    # Journal CRUD & control
    JOURNAL_ADD = "journal_add"
    JOURNAL_SESSION_NOTE = "journal_session_note"
    JOURNAL_UPDATE = "journal_update"
    JOURNAL_DELETE = "journal_delete"
    JOURNAL_REPEAT = "journal_repeat"
    JOURNAL_SHOW_EXERCISE = "journal_show_exercise"
    JOURNAL_SHOW_DAY = "journal_show_day"
    JOURNAL_UNDO = "journal_undo"
    CANCEL = "cancel"

    # Coach features
    COACH_PROGRESS = "coach_progress"
    COACH_PROGRAM = "coach_program"
    COACH_TECHNIQUE = "coach_technique"
    COACH_NUTRITION = "coach_nutrition"
    COACH_RECOVERY = "coach_recovery"
    COACH_PROFILE = "coach_profile"
    COACH_GENERAL = "coach_general"

    # Other
    MIXED = "mixed"
    UNCLEAR = "unclear"


class Certainty(StrEnum):
    HIGH = "high"   # safe to act on the route
    LOW = "low"     # treat as UNCLEAR: fall back to the full interpreter


@dataclass(frozen=True)
class RouteContext:
    """The little the router needs; no journal data leaves the app on this path."""

    has_pending_question: bool = False
    pending_question: str | None = None
    coach_spoke_last: bool = False


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    certainty: Certainty
    confidence: float                               # the model's confidence, 0..1
    probabilities: dict[Route, float] = field(default_factory=dict)

    @property
    def actionable(self) -> Route:
        """The route to follow: an unsure decision always means the full interpreter."""
        return self.route if self.certainty is Certainty.HIGH else Route.UNCLEAR


@dataclass(frozen=True)
class Classification:
    intent: MessageIntent
    certainty: Certainty
    confidence: float                               # the model's confidence, 0..1
    probabilities: dict[MessageIntent, float] = field(default_factory=dict)

    @property
    def actionable(self) -> MessageIntent:
        return self.intent if self.certainty is Certainty.HIGH else MessageIntent.UNCLEAR
