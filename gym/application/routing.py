from dataclasses import dataclass, field
from enum import StrEnum


class Route(StrEnum):
    JOURNAL = "journal"    # record, fix, delete or show workouts → full interpreter
    COACH = "coach"        # only a question or chat for the coach → skip the interpreter
    MIXED = "mixed"        # a workout and a coach question together → full interpreter
    UNDO = "undo"          # take back the latest change («отмени последнее»)
    CANCEL = "cancel"      # drop the open question («не надо», «забудь»)
    UNCLEAR = "unclear"    # noise or not about training → full interpreter decides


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
