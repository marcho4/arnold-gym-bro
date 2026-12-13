import json
from typing import Annotated, Any, Literal, Union

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ...application.ports import RouterError
from ...application.routing import Certainty, Route, RouteContext, RouteDecision
from .client import GatewayError, post

JEV_TIMEOUT = httpx.Timeout(connect=5, read=10, write=10, pool=5)
DEFAULT_MODEL = "typesafe/jev-1.14"
MIN_CONFIDENCE = 0.8
MAX_MESSAGE = 2000
MAX_PENDING = 300


# Questions (request) and answers (response) of the System One API.

class Choice(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str]          # option key -> what it means (up to 255)


class Noul(BaseModel):
    type: Literal["noul"] = "noul"
    instructions: str


class Score(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]               # ordered rubric, lowest first


Question = Union[Choice, Noul, Score]


class ChoiceAnswer(BaseModel):
    type: Literal["choice"]
    choice: str
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float] = {}


class NoulAnswer(BaseModel):
    type: Literal["noul"]
    noul: float = Field(ge=0, le=1)   # probability of «yes»


class ScoreAnswer(BaseModel):
    type: Literal["score"]
    score: float                      # position in the rubric, may fall between levels
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float] = {}


Answer = Annotated[Union[ChoiceAnswer, NoulAnswer, ScoreAnswer], Field(discriminator="type")]
_ANSWERS = TypeAdapter(dict[str, Answer])


class SystemOne:
    """One call: unstructured state in, typed answers out. Content is never logged."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str = DEFAULT_MODEL,
    ):
        self.client, self.url = client, base_url.rstrip("/") + "/systemone"
        self.api_key, self.model = api_key, model

    async def ask(self, state: str, questions: dict[str, Question]) -> dict[str, Any]:
        response = await post(
            self.client,
            self.url,
            self.api_key,
            timeout=JEV_TIMEOUT,
            json={
                "model": self.model,
                "state": state,
                "questions": {name: q.model_dump() for name, q in questions.items()},
            },
        )
        try:
            answers = _ANSWERS.validate_python(response.json()["answers"])
        except (ValueError, KeyError, TypeError, ValidationError) as exc:
            raise GatewayError("jev returned unusable answers") from exc
        missing = set(questions) - set(answers)
        if missing:
            raise GatewayError("jev skipped a question")
        return answers


ROUTE_QUESTION = Choice(
    instructions=(
        "Сообщение пользователя Telegram-бота: дневник силовых тренировок и фитнес-тренер. "
        "Куда его направить? Если сомневаешься между journal и mixed — выбирай mixed."
    ),
    criteria={
        Route.JOURNAL: (
            "Записать, исправить, удалить или показать тренировку: подходы, веса, повторы, "
            "упражнения, заметки, план, «покажи вчера», «что я делал в понедельник». "
            "Также ответ на открытый вопрос бота про упражнение или подходы."
        ),
        Route.COACH: (
            "Только вопрос или разговор с тренером: совет, программа, техника, питание, "
            "самочувствие, анализ прогресса. Ничего не нужно записывать в дневник."
        ),
        Route.MIXED: "И запись тренировки, и вопрос тренеру в одном сообщении.",
        Route.UNDO: "Отменить последнее сохранённое изменение: «отмени», «верни как было».",
        Route.CANCEL: (
            "Отказ отвечать на открытый вопрос бота: «не надо», «забудь», «отмена». "
            "Только если вопрос бота действительно открыт."
        ),
        Route.UNCLEAR: "Бессмыслица, не про тренировки, или непонятно, что нужно.",
    },
)


class JevRouter:
    """Implements the Router port with a single Jev choice question."""

    def __init__(self, jev: SystemOne, min_confidence: float = MIN_CONFIDENCE):
        self.jev, self.min_confidence = jev, min_confidence

    async def route(self, text: str, context: RouteContext) -> RouteDecision:
        state = json.dumps(
            {
                "message": text[:MAX_MESSAGE],
                "bot_question_open": context.has_pending_question,
                "bot_question": (context.pending_question or "")[:MAX_PENDING] or None,
                "coach_spoke_last": context.coach_spoke_last,
            },
            ensure_ascii=False,
        )
        try:
            answer = (await self.jev.ask(state, {"route": ROUTE_QUESTION}))["route"]
            if not isinstance(answer, ChoiceAnswer):
                raise ValueError("expected a choice")
            route = Route(answer.choice)
        except (GatewayError, ValueError) as exc:
            raise RouterError("could not route the message") from exc
        probabilities = {
            Route(key): value for key, value in answer.probabilities.items()
            if key in Route._value2member_map_
        }
        certain = answer.confidence >= self.min_confidence
        # Cancelling without an open question means nothing; let the interpreter look.
        if route is Route.CANCEL and not context.has_pending_question:
            certain = False
        return RouteDecision(
            route=route,
            certainty=Certainty.HIGH if certain else Certainty.LOW,
            confidence=answer.confidence,
            probabilities=probabilities,
        )
