import json
import logging
import time
from typing import Annotated, Any, Literal, Union

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from ...application.ports import RouterError
from ...application.routing import (
    Certainty,
    Classification,
    MessageIntent,
    RouteContext,
)
from ...application.tracing import annotate
from .client import GatewayError, post

log = logging.getLogger(__name__)

JEV_TIMEOUT = httpx.Timeout(connect=5, read=8, write=10, pool=5)
DEFAULT_MODEL = "typesafe/jev-1.14"
MIN_CONFIDENCE = 0.8
MAX_MESSAGE = 2000
MAX_PENDING = 300


# Questions (request) and answers (response) of the Decisions API.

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


def _decisions_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/api/v1"):
        return base[:-len("/api/v1")] + "/api/alpha/decisions"
    if base.endswith("/v1"):
        return base[:-len("/v1")] + "/alpha/decisions"
    return base + "/api/alpha/decisions"


class SystemOne:
    """One call: unstructured state in, typed answers out. Content is never logged."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        model: str = DEFAULT_MODEL,
    ):
        self.client, self.url = client, _decisions_url(base_url)
        self.api_key, self.model = api_key, model

    async def ask(self, state: str, questions: dict[str, Question]) -> dict[str, Any]:
        started = time.perf_counter()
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
            body = response.json()
            answers = _ANSWERS.validate_python(body["answers"])
        except (ValueError, KeyError, TypeError, ValidationError) as exc:
            raise GatewayError("jev returned unusable answers") from exc
        missing = set(questions) - set(answers)
        if missing:
            raise GatewayError("jev skipped a question")
        ms = round((time.perf_counter() - started) * 1000)
        usage = body.get("usage") if isinstance(body, dict) else None
        input_tokens = usage.get("input_tokens") if isinstance(usage, dict) else None
        if input_tokens is None and isinstance(usage, dict):
            input_tokens = usage.get("prompt_tokens")
        output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
        if output_tokens is None and isinstance(usage, dict):
            output_tokens = usage.get("completion_tokens")
        annotate(model=self.model, tokens_in=input_tokens, tokens_out=output_tokens)
        log.info(
            "jev_call model=%s ms=%d input_tokens=%s output_tokens=%s",
            self.model,
            ms,
            input_tokens,
            output_tokens,
        )
        return answers


CLASSIFY_QUESTION = Choice(
    instructions=(
        "Сообщение пользователя Telegram-бота: дневник силовых тренировок и фитнес-тренер. "
        "Определи, к какому действию агента оно ближе всего относится. "
        "Если в одном сообщении есть и действие с дневником, и вопрос тренеру — выбирай mixed. "
        "Выбирай coach_general только если сообщение точно не относится ни к одной из узких "
        "категорий тренера (progress, program, technique, nutrition, recovery, profile)."
    ),
    criteria={
        MessageIntent.JOURNAL_ADD: (
            "Записать новые выполненные подходы, веса, повторы (возможно вместе с заметкой) "
            "или план на следующий раз («жим 60 на 12», «ещё один такой же», «в следующий раз 75»)."
        ),
        MessageIntent.JOURNAL_SESSION_NOTE: (
            "Записать заметку или комментарий к текущему упражнению/тренировке без новых подходов: "
            "впечатления от подходов без вопроса тренеру "
            "(«последние два подхода еле дожал», «сегодня шло тяжело»)."
        ),
        MessageIntent.JOURNAL_UPDATE: (
            "Исправить уже записанный подход, вес, повторы, разминку или заметку "
            "(«в последнем было 9», «не 70, а 75 во втором», «первый был разминочный»)."
        ),
        MessageIntent.JOURNAL_DELETE: (
            "Удалить конкретный подход или всю запись упражнения "
            "(«удали последний подход», «убери жим за сегодня»)."
        ),
        MessageIntent.JOURNAL_REPEAT: (
            "Повторить прошлую тренировку упражнения, возможно с мелкими правками "
            "(«как в прошлый раз», «то же самое, но в последнем 9»)."
        ),
        MessageIntent.JOURNAL_SHOW_EXERCISE: (
            "Показать историю или последнюю запись одного конкретного упражнения без изменений "
            "(«что я делал на жиме», «покажи тягу», просто название упражнения)."
        ),
        MessageIntent.JOURNAL_SHOW_DAY: (
            "Показать всю тренировку за конкретный день без оценки и советов "
            "(«что я делал вчера», «покажи прошлую тренировку», «тренировка в понедельник»)."
        ),
        MessageIntent.JOURNAL_RENAME: (
            "Переименовать упражнение или исправить его название во всей истории "
            "(«переименуй в жим лёжа», «назови упражнение тяга блока», "
            "«название неправильное, должно быть жим лёжа»)."
        ),
        MessageIntent.JOURNAL_UNDO: (
            "Отменить последнее сохранённое действие бота в целом — откатить то, что только что "
            "записали, изменили или удалили («отмени», «верни как было», «убери то что только что записал»)."
        ),
        MessageIntent.CANCEL: (
            "Отказ отвечать на открытый уточняющий вопрос бота («не надо», «забудь», «отмена»). "
            "Только если bot_question_open=true."
        ),
        MessageIntent.COACH_PROGRESS: (
            "Запрос тренеру оценить конкретную тренировку или проанализировать прогресс, объём, "
            "рекорды, динамику, застой или плато («как прошла неделя?», «как тебе вчерашняя "
            "тренировка?», «растёт ли жим?», «почему застой в жиме?», «пора повышать вес?»)."
        ),
        MessageIntent.COACH_PROGRAM: (
            "Просьба составить, изменить или обсудить программу тренировок, сплит или план "
            "прогрессии («составь программу на 3 дня», «что делать завтра на спину?»)."
        ),
        MessageIntent.COACH_TECHNIQUE: (
            "Вопрос тренеру о технике выполнения упражнения, хвате, амплитуде или замене "
            "упражнения («как правильно делать румынскую тягу?», «чем заменить жим?»)."
        ),
        MessageIntent.COACH_NUTRITION: (
            "Вопрос тренеру о питании, калориях, БЖУ, рационе или добавках "
            "(«сколько белка мне нужно?», «стоит ли пить креатин?»)."
        ),
        MessageIntent.COACH_RECOVERY: (
            "Вопрос тренеру о текущем восстановлении, сне, усталости, перетрене "
            "или разгрузочной неделе / делоаде («сколько отдыхать между тренировками?», "
            "«не выспался, идти ли в зал?», «нужна ли разгрузочная неделя?»)."
        ),
        MessageIntent.COACH_PROFILE: (
            "Сообщить, исправить, удалить или показать данные о себе в профиле: вес тела, рост, "
            "возраст, цель, опыт, доступное оборудование, график "
            "и просьбы что-то о себе запомнить («я вешу 82», «моя цель — "
            "набрать массу», «запомни: тренируюсь по утрам», «удали мой вес из "
            "профиля», «что ты обо мне знаешь?»). "
            "Вес снаряда в подходе сюда не относится. Если profile_open=true, открыта карточка "
            "данных о себе: короткие «вес 82», «180», «27 лет» — это ответы для неё."
        ),
        MessageIntent.COACH_GENERAL: (
            "Приветствие, благодарность, мотивация, короткое согласие/реплика в диалоге с тренером "
            "или общий организационный вопрос про зал, не попадающий в узкие категории тренера."
        ),
        MessageIntent.MIXED: (
            "И действие с дневником (запись/правка/показ), и вопрос тренеру в одном сообщении "
            "(«жим 60 на 10, пора повышать вес?»)."
        ),
        MessageIntent.UNCLEAR: (
            "Бессмыслица, обрывок фразы, опечатка без смысла или тема, не связанная с тренировками."
        ),
    },
)


class JevClassifier:
    """Implements the MessageClassifier port with a single Jev choice question."""

    def __init__(self, jev: SystemOne, min_confidence: float = MIN_CONFIDENCE):
        self.jev, self.min_confidence = jev, min_confidence

    @staticmethod
    def _state(text: str, context: RouteContext) -> str:
        state = {
            "message": text[:MAX_MESSAGE],
            "bot_question_open": context.has_pending_question,
            "bot_question": (context.pending_question or "")[:MAX_PENDING] or None,
            "coach_spoke_last": context.coach_spoke_last,
        }
        if context.profile_open:
            state["profile_open"] = True
        return json.dumps(state, ensure_ascii=False)

    async def classify(self, text: str, context: RouteContext) -> Classification:
        state = self._state(text, context)
        try:
            answer = (await self.jev.ask(state, {"intent": CLASSIFY_QUESTION}))["intent"]
            if not isinstance(answer, ChoiceAnswer):
                raise ValueError("expected a choice")
            intent = MessageIntent(answer.choice)
        except (GatewayError, ValueError) as exc:
            raise RouterError("could not classify the message") from exc
        probabilities = {
            MessageIntent(key): value for key, value in answer.probabilities.items()
            if key in MessageIntent._value2member_map_
        }
        certain = answer.confidence >= self.min_confidence
        # Cancelling without an open question means nothing; let the interpreter look.
        if intent is MessageIntent.CANCEL and not context.has_pending_question:
            certain = False
        return Classification(
            intent=intent,
            certainty=Certainty.HIGH if certain else Certainty.LOW,
            confidence=answer.confidence,
            probabilities=probabilities,
        )
