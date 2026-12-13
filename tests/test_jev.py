import json

import httpx
import pytest

from gym.application.ports import RouterError
from gym.application.routing import Certainty, MessageIntent, Route, RouteContext
from gym.infrastructure.llm.jev import JevRouter, SystemOne


def jev(*responses):
    queue, seen = list(responses), []

    def handle(request):
        seen.append(request)
        return queue.pop(0)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return JevRouter(SystemOne(client, "https://gw.test/api/v1/", "key", "jev-test")), seen


def choice(key, confidence=0.95, *, name="route", **probabilities):
    return httpx.Response(200, json={
        "model": "jev-test",
        "answers": {name: {"type": "choice", "choice": key, "confidence": confidence,
                           "probabilities": probabilities or {key: confidence}}},
        "usage": {"input_tokens": 120, "output_tokens": 0},
    })


async def test_routes_coach_question_and_sends_typed_request():
    router, seen = jev(choice("coach", 0.93, coach=0.93, journal=0.05, junk=0.02))
    decision = await router.route("как мне увеличить жим?", RouteContext(coach_spoke_last=True))

    assert decision.route is Route.COACH
    assert decision.certainty is Certainty.HIGH
    assert decision.actionable is Route.COACH
    assert decision.probabilities == {Route.COACH: 0.93, Route.JOURNAL: 0.05}

    request = seen[0]
    assert str(request.url) == "https://gw.test/api/alpha/decisions"
    assert request.headers["Authorization"] == "Bearer key"
    body = json.loads(request.content)
    assert body["model"] == "jev-test"
    assert json.loads(body["state"]) == {
        "message": "как мне увеличить жим?",
        "bot_question_open": False,
        "bot_question": None,
        "coach_spoke_last": True,
    }
    question = body["questions"]["route"]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {r.value for r in Route}


async def test_low_confidence_falls_back_to_interpreter():
    router, _ = jev(choice("coach", 0.55))
    decision = await router.route("жим 60", RouteContext())
    assert decision.certainty is Certainty.LOW
    assert decision.actionable is Route.UNCLEAR


async def test_cancel_without_open_question_is_not_trusted():
    router, _ = jev(choice("cancel", 0.99), choice("cancel", 0.99))
    assert (await router.route("нет", RouteContext())).actionable is Route.UNCLEAR
    opened = RouteContext(has_pending_question=True, pending_question="Какое упражнение?")
    assert (await router.route("нет", opened)).actionable is Route.CANCEL


@pytest.mark.parametrize("response", [
    httpx.Response(400, json={"error": "bad"}),
    httpx.Response(200, json={"answers": {}}),
    httpx.Response(200, json={"answers": {"route": {"type": "choice", "choice": "dance",
                                                    "confidence": 0.9}}}),
    httpx.Response(200, json={"answers": {"route": {"type": "noul", "noul": 0.9}}}),
    httpx.Response(200, text="not json"),
])
async def test_unusable_responses_raise_router_error(response):
    router, _ = jev(response)
    with pytest.raises(RouterError):
        await router.route("жим 60 на 10", RouteContext())


async def test_classifies_intent_and_sends_all_criteria():
    router, seen = jev(
        choice("journal_add", 0.96, name="intent", journal_add=0.96, mixed=0.03, unknown=0.01)
    )
    result = await router.classify("жим лёжа 60 на 12", RouteContext())

    assert result.intent is MessageIntent.JOURNAL_ADD
    assert result.certainty is Certainty.HIGH
    assert result.actionable is MessageIntent.JOURNAL_ADD
    assert result.probabilities == {
        MessageIntent.JOURNAL_ADD: 0.96,
        MessageIntent.MIXED: 0.03,
    }
    question = json.loads(seen[0].content)["questions"]["intent"]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {intent.value for intent in MessageIntent}


async def test_classify_cancel_requires_open_question():
    router, _ = jev(choice("cancel", 0.99, name="intent"), choice("cancel", 0.99, name="intent"))
    assert (await router.classify("отмена", RouteContext())).actionable is MessageIntent.UNCLEAR
    opened = RouteContext(has_pending_question=True, pending_question="Сколько повторов?")
    assert (await router.classify("отмена", opened)).actionable is MessageIntent.CANCEL
