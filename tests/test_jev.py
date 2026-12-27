import json
import logging

import httpx
import pytest

from gym.application.ports import RouterError
from gym.application.routing import Certainty, MessageIntent, RouteContext
from gym.infrastructure.llm.jev import JevClassifier, SystemOne


def jev(*responses):
    queue, seen = list(responses), []

    def handle(request):
        seen.append(request)
        return queue.pop(0)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return JevClassifier(SystemOne(client, "https://gw.test/api/v1/", "key", "jev-test")), seen


def choice(key, confidence=0.95, **probabilities):
    return httpx.Response(200, json={
        "model": "jev-test",
        "answers": {"intent": {"type": "choice", "choice": key, "confidence": confidence,
                               "probabilities": probabilities or {key: confidence}}},
        "usage": {"input_tokens": 120, "output_tokens": 0},
    })


async def test_classifies_intent_and_sends_typed_request():
    classifier, seen = jev(
        choice("coach_progress", 0.93, coach_progress=0.93, journal_add=0.05, junk=0.02)
    )
    result = await classifier.classify(
        "как мне увеличить жим?", RouteContext(coach_spoke_last=True)
    )

    assert result.intent is MessageIntent.COACH_PROGRESS
    assert result.certainty is Certainty.HIGH
    assert result.actionable is MessageIntent.COACH_PROGRESS
    assert result.probabilities == {
        MessageIntent.COACH_PROGRESS: 0.93,
        MessageIntent.JOURNAL_ADD: 0.05,
    }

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
    question = body["questions"]["intent"]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {intent.value for intent in MessageIntent}


async def test_low_confidence_falls_back_to_unclear():
    classifier, _ = jev(choice("coach_nutrition", 0.55))
    result = await classifier.classify("жим 60", RouteContext())
    assert result.certainty is Certainty.LOW
    assert result.actionable is MessageIntent.UNCLEAR


async def test_cancel_without_open_question_is_not_trusted():
    classifier, _ = jev(choice("cancel", 0.99), choice("cancel", 0.99))
    assert (await classifier.classify("нет", RouteContext())).actionable is MessageIntent.UNCLEAR
    opened = RouteContext(has_pending_question=True, pending_question="Какое упражнение?")
    assert (await classifier.classify("нет", opened)).actionable is MessageIntent.CANCEL


@pytest.mark.parametrize("response", [
    httpx.Response(400, json={"error": "bad"}),
    httpx.Response(200, json={"answers": {}}),
    httpx.Response(200, json={"answers": {"intent": {"type": "choice", "choice": "dance",
                                                     "confidence": 0.9}}}),
    httpx.Response(200, json={"answers": {"intent": {"type": "noul", "noul": 0.9}}}),
    httpx.Response(200, text="not json"),
])
async def test_unusable_responses_raise_router_error(response):
    classifier, _ = jev(response)
    with pytest.raises(RouterError):
        await classifier.classify("жим 60 на 10", RouteContext())


async def test_an_open_profile_card_is_mentioned_only_when_open():
    classifier, seen = jev(choice("coach_profile"), choice("journal_add"))
    await classifier.classify("вес 82", RouteContext(profile_open=True))
    await classifier.classify("82 на 10", RouteContext())
    first, second = (json.loads(json.loads(r.content)["state"]) for r in seen)
    assert first["profile_open"] is True and "profile_open" not in second


async def test_system_one_logs_usage_without_leaking_user_text(caplog):
    classifier, _ = jev(choice("journal_add", 0.96))
    with caplog.at_level(logging.INFO, logger="gym.infrastructure.llm.jev"):
        result = await classifier.classify("секретный жим 100 на 5", RouteContext())

    assert result.intent is MessageIntent.JOURNAL_ADD
    logs = [rec.getMessage() for rec in caplog.records if rec.name == "gym.infrastructure.llm.jev"]
    assert len(logs) == 1
    assert "jev_call model=jev-test" in logs[0]
    assert "input_tokens=120 output_tokens=0" in logs[0]
    assert "секретный" not in logs[0] and "key" not in logs[0]
