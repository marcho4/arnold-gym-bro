"""The share picture without a database: records, the phrase and the drawing."""

import asyncio
import io
import json
from datetime import date, timedelta

import httpx
import pytest
from PIL import Image

from gym.application.ports import HypeContext, HypeError
from gym.application.share import (
    PLAIN_PHRASES,
    RECORD_PHRASES,
    ShareCard,
    ShareService,
    fallback_phrase,
)
from gym.domain.records import DayTotals, Record, RecordKind, day_totals, find_records
from gym.domain.workout import Entry, Exercise, LoadKind, WorkoutSet
from gym.infrastructure.llm.client import ChatCompletions
from gym.infrastructure.llm.hype import MAX_PHRASE, LlmHypeWriter, clean_phrase
from gym.presentation.share.image import H, W, draw

DAY = date(2026, 12, 27)
BENCH = Exercise(1, "Жим лёжа")
BW = LoadKind.BODYWEIGHT


def w(kg, reps, load=LoadKind.KG, warmup=False) -> WorkoutSet:
    return WorkoutSet(reps=reps, load=load, kg=None if load is BW else kg, is_warmup=warmup)


def entry(day: date, *sets: WorkoutSet, exercise=BENCH, deleted=False) -> Entry:
    return Entry(exercise, day, list(sets), deleted=deleted)


def records(today: list[WorkoutSet], *weeks_ago: list[WorkoutSet], extra=()) -> list[Record]:
    """Records of ``today``; each following list is one session a week earlier than the last."""
    day = entry(DAY, *today)
    earlier = [entry(DAY - timedelta(weeks=i), *sets) for i, sets in enumerate(weeks_ago, 1)]
    # The day itself and later days are in the history too: they must not count.
    later = entry(DAY + timedelta(days=1), w(200, 1))
    return find_records([day], {BENCH.id: [*earlier, *extra, day, later]})


# Records.


def test_heavier_than_ever_is_a_weight_record():
    assert records([w(70, 10), w(80, 8), w(80, 6)], [w(75, 8), w(75, 6)], [w(70, 10)]) == [
        Record("Жим лёжа", RecordKind.WEIGHT, LoadKind.KG, 80, 8, 75, 8)
    ]


def test_more_reps_at_a_weight_is_a_reps_record_unless_a_heavier_set_had_more():
    assert records([w(75, 10)], [w(75, 8)], [w(80, 5)]) == [
        Record("Жим лёжа", RecordKind.REPS, LoadKind.KG, 75, 10, 75, 8)
    ]
    assert records([w(75, 10)], [w(80, 12)]) == []


def test_bodyweight_record_is_the_most_reps_in_a_set():
    assert records([w(None, 15, BW), w(None, 12, BW)], [w(None, 12, BW)]) == [
        Record("Жим лёжа", RecordKind.REPS, BW, None, 15, None, 12)
    ]


def test_warmups_count_on_neither_side():
    assert records([w(100, 3, warmup=True), w(70, 5)], [w(75, 5)]) == []
    assert records([w(80, 5)], [w(90, 3, warmup=True), w(75, 5)]) == [
        Record("Жим лёжа", RecordKind.WEIGHT, LoadKind.KG, 80, 5, 75, 5)
    ]


def test_no_record_without_history_of_the_same_load_kind_or_for_an_equal_result():
    assert records([w(80, 8)]) == []
    assert records([w(20, 10, LoadKind.PER_HAND)], [w(40, 10)]) == []
    assert records([w(80, 8)], [w(80, 8)]) == []


def test_deleted_entries_are_not_history():
    deleted = entry(DAY - timedelta(days=3), w(100, 5), deleted=True)
    assert records([w(80, 8)], [w(75, 8)], extra=[deleted]) == [
        Record("Жим лёжа", RecordKind.WEIGHT, LoadKind.KG, 80, 8, 75, 8)
    ]


def test_one_record_per_exercise_and_the_weight_record_wins():
    found = records([w(80, 5), w(None, 20, BW)], [w(75, 5), w(None, 15, BW)])
    assert [record.kind for record in found] == [RecordKind.WEIGHT]


def test_day_totals_count_working_sets_only():
    squat = Exercise(2, "Присед")
    note_only = Entry(Exercise(3, "Растяжка"), DAY, [], session_note="ок")
    day = [
        entry(DAY, w(40, 12, warmup=True), w(70, 10), w(70, 8)),
        entry(DAY, w(100, 5), exercise=squat),
        note_only,
    ]
    assert day_totals(day) == DayTotals(exercises=2, working_sets=3, repetitions=23)


# The phrase.


def test_fallback_phrase_is_stable_and_fits_the_day():
    assert fallback_phrase(DAY, True) in RECORD_PHRASES
    assert fallback_phrase(DAY, False) in PLAIN_PHRASES
    assert fallback_phrase(DAY, True) == fallback_phrase(DAY, True)
    assert all(len(phrase) <= MAX_PHRASE for phrase in RECORD_PHRASES + PLAIN_PHRASES)


def test_clean_phrase_keeps_what_the_fonts_draw():
    assert clean_phrase("  «Жим 80. 🔥 Гриф уже боится!» ") == "Жим 80. Гриф уже боится!"
    assert clean_phrase("+5 кг × 8 — №1") == "+5 кг × 8 — №1"
    for bad in ("🔥💪", "12 / 34", "а" * (MAX_PHRASE + 1)):
        with pytest.raises(HypeError):
            clean_phrase(bad)


CONTEXT = HypeContext(
    date=DAY, weekday="воскресенье", training_number=47,
    totals={"exercises": 1, "working_sets": 2, "repetitions": 16},
    records=[{"exercise": "Жим лёжа", "kind": "weight", "kg": 80, "reps": 8}],
    exercises=[{"exercise": "Жим лёжа", "sets": [{"kg": 80, "reps": 8, "load_kind": "kg"}]}],
)


def gateway(*responses):
    seen = []

    def handle(request):
        seen.append(request)
        return responses[len(seen) - 1]

    return httpx.AsyncClient(transport=httpx.MockTransport(handle)), seen


def completion(content, finish="stop"):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    )


async def test_hype_writer_asks_for_a_strict_phrase_with_the_day_only():
    client, seen = gateway(completion(json.dumps({"phrase": "Жим 80. Гриф уже боится 💪"})))
    async with client:
        phrase = await LlmHypeWriter(ChatCompletions(client, "http://x", "", "m")).phrase(CONTEXT)
    assert phrase == "Жим 80. Гриф уже боится"
    body = json.loads(seen[0].content)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["phrase"]
    day = json.loads(body["messages"][1]["content"])
    assert day["records"][0]["exercise"] == "Жим лёжа" and day["training_number"] == 47


@pytest.mark.parametrize("response", [
    httpx.Response(400, json={"error": "bad"}),
    completion("not json"),
    completion(json.dumps({"phrase": "Жим"}), finish="length"),
    completion(json.dumps({"phrase": "🔥🔥🔥"})),
])
async def test_unusable_phrases_raise_hype_error(response):
    client, _ = gateway(response)
    async with client:
        with pytest.raises(HypeError):
            await LlmHypeWriter(ChatCompletions(client, "http://x", "", "m")).phrase(CONTEXT)


async def test_a_slow_or_failing_model_gets_a_template_phrase():
    class Slow:
        async def phrase(self, context):
            await asyncio.sleep(5)

    class Failing:
        async def phrase(self, context):
            raise HypeError("down")

    for writer in (Slow(), Failing()):
        service = ShareService(None, writer, timeout=0.01)
        assert await service._phrase(CONTEXT, True) == fallback_phrase(DAY, True)


# The drawing.


def _card(records=(), phrase="Жим 80. Гриф уже боится", day=DAY, totals=DayTotals(5, 18, 142)):
    return ShareCard(day, DAY, 47, totals, tuple(records), phrase)


LONG = "Жим гантелей на наклонной скамье под углом тридцать градусов"
MANY = [
    Record(LONG, RecordKind.WEIGHT, LoadKind.PER_HAND, 32.5, 10, 30, 10),
    Record("Жим ногами", RecordKind.REPS, LoadKind.PER_SIDE, 60, 15, 60, 12),
    Record("Присед", RecordKind.WEIGHT, LoadKind.KG, 142.5, 3, 140, 2),
    Record("Подтягивания", RecordKind.REPS, BW, None, 20, None, 18),
    Record("Тяга", RecordKind.WEIGHT, LoadKind.KG, 999.5, 1000, 990, 1),
    Record("Бицепс", RecordKind.WEIGHT, LoadKind.KG, 45, 8, 40, 8),
]


@pytest.mark.parametrize("card", [
    _card(MANY[:1]),
    _card(MANY, phrase="Пять рекордов за вечер — железо подало заявление на увольнение"),
    _card(phrase="Диван сегодня скучал зря", totals=DayTotals(12, 140, 123456)),
    _card(phrase="Сверхдлинноесловокотороеневлезаетниводнустрокуникакимобразомвообще"),
    _card(MANY[3:4], day=date(2025, 12, 31)),
])
def test_draw_makes_a_story_picture(card):
    picture = draw(card)
    image = Image.open(io.BytesIO(picture))
    assert image.format == "JPEG" and image.size == (W, H) == (1080, 1920)
    assert len(picture) < 10 * 1024 * 1024
