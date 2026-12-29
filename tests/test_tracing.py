import asyncio
import io
import logging

import httpx
import pytest

from gym.application.tracing import (
    LOG_FORMAT,
    TraceFilter,
    annotate,
    current_trace_id,
    span,
    start_trace,
)
from gym.infrastructure.llm.client import ChatCompletions
from gym.infrastructure.speech import HttpSpeechToText
from gym.tracelog import parse, root, summary, tree


@pytest.fixture
def output():
    """Everything logged, formatted the way the bot does it."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(TraceFilter())
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger = logging.getLogger("gym")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield lambda: stream.getvalue().splitlines()
    logger.removeHandler(handler)
    logger.setLevel(level)


async def test_spans_nest_across_tasks_and_ordinary_lines_carry_the_trace(output):
    async def work(name):
        with span(name):
            await asyncio.sleep(0.01)

    with start_trace("update", update_id=7) as top:
        trace_id = current_trace_id()
        with span("outer"):
            await asyncio.gather(work("a"), work("b"))
            annotate(note="two words\nand a line")
        logging.getLogger("gym.other").info("plain")
        top.set(kind="text")
    assert current_trace_id() is None
    logging.getLogger("gym.other").info("outside")

    lines = output()
    assert f"trace={trace_id} plain" in lines[-3] and "trace=- outside" in lines[-1]
    (spans,) = parse(lines).values()
    ids = {s.name: s.id for s in spans}
    assert {s.name: s.parent for s in spans} == {
        "a": ids["outer"], "b": ids["outer"], "outer": ids["update"], "update": 0,
    }
    outer = next(s for s in spans if s.name == "outer")
    assert outer.attrs == "note=two_words_and_a_line"
    assert root(spans).attrs == "update_id=7 kind=text"


async def test_failures_and_cancellation_are_visible_and_propagate(output):
    with pytest.raises(ValueError), start_trace("update"):
        with pytest.raises(asyncio.CancelledError), span("stopped"):
            raise asyncio.CancelledError
        with span("broken"):
            raise ValueError("секрет")
    (spans,) = parse(output()).values()
    assert [s.status for s in spans] == ["cancelled", "ValueError", "ValueError"]
    assert "секрет" not in "".join(output())


def test_outside_a_trace_nothing_is_logged(output):
    with span("alone") as alone:
        alone.mark("x_ms")
        annotate(a=1)
    assert output() == []


def test_a_nested_trace_is_separate_and_linked(output):
    with start_trace("update"):
        first = current_trace_id()
        with start_trace("program"):
            second = current_trace_id()
        assert current_trace_id() == first != second
    traces = parse(output())
    assert root(traces[second]).attrs == f"link={first}"


async def test_an_llm_call_shows_its_retry_and_tokens(output):
    replies = [httpx.Response(500), httpx.Response(200, json={
        "choices": [{"message": {"content": "тайна"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    })]
    replies[0].headers["Retry-After"] = "0"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: replies.pop(0))
    ) as http:
        with start_trace("update"):
            await ChatCompletions(http, "http://llm/v1", "k", "m").create([])
    (spans,) = parse(output()).values()
    assert [s.name for s in spans] == ["http", "http", "llm", "update"]
    assert [s.attrs for s in spans[:2]] == ["attempt=1 code=500", "attempt=2 code=200"]
    assert "model=m tokens_in=5 tokens_out=3" in spans[2].attrs
    assert "тайна" not in "".join(output())


@pytest.mark.parametrize("send_trace", [True, False])
async def test_only_the_local_stt_service_gets_the_trace_id(monkeypatch, send_trace):
    async def convert(audio):
        return b"wav"

    monkeypatch.setattr(HttpSpeechToText, "_convert", staticmethod(convert))
    seen = []

    def reply(request):
        seen.append(request.headers.get("X-Trace-Id"))
        return httpx.Response(200, json={"text": "жим"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        stt = HttpSpeechToText(http, "http://stt/v1", "", "m", send_trace=send_trace)
        with start_trace("update"):
            expected = current_trace_id() if send_trace else None
            await stt.transcribe(b"ogg")
    assert seen == [expected]


def test_report_counts_own_time_without_parallel_children():
    log = """
x trace=ab12 span id=2 parent=1 name=jev start_ms=10 ms=40 status=ok
x trace=ab12 span id=3 parent=1 name=llm start_ms=30 ms=50 status=GatewayError model=m
x trace=ab12 span id=1 parent=0 name=update start_ms=0 ms=100 status=ok kind=text
x trace=cd34 span id=2 parent=1 name=jev start_ms=0 ms=9 status=ok
unrelated
""".splitlines()
    traces = parse(log)
    assert list(traces) == ["ab12"], "a trace without its root is not finished"
    assert root(traces["ab12"]).self_ms == 30  # 10..80 is covered by the children
    assert summary(traces.values()).splitlines()[1].startswith("llm")
    shown = tree("ab12", traces["ab12"]).splitlines()
    assert [line.rsplit("| ", 1)[1] for line in shown[1:]] == [
        "update kind=text", "  jev", "  llm !GatewayError model=m",
    ]
