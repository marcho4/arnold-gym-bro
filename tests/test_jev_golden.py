import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest

from gym.application.routing import MessageIntent, RouteContext
from gym.config import Settings
from gym.infrastructure.llm.jev import JevClassifier, SystemOne

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = Path(__file__).resolve().parent / "evals" / "jev_golden.json"
MIN_ACCURACY = 0.95
CONCURRENCY = 8


def _load_golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def test_golden_set_is_valid_and_covers_all_intents():
    items = _load_golden()
    assert len(items) >= 100

    valid_intents = {intent.value for intent in MessageIntent}
    seen_intents: set[str] = set()
    seen_texts: dict[tuple[str, str], str] = {}

    for item in items:
        assert item["expected"] in valid_intents, f"Unknown intent in #{item['id']}: {item['expected']}"
        seen_intents.add(item["expected"])
        RouteContext(**item.get("context", {}))

        key = (item["text"], json.dumps(item.get("context", {}), sort_keys=True))
        if key in seen_texts:
            assert seen_texts[key] == item["expected"], f"Conflicting label for {item['text']!r}"
        seen_texts[key] = item["expected"]

    missing = valid_intents - seen_intents
    assert not missing, f"Intents missing from golden set: {sorted(missing)}"


@pytest.mark.skipif(
    os.getenv("RUN_JEV_EVAL") != "1",
    reason="Live Jev golden eval is opt-in (set RUN_JEV_EVAL=1 to run against API)",
)
async def test_jev_classifier_matches_golden_set():
    _load_dotenv(ROOT / ".env")
    settings = Settings.load()
    if not settings.llm_api_key:
        pytest.fail("LLM_API_KEY is required when RUN_JEV_EVAL=1")

    items = _load_golden()
    sem = asyncio.Semaphore(CONCURRENCY)

    async with httpx.AsyncClient() as http:
        classifier = JevClassifier(
            SystemOne(http, settings.llm_base_url, settings.llm_api_key, settings.jev_model)
        )

        async def evaluate(item: dict) -> tuple[dict, str | None, float | None, str | None]:
            ctx = RouteContext(**item.get("context", {}))
            async with sem:
                try:
                    res = await classifier.classify(item["text"], ctx)
                    return item, res.intent.value, res.confidence, None
                except Exception as exc:
                    return item, None, None, f"{type(exc).__name__}: {exc}"

        results = await asyncio.gather(*(evaluate(item) for item in items))

    errors = [(item, err) for item, _, _, err in results if err is not None]
    assert not errors, "Jev API errors:\n" + "\n".join(
        f"  #{item['id']} {err}" for item, err in errors[:10]
    )

    mismatches = [
        (item, pred, conf)
        for item, pred, conf, _ in results
        if pred != item["expected"]
    ]
    accuracy = (len(items) - len(mismatches)) / len(items)
    details = "\n".join(
        f"  #{item['id']:02d} exp={item['expected']} -> pred={pred} ({conf:.2f}) | {item['text']}"
        for item, pred, conf in mismatches
    )
    assert accuracy >= MIN_ACCURACY, (
        f"Jev golden accuracy dropped to {accuracy:.1%} "
        f"({len(items) - len(mismatches)}/{len(items)}, min {MIN_ACCURACY:.0%}):\n{details}"
    )
