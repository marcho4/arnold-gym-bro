# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Арнольд is a private Telegram bot: a workout journal plus an AI coach, used in Russian by text and voice. Python 3.12, aiogram 3, SQLAlchemy 2 (async, asyncpg), PostgreSQL 16, Alembic, httpx against an OpenAI-compatible gateway (OpenRouter). Everything runs under Docker Compose; `README.md` (Russian) is the user-facing spec for bot behaviour and env vars.

## Commands

**Full test suite.** The suite needs a real Postgres. On a host that also runs the bot, use an isolated image and database. The README's `docker compose --profile test run --build` rebuilds `ai-gym-journal:local`, the live bot's image tag, so the next `docker compose up -d` would ship untested code.

```sh
docker build -q -t gym-test:local .
docker network create gym-test-net
docker run -d --rm --name gym-test-db --network gym-test-net -e POSTGRES_DB=gym_test \
  -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:16
until docker exec gym-test-db pg_isready -U test -d gym_test -q; do sleep 1; done; sleep 2
docker run --rm --network gym-test-net -e POSTGRES_HOST=gym-test-db -e POSTGRES_DB=gym_test \
  -e POSTGRES_USER=test -e POSTGRES_PASSWORD=test -v "$PWD":/app:ro gym-test:local \
  sh -ec 'alembic upgrade head && python -m pytest -q -p no:cacheprovider'
docker rm -f gym-test-db; docker network rm gym-test-net
```

The source is mounted read-only, so code edits don't require rebuilding `gym-test:local`. Only a change to `requirements.lock` or the `Dockerfile` does. To run a single test, swap the pytest arguments, e.g. `python -m pytest -q -p no:cacheprovider tests/test_chat.py -k undo`.

- **Fast loop without Docker:** `.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_domain.py tests/test_dispatch.py tests/test_llm.py tests/test_jev.py tests/test_config.py tests/test_share.py`. These need no database. The speech tests in `test_llm.py` need `ffmpeg` on PATH. `test_chat`, `test_storage`, `test_telegram`, `test_program`, `test_rename`, and `test_pilot` need Postgres.
- **Restart and recreate smoke test:** `sh tests/compose_smoke.sh`. It uses its own compose project, its own image tag (`gym-compose-smoke:local`), and `--env-file /dev/null`, so it's safe to run next to prod.
- **Live classifier eval** (opt-in; reads `.env` and calls the real API; needs at least 95% accuracy): `RUN_JEV_EVAL=1 python -m pytest tests/test_jev_golden.py`.
- **Deploy:** `docker compose up --build -d`. The `migrate` service runs `alembic upgrade head` before `bot` starts. Check with `docker compose logs bot`.

No linter or formatter is configured.

## Architecture

The code is layered, and dependencies point inward: `domain` (pure rules) ← `application` (use cases; sees storage and models only through the Protocols in `application/ports.py`) ← `infrastructure` (Postgres, LLM, STT adapters) and `presentation/telegram`. `gym/app.py` is the only place where concrete classes are wired together.

### Life of a message

1. **aiogram:** `UserLock` (per-user ordering), then the private-chat filter and `AccessMiddleware` (whitelist with bounded 30s TTL cache invalidated on `/allow`/`/deny`), then `ChatHandlers`. `status.working` fires the `👀` reaction concurrently (guaranteeing ordering before `👌`). Voice is piped OGG→PCM16→WAV in memory with `ffmpeg` (zero temp files, hard 90s/byte cap) and sent to the local ONNX STT service (`stt/server.py`, tuned CPU threads + startup warmup, optional `STT_LOW_MEMORY=1`). Polling defaults to `handle_as_tasks=False` (`CONCURRENT_UPDATES=false`), so Telegram gets the ack only after the handler finishes.
2. **`ChatService.handle_text`:** checks `processed_updates` and loads `ChatState` in a single merged `READ ONLY` transaction, runs `mentions_health(text)` before any model call, then checks pre-Jev deterministic fast-paths (`application/fastpath.py`: exact undo/repeat and unambiguous numeric sets on a focused `LoadKind.KG` exercise when `FAST_PATH_ENABLED=true`).
3. **Classify:** `JevClassifier` (`infrastructure/llm/jev.py`, TypeSafe Jev via `/api/alpha/decisions`) returns a `MessageIntent` with a `Certainty`. Confidence below 0.8 or any `RouterError` becomes LOW/UNCLEAR. Only the text and a small `RouteContext` leave the app on this path, never journal data. Optional `SPECULATIVE_JOURNAL=true` overlaps Jev with fast `JOURNAL_ADD` interpretation.
4. **Dispatch:** `IntentDispatcher` (`application/dispatch.py`) maps each intent to a strategy:
   - undo/cancel → deterministic, no LLM
   - post-Jev deterministic fast-paths (`JOURNAL_SHOW_DAY`, `JOURNAL_SHOW_EXERCISE`, strict-whitelist `JOURNAL_REPEAT`) → 0 LLM calls
   - journal & profile intents → slim intent-scoped prompt/schema/context on `FAST_INTERPRETER_MODEL` (or `INTENT_MODELS` override) via `LlmInterpreter`; LOW/MIXED/UNCLEAR/pending → full `INTERPRETER_MODEL`
   - coach intents → straight to `CoachService` (intent-scoped DB data profile) + `LlmCoach` (`FAST_COACH_MODEL` / `COACH_MODEL` / `INTENT_MODELS`, intent-scoped tools, `parallel_tool_calls=True` via `asyncio.gather`, SSE streaming when `STREAM_COACH=true`)
5. **`_execute`:** LLM calls run outside DB transactions. All writes for one update happen in a single unit of work (`_begin` → `lock_user` row lock → apply → save chat state → record the processed update). On `MIXED`, the saved card is delivered immediately via `on_early_view` before the coach runs. Stage timings emit safely via `application/telemetry.py` (`RequestTrace`, zero PII).
6. **Coach:** `CoachService` plus `LlmCoach`. Function calling uses `query_workouts` (read-only, scoped by the app to the owner's `user_id`) and `update_profile`. Profile and the last messages persist in `trainer_states`.
7. **Presentation:** `Outcome(views)` is rendered by `presentation/telegram/render.py`. `Messenger` keeps a single *live card* (`ChatState.live_message_id`): a new card replaces the old one (deleting the old card concurrently with `status.finish`), and buttons edit it in place. `CoachStream` (`presentation/telegram/streaming.py`) rate-limits live coach edits and cleans up partial messages on failure. Button payloads are `CallbackData` classes in `callbacks.py` (Telegram limits them to 64 bytes).

### Undo model

Every entry change writes an `entry_revisions` row with before and after snapshots. Undo is multi-level: it walks back through active revisions, but only while the entry still matches that revision's `after` (`Revision.can_undo`). Renames and merges are recorded in `exercise_renames`, so one undo reverses the whole rename. `ChatState.pending` holds the single open clarifying question. "отмена"-type words (`CANCEL_WORDS`) clear it before classification.

`/program` (`application/program.py`) generates in background tasks with `PROGRAM_MODEL`. On startup, `ProgramService.recover()` marks interrupted generations as failed.

## Conventions and gotchas

- **UX rules** (they came out of real use mid-workout): changes apply immediately and undo reverses them; there are no confirmations and no edit modes; corrections are ordinary messages. One live card stays in the chat. Status is always visible (👀 reaction, typing, 👌 when saved); typing is only for text and voice turns, never for menu commands or buttons (except a tapped answer that waits for a model).
- User-facing strings and commit messages are in Russian. Code, identifiers and comments are in English.
- **Legacy table names:** `stations` holds exercises (`StationRow`, `station_id`), and `trainer_states` holds coach memory. Migrations still use these names.
- **Migrations:** each is `alembic/versions/000N_<name>.py`, with `revision = "000N_<name>"` chained through `down_revision`. `Base.metadata` is wired up, so `alembic revision --autogenerate` works against a database. Keep `tables.py` and the migration in sync.
- **Adding a `MessageIntent`:**
  - `IntentDispatcher` raises if any intent lacks a handler.
  - `tests/evals/jev_golden.json` must contain at least one example of every intent; a test checks this.
  - The Jev question set lives in `jev.py`.
- **Tracing** (`application/tracing.py`): wrap any new slow step in `with span("name"):`. The current span is a context variable, so nothing is passed through signatures; outside a trace it does nothing. Attributes are technical metadata only, never user text, names or Telegram IDs. Read the result with `python -m gym.tracelog` (see README, «Где теряется время»).
- `sql/pilot.sql` is copied verbatim into the end of `README.md`. Edit both together.
- **Test harness** (`tests/conftest.py`):
  - `Harness` runs the real `ChatService` against the real database, with fake models whose answers are queued in order.
  - An unqueued interpreter, coach, or program call fails the test.
  - Each test uses a fresh random owner ID, so tests share the database without cleanup.
