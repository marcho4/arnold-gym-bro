"""Integration checks against the migrated PostgreSQL test database."""

import asyncio
import math
import secrets

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gym.config import database_url
from gym.db import ConflictError, EntryRevision, Station, Storage
from gym.domain import DomainError, DomainService, normalize_station, validate_set


@pytest.fixture
async def sessions():
    engine = create_async_engine(database_url())
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
def owner():
    return 10_000_000_000 + secrets.randbelow(10_000_000_000)


def command(action="append", station="Жим", **extra):
    return {"action": action, "station": station, **extra}


def workout_set(kg=40, reps=10, **extra):
    return {"kg": kg, "reps": reps, "load_kind": "kg", **extra}


async def save(sessions, owner, action, day="2026-01-01", **kwargs):
    async with sessions() as session, session.begin():
        return await DomainService(session).apply(owner, action, day, **kwargs)


def test_normalization_and_full_set_validation():
    assert normalize_station("  ЖИМ\t лёжа  ") == normalize_station("жим лёжа")
    assert normalize_station("жим лёжа") != normalize_station("жим лежа")
    assert validate_set({"load_kind": "bodyweight", "reps": 5}, 1)["kg"] is None
    for bad in [
        workout_set(kg=0),
        workout_set(kg=-1),
        workout_set(kg=math.inf),
        workout_set(kg=math.nan),
        workout_set(reps=True),
        workout_set(reps=1.5),
        workout_set(rir=11),
        workout_set(rir=1.5),
        workout_set(load_kind=None),
    ]:
        with pytest.raises(DomainError):
            validate_set(bad, 1)


async def test_append_edit_notes_and_owner_scope(sessions, owner):
    first = await save(
        sessions,
        owner,
        command(
            sets=[workout_set(), workout_set(reps=8)], session_note="Тяжело", next_time="+2 кг"
        ),
        expected_revision=0,
    )
    second = await save(
        sessions,
        owner,
        command(station="  ЖИМ ", sets=[workout_set(42)], session_note="Устал"),
        expected_revision=1,
    )
    assert second["id"] == first["id"]
    assert [s["position"] for s in second["sets"]] == [1, 2, 3]
    assert second["session_note"] == "Тяжело\nУстал"
    assert second["next_time"] == "+2 кг"
    corrected = await save(
        sessions,
        owner,
        command("edit", sets=[{"position": 2, "reps": 7}], session_note="Исправлено"),
        expected_revision=2,
    )
    assert corrected["sets"][1]["kg"] == 40
    assert corrected["sets"][1]["reps"] == 7
    assert corrected["session_note"] == "Исправлено"
    async with sessions() as session:
        domain = DomainService(session)
        assert await domain.history(owner + 100_000_000_000) == []
        assert await domain.get_entry(owner + 100_000_000_000, first["id"], True) is None
        assert len(await domain.snapshot(owner, "2026-01-01")) == 1
        assert (
            await session.execute(
                select(func.count()).select_from(Station).where(Station.user_id == owner)
            )
        ).scalar_one() == 1


async def test_repeat_strictly_earlier_active_and_explicit_patch(sessions, owner):
    source = await save(
        sessions,
        owner,
        command(
            sets=[workout_set(rir=2, note="медленно")], session_note="сессия", next_time="добавить"
        ),
    )
    await save(sessions, owner, command(sets=[workout_set(80)]), "2026-01-05")
    repeated = await save(
        sessions,
        owner,
        command("repeat", sets=[{"position": 1, "kg": 45}]),
        "2026-01-03",
        expected_revision=0,
        source_id=source["id"],
        source_revision=1,
    )
    assert repeated["sets"] == [
        {"position": 1, "kg": 45, "reps": 10, "load_kind": "kg", "rir": None, "note": None}
    ]
    assert repeated["session_note"] is None and repeated["next_time"] is None
    with pytest.raises(DomainError, match="более ранней"):
        await save(sessions, owner, command("repeat"), "2025-12-31")
    with pytest.raises(ConflictError):
        await save(
            sessions,
            owner,
            command("repeat"),
            "2026-01-06",
            source_id=repeated["id"],
            source_revision=999,
        )
    with pytest.raises(ConflictError):
        await save(
            sessions,
            owner,
            command("repeat"),
            "2026-01-06",
            source_id=source["id"],
            source_revision=1,
        )


async def test_invalid_multiset_rolls_back_completely(sessions, owner):
    with pytest.raises(DomainError):
        await save(sessions, owner, command(sets=[workout_set(), workout_set(kg=0)]))
    async with sessions() as session:
        assert await DomainService(session).history(owner) == []
        assert (
            await session.execute(
                select(func.count())
                .select_from(EntryRevision)
                .where(EntryRevision.user_id == owner)
            )
        ).scalar_one() == 0


async def test_append_positions_and_empty_patches_are_rejected(sessions, owner):
    with pytest.raises(DomainError):
        await save(sessions, owner, command(sets=[workout_set(position=1)]))
    await save(sessions, owner, command(sets=[workout_set()]))
    for patch in ({"position": 1}, {"position": 1, "typo": 4}, {"position": 0, "reps": 4}):
        with pytest.raises(DomainError):
            await save(sessions, owner, command("edit", sets=[patch]))


async def test_undo_tombstone_reuse_and_stale_revision(sessions, owner):
    first = await save(sessions, owner, command(sets=[workout_set()]))
    async with sessions() as session, session.begin():
        undone = await DomainService(session).undo(owner, "Жим", "2026-01-01", expected_revision=1)
    assert undone["deleted"] and undone["revision"] == 2
    assert undone["sets"] == [] and undone["session_note"] is None and undone["next_time"] is None
    with pytest.raises(ConflictError):
        await save(sessions, owner, command(sets=[workout_set(80)]), expected_revision=1)
    recreated = await save(sessions, owner, command(sets=[workout_set(50)]), expected_revision=2)
    assert recreated["id"] == first["id"] and recreated["revision"] == 3
    assert len(recreated["sets"]) == 1
    async with sessions() as session, session.begin():
        domain = DomainService(session)
        undone_again = await domain.undo(owner, "Жим", "2026-01-01", expected_revision=3)
        assert undone_again["deleted"]
        with pytest.raises(DomainError, match="Нет действия"):
            await domain.undo(owner, "Жим", "2026-01-01", expected_revision=4)


async def test_dialog_dedup_and_mutation_share_transaction(sessions, owner):
    update_id = secrets.randbelow(10**15)
    async with sessions() as session, session.begin():
        store = Storage(session)
        await store.lock_owner(owner)
        assert await store.get_processed(update_id, owner) is None
        initial = await store.get_dialog(owner)
        assert initial["version"] == 0
        card = await DomainService(session).apply(
            owner, command(sets=[workout_set()]), "2026-01-01", expected_revision=0
        )
        state = await store.save_dialog(
            owner, "2026-01-01", {"entry_id": card["id"]}, expected_version=0
        )
        await store.record_processed(update_id, owner, {"text": "Сохранено"})
        assert state["version"] == 1
    async with sessions() as session, session.begin():
        store = Storage(session)
        assert await store.get_processed(update_id, owner) == {"text": "Сохранено"}
        assert await store.get_processed(update_id, owner + 1) is None
        with pytest.raises(ConflictError):
            await store.save_dialog(owner, "2026-01-02", {}, expected_version=0)


async def test_postgres_owner_lock_serializes_missing_entry(sessions, owner):
    async def writer(kg):
        return await save(sessions, owner, command(sets=[workout_set(kg)]))

    results = await asyncio.gather(writer(40), writer(45))
    assert results[0]["id"] == results[1]["id"]
    async with sessions() as session:
        card = (await DomainService(session).history(owner))[0]
        assert len(card["sets"]) == 2 and card["revision"] == 2
        assert [s["position"] for s in card["sets"]] == [1, 2]


async def test_canceled_source_is_excluded_and_edit_undo_restores(sessions, owner):
    first = await save(sessions, owner, command(sets=[workout_set(40)]))
    second = await save(sessions, owner, command(sets=[workout_set(45)]), "2026-01-02")
    async with sessions() as session, session.begin():
        await DomainService(session).undo(owner, "Жим", "2026-01-02", expected_revision=1)
    repeated = await save(sessions, owner, command("repeat"), "2026-01-03")
    assert repeated["sets"][0]["kg"] == first["sets"][0]["kg"]
    assert repeated["sets"][0]["kg"] != second["sets"][0]["kg"]
    await save(
        sessions,
        owner,
        command("edit", sets=[{"position": 1, "reps": 3}], session_note="new"),
        "2026-01-03",
        expected_revision=1,
    )
    async with sessions() as session, session.begin():
        restored = await DomainService(session).undo(owner, "Жим", "2026-01-03", 2)
        assert restored["sets"][0]["reps"] == 10 and restored["session_note"] is None


async def test_undo_is_scoped_to_card_with_newer_other_station(sessions, owner):
    original = await save(sessions, owner, command(sets=[workout_set()]))
    await save(sessions, owner, command("edit", sets=[{"position": 1, "reps": 4}]))
    newer = await save(sessions, owner, command(station="Тяга", sets=[workout_set(70)]))
    async with sessions() as session, session.begin():
        domain = DomainService(session)
        restored = await domain.undo(owner, "Жим", "2026-01-01", 2)
        assert restored["sets"] == original["sets"]
        assert await domain.get_entry(owner, newer["id"]) == newer


async def test_dialog_cards_bounds_dates_per_station_without_future(sessions, owner):
    for day in range(1, 9):
        await save(sessions, owner, command(sets=[workout_set()]), f"2026-01-{day:02d}")
    other = await save(sessions, owner, command(station="Тяга", sets=[workout_set()]), "2026-01-01")
    await save(sessions, owner, command(station="Будущий", sets=[workout_set()]), "2026-02-01")
    async with sessions() as session:
        cards = await DomainService(session).dialog_cards(owner, "2026-01-07")
        assert len(cards) == 7
        assert other["id"] in {card["id"] for card in cards}
        assert [card["date"] for card in cards if card["station"] == "Жим"] == [
            f"2026-01-{day:02d}" for day in range(7, 1, -1)
        ]
        assert all(card["date"] <= "2026-01-07" for card in cards)


async def test_cross_day_source_and_destination_revision_guards(sessions, owner):
    source = await save(sessions, owner, command(sets=[workout_set()]))
    await save(
        sessions, owner, command("edit", sets=[{"position": 1, "reps": 6}]), expected_revision=1
    )
    with pytest.raises(ConflictError):
        await save(
            sessions,
            owner,
            command("repeat"),
            "2026-01-03",
            expected_revision=0,
            source_id=source["id"],
            source_revision=1,
        )
    copied = await save(
        sessions,
        owner,
        command("repeat"),
        "2026-01-03",
        expected_revision=0,
        source_id=source["id"],
        source_revision=2,
    )
    assert copied["sets"][0]["reps"] == 6
    with pytest.raises(ConflictError):
        await save(
            sessions,
            owner,
            command("repeat"),
            "2026-01-03",
            expected_revision=0,
            source_id=source["id"],
            source_revision=2,
        )
    latest = await save(sessions, owner, command(sets=[workout_set(70)]), "2026-01-02")
    with pytest.raises(ConflictError):
        await save(
            sessions,
            owner,
            command("repeat"),
            "2026-01-04",
            expected_revision=0,
            source_id=latest["id"],
            source_revision=1,
        )


async def test_durable_undo_availability_is_owner_scoped_and_no_redo(sessions, owner):
    first = await save(sessions, owner, command(sets=[workout_set()]))
    await save(sessions, owner, command(sets=[workout_set(50)]))
    async with sessions() as session, session.begin():
        domain = DomainService(session)
        assert await domain.undo_available(owner, first["id"], 2)
        assert not await domain.undo_available(owner, first["id"], 1)
        assert not await domain.undo_available(owner + 100000000000, first["id"], 2)
        restored = await domain.undo(owner, "Жим", "2026-01-01", 2)
        assert restored["sets"] == first["sets"]
        assert not await domain.undo_available(owner, first["id"], restored["revision"])
        with pytest.raises(DomainError):
            await domain.undo(owner, "Жим", "2026-01-01", restored["revision"])


async def test_nullable_edit_contract_preserves_unmentioned_fields(sessions, owner):
    await save(
        sessions,
        owner,
        command(
            sets=[workout_set(rir=0, note="тяжёлый")], session_note="сегодня", next_time="ещё раз"
        ),
    )
    card = await save(
        sessions,
        owner,
        command(
            "edit",
            sets=[
                {
                    "position": -1,
                    "kg": None,
                    "reps": 11,
                    "load_kind": None,
                    "rir": None,
                    "note": None,
                }
            ],
            session_note=None,
            next_time=None,
        ),
    )
    assert card["sets"] == [dict(position=1, kg=40, reps=11, load_kind="kg", rir=0, note="тяжёлый")]
    assert card["session_note"] == "сегодня" and card["next_time"] == "ещё раз"
