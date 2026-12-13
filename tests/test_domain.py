from datetime import date

import pytest

from gym.domain.errors import DomainError
from gym.domain.metrics import summarize_workouts
from gym.domain.naming import clean_name, find_candidates, normalize_name
from gym.domain.workout import (
    Entry,
    Exercise,
    LoadKind,
    Operation,
    Revision,
    SetPatch,
    WorkoutSet,
)

BENCH = Exercise(1, "Жим лёжа")
TODAY = date(2026, 3, 10)


def ws(kg=60, reps=10, load=LoadKind.KG, rir=None, note=None):
    return WorkoutSet.create(1, reps=reps, load=load, kg=kg, rir=rir, note=note)


def entry(*sets, day=TODAY, **extra):
    return Entry(exercise=BENCH, date=day, sets=list(sets), id=7, **extra)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"reps": None, "kg": 60}, "сколько повторов"),
        ({"reps": 0, "kg": 60}, "недопустимое число повторов"),
        ({"reps": 2.5, "kg": 60}, "целое"),
        ({"reps": 10}, "какой вес"),
        ({"reps": 10, "load": "kg"}, "какой вес"),
        ({"reps": 10, "kg": 0}, "недопустимый вес"),
        ({"reps": 10, "kg": float("inf")}, "недопустимый вес"),
        ({"reps": 10, "kg": True}, "число"),
        ({"reps": 10, "kg": 10, "load": "bodyweight"}, "не указываются"),
        ({"reps": 10, "kg": 10, "rir": 11}, "RIR"),
        ({"reps": 10, "kg": 10, "load": "pounds"}, "тип нагрузки"),
    ],
)
def test_invalid_sets_explain_what_is_missing(kwargs, message):
    with pytest.raises(DomainError, match=message):
        WorkoutSet.create(3, **kwargs)


def test_valid_sets_normalize_numbers_and_notes():
    item = WorkoutSet.create(1, reps=12.0, kg=60.0, rir=2.0, note="  тяжело ")
    assert (item.reps, item.kg, item.rir, item.note, item.load) == (12, 60, 2, "тяжело", LoadKind.KG)
    assert type(item.kg) is int and type(item.reps) is int
    assert WorkoutSet.create(1, reps=8, kg=22.5).kg == 22.5
    body = WorkoutSet.create(1, reps=12, load="bodyweight")
    assert body.kg is None and body.record(2) == {
        "position": 2, "kg": None, "reps": 12, "load_kind": "bodyweight", "rir": None, "note": None,
    }
    assert WorkoutSet.from_record(body.record(2)) == body


def test_patch_keeps_unmentioned_fields_and_clears_weight_for_bodyweight():
    item = ws(70, 8, rir=1, note="тяжело")
    assert item.patched(SetPatch(reps=9), 3) == ws(70, 9, rir=1, note="тяжело")
    assert item.patched(SetPatch(load=LoadKind.BODYWEIGHT), 3).kg is None
    with pytest.raises(DomainError, match="какой вес"):
        ws(None, 10, LoadKind.BODYWEIGHT).patched(SetPatch(load=LoadKind.KG), 1)
    assert ws(None, 10, LoadKind.BODYWEIGHT).patched(SetPatch(kg=10, load=LoadKind.KG), 1).kg == 10


def test_add_appends_sets_and_joins_notes():
    item = entry(ws(60, 12), session_note="бодро")
    item.add([ws(70, 10)], session_note="плечо", plan="75")
    assert [s.kg for s in item.sets] == [60, 70]
    assert item.session_note == "бодро\nплечо" and item.plan == "75"
    with pytest.raises(DomainError, match="Нечего записать"):
        item.add([])


def test_update_addresses_sets_by_position_and_last():
    item = entry(ws(60, 12), ws(70, 10), ws(70, 8, note="тяжело"))
    item.update([(-1, SetPatch(reps=9)), (2, SetPatch(kg=72.5))])
    assert [(s.kg, s.reps) for s in item.sets] == [(60, 12), (72.5, 10), (70, 9)]
    assert item.sets[2].note == "тяжело"
    with pytest.raises(DomainError, match="Какой подход"):
        item.update([(None, SetPatch(reps=5))])
    with pytest.raises(DomainError, match="нет подхода №4"):
        item.update([(4, SetPatch(reps=5))])
    with pytest.raises(DomainError, match="дважды"):
        item.update([(3, SetPatch(reps=5)), (-1, SetPatch(kg=50))])
    single = entry(ws(60, 12))
    single.update([(None, SetPatch(reps=11))])
    assert single.sets[0].reps == 11
    single.update([], session_note="", plan="80")
    assert single.session_note is None and single.plan == "80"


def test_remove_sets_or_whole_entry_and_revive_after_delete():
    item = entry(ws(60, 12), ws(70, 10), ws(80, 5))
    item.remove([2])
    assert [s.kg for s in item.sets] == [60, 80]
    item.remove([1, -1])
    assert item.deleted and not item.active
    with pytest.raises(DomainError, match="ничего не записано"):
        item.remove([])
    item.add([ws(50, 10)])
    assert not item.deleted and [s.kg for s in item.sets] == [50]
    noted = entry(ws(60, 12), plan="75")
    noted.remove([1])
    assert not noted.deleted and noted.sets == [] and noted.plan == "75"


def test_copy_from_takes_working_values_and_applies_changes():
    source = entry(ws(60, 12, rir=2, note="легко"), ws(70, 8), day=date(2026, 3, 3))
    target = Entry(exercise=BENCH, date=TODAY)
    target.copy_from(source, [(-1, SetPatch(reps=9))])
    assert [(s.kg, s.reps, s.rir, s.note) for s in target.sets] == [(60, 12, None, None), (70, 9, None, None)]
    with pytest.raises(DomainError, match="уже есть подходы"):
        target.copy_from(source, [])


def test_snapshot_format_and_undo_only_while_unchanged():
    item = entry(ws(60, 12), plan="75", revision=3)
    snapshot = item.snapshot()
    assert set(snapshot) == {
        "id", "station", "station_id", "date", "sets", "session_note", "next_time",
        "revision", "deleted",
    }
    assert snapshot["station"] == "Жим лёжа" and snapshot["next_time"] == "75"
    revision = Revision(1, 7, Operation.APPEND, None, snapshot)
    assert revision.can_undo(item)
    # Stored integers and floats of the same weight are the same content.
    legacy = {**snapshot, "sets": [{**snapshot["sets"][0], "kg": 60.0}]}
    assert Revision(1, 7, Operation.APPEND, None, legacy).can_undo(item)
    item.add([ws(70, 10)])
    assert not revision.can_undo(item)
    assert not Revision(2, 7, Operation.UNDO, None, item.snapshot()).can_undo(item)
    assert not Revision(3, 7, Operation.EDIT, None, item.snapshot(), undone=True).can_undo(item)
    item.restore(None)
    assert item.deleted and item.sets == []
    item.restore(snapshot)
    assert not item.deleted and len(item.sets) == 1 and item.plan == "75"


def test_names_normalize_like_stored_rows_and_short_references_match_by_stem():
    assert normalize_name("  Жим   у Окна ") == "жим у окна"
    assert clean_name("разводка  гантелей") == "Разводка гантелей"
    with pytest.raises(DomainError):
        clean_name("   ")
    known = [Exercise(1, "Жим у окна"), Exercise(2, "Жим лёжа"), Exercise(3, "Тяга сидя")]
    assert find_candidates("жим у окна", known) == [known[0]]
    assert find_candidates("жиме", known) == known[:2]
    assert find_candidates("тяге", known) == [known[2]]
    assert find_candidates("тот же жим", known) == known[:2]
    # A longer new name is a new exercise, never an alias.
    assert find_candidates("жим гантелей", known) == []
    assert find_candidates("тренажёр", known) == []


def test_short_prepositions_never_false_match_by_stem():
    known = [
        Exercise(1, "Жим у окна"),
        Exercise(2, "Тяга на блоке"),
        Exercise(3, "Жим в тренажёре"),
        Exercise(4, "Жим с груди"),
        Exercise(5, "Тяга к поясу"),
        Exercise(6, "Жим по очереди"),
    ]
    for query in ("удержание", "наклон", "вверх", "сведение", "кроссовер", "подтягивания"):
        assert find_candidates(query, known) == []
    for short in ("у", "на", "в", "с", "к", "по"):
        assert find_candidates(short, known) == []
    short_named = Exercise(7, "У")
    assert find_candidates("у", [*known, short_named]) == [short_named]


def test_find_candidates_folds_yo_without_changing_normalize_name():
    assert normalize_name("Жим лёжа") == "жим лёжа"
    bench_yo = Exercise(1, "Жим лёжа")
    bench_ye = Exercise(2, "Жим лежа")
    curl_yo = Exercise(3, "Подъём на бицепс")
    assert find_candidates("жим лежа", [bench_yo]) == [bench_yo]
    assert find_candidates("жим лёжа", [bench_ye]) == [bench_ye]
    assert find_candidates("жим лежа", [bench_yo, bench_ye]) == [bench_ye]
    assert find_candidates("подъем", [curl_yo]) == [curl_yo]
    assert find_candidates("лёжа", [bench_ye]) == [bench_ye]


def metric_entry(day, name="Жим", load=LoadKind.KG, kg=60, reps=10, deleted=False):
    item = WorkoutSet(reps=reps, load=load, kg=kg)
    return Entry(Exercise(hash(name), name), date.fromisoformat(day), [item], deleted=deleted)


def test_metrics_count_days_and_inclusive_recent_windows():
    result = summarize_workouts([
        metric_entry("2026-02-10"),
        metric_entry("2026-02-11"),
        metric_entry("2026-03-03"),
        metric_entry("2026-03-04"),
        metric_entry("2026-03-10"),
        metric_entry("2026-03-10", "Тяга", reps=8),
    ], TODAY)
    assert result["totals"] == {"training_days": 5, "exercises": 2, "sets": 6, "repetitions": 58}
    assert result["last_7_days"] == {
        "from": "2026-03-04", "through": "2026-03-10", "training_days": 2,
        "sets": 3, "repetitions": 28,
    }
    assert result["last_28_days"]["sets"] == 5


def test_metrics_exclude_future_and_deleted_and_keep_load_kinds_apart():
    result = summarize_workouts([
        metric_entry("2026-03-10", kg=65),
        metric_entry("2026-03-11", kg=100),
        metric_entry("2026-03-09", kg=200, deleted=True),
    ], TODAY)
    assert result["scope"]["included_records"] == 1
    assert result["scope"]["excluded_future_records"] == 1
    assert "no trend" in result["exercises"][0]["load_groups"][0]["comparison_note"]
    mixed = summarize_workouts([
        metric_entry("2026-03-01", "Разное", LoadKind.KG, 40, 10),
        metric_entry("2026-03-10", "Разное", LoadKind.KG, 45, 8),
        metric_entry("2026-03-10", "Разное", LoadKind.PER_HAND, 20, 10),
        metric_entry("2026-03-10", "Разное", LoadKind.BODYWEIGHT, None, 12),
    ], TODAY)
    groups = {g["load_kind"]: g for g in mixed["exercises"][0]["load_groups"]}
    assert groups["kg"]["top_load_change_kg"] == 5
    assert groups["kg_per_hand"]["latest_session"]["load_repetition_sum"] == 200
    assert groups["bodyweight"]["latest_session"]["load_repetition_sum"] is None
    empty = summarize_workouts([], TODAY)
    assert empty["totals"]["sets"] == 0 and empty["exercises"] == []
