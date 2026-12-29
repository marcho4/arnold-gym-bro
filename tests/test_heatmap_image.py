"""The progress heatmap picture: cards are built by hand, no database and no progress rules."""

import io
from datetime import date, timedelta

import pytest
from PIL import Image

from gym.application.heatmap import WEEKS, HeatmapCard
from gym.domain.progress import MAX_LEVEL, DayProgress, Progress, ProgressKind
from gym.domain.workout import LoadKind
from gym.presentation.share.heatmap import (
    BG,
    CELL,
    H,
    INNER,
    LEVEL_COLORS,
    MARGIN,
    PITCH,
    RIGHT,
    W,
    _change,
    _latest,
    _period,
    cell_box,
    draw_heatmap,
    month_labels,
)
from gym.presentation.share.image import text

TODAY = date(2026, 12, 29)  # Tuesday
BW = LoadKind.BODYWEIGHT
BENCH = Progress("Жим лёжа", ProgressKind.WEIGHT, LoadKind.KG, 65, 8, 60, 12)
LONG = "Жим гантелей на наклонной скамье под углом тридцать градусов"


def day(date_: date, *progress: Progress) -> DayProgress:
    return DayProgress(date_, max(5, len(progress)), progress)


def card(*days: DayProgress, today: date = TODAY) -> HeatmapCard:
    start = today - timedelta(days=today.weekday(), weeks=WEEKS - 1)
    return HeatmapCard(start, today, tuple(sorted(days, key=lambda item: item.date)))


def picture(value: HeatmapCard) -> Image.Image:
    data = draw_heatmap(value)
    assert len(data) < 1024 * 1024
    image = Image.open(io.BytesIO(data))
    image.load()
    assert image.format == "PNG" and image.size == (W, H) == (1080, 1440)
    return image


def middle(value: HeatmapCard, date_: date) -> tuple[int, int]:
    left, top, right, bottom = cell_box(value, date_)
    return (left + right) // 2, (top + bottom) // 2


def luminance(color) -> float:
    linear = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in (value / 255 for value in color)
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


KINDS = [
    Progress(name, kind, load, None if load is BW else 142.5, 148,
             None if load is BW else 147.5 if kind is ProgressKind.REPS else 142.5, 120)
    for name in ("Присед", LONG, "Ж" * 200)
    for kind in ProgressKind
    for load in LoadKind
    if not (kind is ProgressKind.WEIGHT and load is BW)
]


@pytest.mark.parametrize("value", [
    card(*(day(TODAY - timedelta(days=i), *[BENCH] * (i % 6)) for i in range(120))),
    card(day(TODAY)),
    card(day(TODAY, BENCH)),
    card(day(TODAY, BENCH, BENCH)),
    card(*(day(TODAY - timedelta(days=i)) for i in (0, 3, 9))),
    card(day(date(2026, 12, 28), BENCH), today=date(2026, 12, 28)),
    card(day(date(2027, 1, 3), BENCH), today=date(2027, 1, 3)),
    *(card(day(TODAY, *KINDS[i:i + 3])) for i in range(0, len(KINDS), 3)),
], ids=lambda value: f"{value.today}-{len(value.days)}-{value.improvements}")
def test_draws_a_png_of_the_fixed_size_with_clear_margins(value):
    image = picture(value)
    # Nothing is cut: the margins stay empty, except for the ring around today.
    for box in ((0, 0, MARGIN - 6, H), (RIGHT + 6, 0, W, H), (0, H - 24, W, H)):
        assert image.crop(box).getcolors() == [((box[2] - box[0]) * (box[3] - box[1]), BG)]


def test_cells_have_the_color_of_their_level():
    levels = {TODAY - timedelta(days=10 * i + 1): i for i in range(6)}
    value = card(*(day(date_, *[BENCH] * count) for date_, count in levels.items()))
    image = picture(value)
    for date_, count in levels.items():
        assert image.getpixel(middle(value, date_)) == LEVEL_COLORS[min(MAX_LEVEL, count + 1)]
    for date_ in (value.start, TODAY, TODAY - timedelta(days=2)):
        assert image.getpixel(middle(value, date_)) == LEVEL_COLORS[0]


def test_levels_get_brighter_and_the_first_progress_stands_out():
    assert len(LEVEL_COLORS) == MAX_LEVEL + 1
    shades = [luminance(color) + 0.05 for color in (BG, *LEVEL_COLORS)]
    ratios = [after / before for before, after in zip(shades, shades[1:])]
    assert all(ratio > 1.1 for ratio in ratios)
    # BG → rest day → no progress → 1 → 2 → 3+ improved exercises.
    assert max(ratios) == ratios[2] > 2.5


@pytest.mark.parametrize("today", [date(2026, 12, 28), TODAY, date(2027, 1, 3)])
def test_today_is_outlined_and_later_days_are_absent(today):
    value = card(day(today, BENCH), today=today)
    image = picture(value)
    left, top, right, bottom = cell_box(value, today)
    assert right == RIGHT
    x, y = middle(value, today)
    for edge in ((left - 4, y), (right + 3, y), (x, top - 4), (x, bottom + 3)):
        assert image.getpixel(edge) == (255, 255, 255)
    for offset in range(1, 7 - today.weekday()):
        assert image.getpixel(middle(value, today + timedelta(days=offset))) == BG
    assert cell_box(value, value.start + timedelta(days=8))[:2] == tuple(
        edge + PITCH for edge in cell_box(value, value.start)[:2]
    )
    assert PITCH > CELL


def test_month_labels_never_overlap():
    face = text(28, 600)
    for offset in range(3 * 366):
        value = card(today=TODAY + timedelta(days=offset))
        labels = month_labels(value)
        assert 4 <= len(labels) <= 6
        for (column, name), (following, _) in zip(labels, labels[1:]):
            assert column * PITCH + face.getlength(name) + 8 <= following * PITCH
        assert labels[-1][0] < WEEKS


def test_period_names_both_years_only_across_new_year():
    assert _period(card()) == "31 АВГУСТА – 29 ДЕКАБРЯ 2026"
    assert _period(card(today=date(2027, 1, 17))) == "14 СЕНТЯБРЯ 2026 – 17 ЯНВАРЯ 2027"


@pytest.mark.parametrize("item, expected", [
    (BENCH, "60 × 12 → 65 × 8 кг"),
    (Progress("A", ProgressKind.WEIGHT, LoadKind.PER_HAND, 32.5, 8, 30, 8),
     "30 × 8 → 32,5 × 8 кг"),
    (Progress("A", ProgressKind.REPS, LoadKind.KG, 60, 12, 60, 10), "60 кг: 10 → 12 повторов"),
    (Progress("A", ProgressKind.REPS, LoadKind.KG, 60, 21, 65, 10),
     "65 кг: 10 → 60 кг: 21 повтор"),
    (Progress("A", ProgressKind.REPS, BW, None, 12, None, 10), "свой вес: 10 → 12 повторов"),
    (Progress("A", ProgressKind.VOLUME, LoadKind.KG, 60, 48, 60, 36),
     "от 60 кг: 36 → 48 повторов за тренировку"),
    (Progress("A", ProgressKind.VOLUME, BW, None, 42, None, 30),
     "свой вес: 30 → 42 повтора за тренировку"),
])
def test_change_wording(item, expected):
    assert " → ".join(_change(item)) == expected
    assert text(24, 700).getlength(expected) <= INNER


def test_latest_improvements_come_newest_day_first():
    older, newer = TODAY - timedelta(days=5), TODAY - timedelta(days=2)
    row = Progress("Тяга", ProgressKind.WEIGHT, LoadKind.KG, 80, 5, 75, 5)
    value = card(day(older, BENCH, BENCH), day(newer, row, BENCH), day(TODAY))
    assert _latest(value) == [(newer, row), (newer, BENCH), (older, BENCH)]
