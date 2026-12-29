"""The progress heatmap: a 1080×1440 PNG in the style of the share picture, but calmer.

Color says one thing only: how many exercises improved on a day. The scale is a single
orange hue whose lightness rises with the level; its widest step is between a training
without progress and the first improvement.
"""

import io
from datetime import date, timedelta
from functools import lru_cache

from PIL import Image, ImageDraw

from ...application.heatmap import WEEKS, HeatmapCard
from ...domain.progress import MAX_LEVEL, WINDOW_DAYS, Progress, ProgressKind
from ...domain.workout import LoadKind
from .image import (
    BG,
    DIM,
    MONTHS,
    MUTED,
    REPS,
    WHITE,
    W,
    _clip,
    _fit,
    _qualifier,
    _tracked,
    _word,
    _wrap,
    display,
    number,
    text,
)

H = 1440
MARGIN = 64
INNER = W - 2 * MARGIN
RIGHT = W - MARGIN

# No training, then the levels 1…MAX_LEVEL. The hue stays orange, OKLCH
# lightness goes .25 .41 .65 .78 .89.
LEVEL_COLORS = (
    (39, 32, 28), (94, 67, 51), (219, 107, 4), (255, 155, 90), (255, 208, 164),
)
ACCENT = LEVEL_COLORS[2]
PANEL, LINE = (24, 23, 28), (44, 43, 52)

CELL, PITCH, RADIUS = 42, 49, 9
GRID_LEFT = RIGHT - (WEEKS - 1) * PITCH - CELL
GRID_TOP = 468
GRID_BOTTOM = GRID_TOP + 6 * PITCH + CELL
LIST_TOP, LIST_BOTTOM = 1016, 1346
MAX_ITEMS = 3
ROW = (LIST_BOTTOM - LIST_TOP) // MAX_ITEMS

SHORT_MONTHS = (
    "янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек",
)
WEEKDAY_LABELS = {0: "Пн", 2: "Ср", 4: "Пт", 6: "Вс"}
TRAININGS = ("тренировка", "тренировки", "тренировок")
PROGRESS_DAYS = ("день с прогрессом", "дня с прогрессом", "дней с прогрессом")
IMPROVEMENTS = ("улучшение", "улучшения", "улучшений")

HOW_IT_COUNTS = (
    "Прогресс — когда вес, число повторов или подходов больше лучшего "
    f"за последние {WINDOW_DAYS} дней."
)
NO_PROGRESS_TITLE = "Начало положено"
NO_PROGRESS = (
    "Прогресс появится здесь, когда вы повторите упражнение с большим весом "
    "или числом повторов."
)


# Geometry and wording.


def cell_box(card: HeatmapCard, day: date) -> tuple[int, int, int, int]:
    """Left, top, right and bottom of the cell of ``day``; right and bottom are exclusive."""
    week, weekday = divmod((day - card.start).days, 7)
    left, top = GRID_LEFT + week * PITCH, GRID_TOP + weekday * PITCH
    return left, top, left + CELL, top + CELL


def month_labels(card: HeatmapCard) -> list[tuple[int, str]]:
    """Week columns and month names: a month is named above the week with its first day."""
    days = [card.start + timedelta(days=i) for i in range((card.today - card.start).days + 1)]
    labels = [
        (index // 7, SHORT_MONTHS[day.month - 1])
        for index, day in enumerate(days) if day.day == 1
    ]
    # The month the grid starts in, unless the next name would run into it.
    if not labels or labels[0][0] >= 2:
        labels.insert(0, (0, SHORT_MONTHS[card.start.month - 1]))
    return labels


def _period(card: HeatmapCard) -> str:
    first, last = card.start, card.today
    start = f"{first.day} {MONTHS[first.month - 1]}"
    if first.year != last.year:
        start += f" {first.year}"
    return f"{start} – {last.day} {MONTHS[last.month - 1]} {last.year}".upper()


def _change(item: Progress) -> tuple[str, str]:
    """What it was and what it became, to be read as «before → after»."""
    if item.kind is ProgressKind.WEIGHT:
        return (
            f"{number(item.previous_kg)} × {item.previous_reps}",
            f"{number(item.kg)} × {item.reps} кг",
        )
    after = f"{item.reps} {_word(item.reps, REPS)}"
    if item.kind is ProgressKind.VOLUME:
        after += " за тренировку"
    if item.load is LoadKind.BODYWEIGHT:
        return f"свой вес: {item.previous_reps}", after
    if item.kind is ProgressKind.VOLUME:  # the sums include heavier sets
        return f"от {number(item.kg)} кг: {item.previous_reps}", after
    if item.previous_kg == item.kg:
        return f"{number(item.kg)} кг: {item.previous_reps}", after
    # The best result before was at another, usually heavier, weight: say so.
    return (
        f"{number(item.previous_kg)} кг: {item.previous_reps}",
        f"{number(item.kg)} кг: {after}",
    )


def _latest(card: HeatmapCard) -> list[tuple[date, Progress]]:
    return [(day.date, item) for day in reversed(card.days) for item in day.progress][:MAX_ITEMS]


# Blocks.


@lru_cache(maxsize=16)
def _rounded(width: int, height: int, radius: int, line: int = 0) -> Image.Image:
    """An antialiased mask of a rounded box, or of its outline ``line`` px thick."""
    scale = 4
    mask = Image.new("L", (width * scale, height * scale), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, width * scale - 1, height * scale - 1), radius=radius * scale,
        fill=0 if line else 255, outline=255, width=max(1, line * scale),
    )
    return mask.resize((width, height), Image.LANCZOS)


def _cell(image: Image.Image, xy: tuple[int, int], level: int, size: int = CELL) -> None:
    image.paste(LEVEL_COLORS[level], xy, _rounded(size, size, round(RADIUS * size / CELL)))


def _today_ring(image: Image.Image, xy: tuple[int, int], size: int = CELL) -> None:
    gap = 5  # 3 px of line and 2 px of background, so the ring shows around any shade
    side = size + 2 * gap
    ring = _rounded(side, side, round(RADIUS * size / CELL) + gap, 3)
    image.paste(WHITE, (xy[0] - gap, xy[1] - gap), ring)


def _header(image: Image.Image, card: HeatmapCard) -> None:
    draw = ImageDraw.Draw(image)
    image.paste(ACCENT, (MARGIN, 64), _rounded(132, 10, 5))
    draw.text((MARGIN - 4, 164), "ПРОГРЕСС", font=display(72, 800), fill=WHITE, anchor="ls")
    _tracked(draw, (MARGIN, 188), _period(card), text(30, 700), MUTED, 3)


def _summary(image: Image.Image, card: HeatmapCard) -> None:
    draw = ImageDraw.Draw(image)
    items = (
        (len(card.days), TRAININGS),
        (card.progress_days, PROGRESS_DAYS),
        (card.improvements, IMPROVEMENTS),
    )
    column = INNER // len(items)
    for index, (count, forms) in enumerate(items):
        x = MARGIN + index * column
        draw.text((x - 2, 330), str(count), font=display(68, 700), fill=WHITE, anchor="ls")
        draw.text((x, 372), _word(count, forms), font=text(30, 600), fill=MUTED, anchor="ls")


def _grid(image: Image.Image, card: HeatmapCard) -> None:
    draw = ImageDraw.Draw(image)
    face = text(28, 600)
    for column, label in month_labels(card):
        # A name above the last week is a little wider than its column.
        x = min(GRID_LEFT + column * PITCH, RIGHT - face.getlength(label))
        draw.text((x, GRID_TOP - 18), label, font=face, fill=MUTED, anchor="ls")
    for weekday, label in WEEKDAY_LABELS.items():
        middle = GRID_TOP + weekday * PITCH + CELL // 2
        draw.text((MARGIN, middle), label, font=face, fill=MUTED, anchor="lm")
    levels = {day.date: day.level for day in card.days}
    for offset in range((card.today - card.start).days + 1):
        day = card.start + timedelta(days=offset)
        _cell(image, cell_box(card, day)[:2], levels.get(day, 0))
    _today_ring(image, cell_box(card, card.today)[:2])


def _legend(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    face, size = text(28, 600), 30

    def item(x: int, y: int, level: int, label: str, today: bool = False) -> int:
        _cell(image, (x, y), level, size)
        if today:
            _today_ring(image, (x, y), size)
        draw.text((x + size + 14, y + size // 2), label, font=face, fill=MUTED, anchor="lm")
        return x + size + 14 + round(face.getlength(label)) + 36

    top = GRID_BOTTOM + 32
    x = item(MARGIN, top, 0, "не было тренировки")
    x = item(x, top, 1, "без прогресса")
    item(x, top, 0, "сегодня", today=True)
    top += 48
    x = item(MARGIN, top, 2, "прогресс в 1 упражнении")
    x = item(x, top, 3, "в 2")
    item(x, top, MAX_LEVEL, "в 3 и больше")


def _item(image: Image.Image, day: date, item: Progress, top: int) -> None:
    draw = ImageDraw.Draw(image)
    when = f"{day.day} {MONTHS[day.month - 1]}"
    draw.text((RIGHT, top + 44), when, font=text(28, 600), fill=MUTED, anchor="rs")
    room = INNER - round(text(28, 600).getlength(when)) - 32
    # The load kind stays readable even when the name is cut.
    qualifier, name_face = _qualifier(item), text(34, 700)
    kind_face = text(30, 600)
    name = _clip(item.exercise, name_face, room - round(kind_face.getlength(qualifier)))
    draw.text((MARGIN, top + 44), name, font=name_face, fill=WHITE, anchor="ls")
    draw.text((MARGIN + name_face.getlength(name), top + 44), qualifier, font=kind_face,
              fill=MUTED, anchor="ls")
    before, after = _change(item)
    before += " → "
    face = _fit(before + after, lambda size: text(size, 700), range(34, 23, -2), INNER)
    draw.text((MARGIN, top + 90), before, font=face, fill=MUTED, anchor="ls")
    draw.text((MARGIN + face.getlength(before), top + 90), after, font=face,
              fill=LEVEL_COLORS[3], anchor="ls")


def _note(image: Image.Image, top: int, title: str, body: str) -> None:
    """A panel from ``top`` to the end of the list, with the text in its middle."""
    draw = ImageDraw.Draw(image)
    image.paste(PANEL, (MARGIN, top), _rounded(INNER, LIST_BOTTOM - top, 28))
    face, leading, pad = text(30, 600), 42, 36
    lines = _wrap(body.split(), face, INNER - 2 * pad) or [body]
    heading = 54 if title else 0
    y = (top + LIST_BOTTOM - heading - len(lines) * leading) // 2
    if title:
        draw.text((MARGIN + pad, y + 32), title, font=text(38, 800), fill=WHITE, anchor="ls")
    for index, line in enumerate(lines):
        draw.text((MARGIN + pad, y + heading + index * leading + 31), line, font=face,
                  fill=MUTED, anchor="ls")


def _improvements(image: Image.Image, card: HeatmapCard) -> None:
    draw = ImageDraw.Draw(image)
    _tracked(draw, (MARGIN, LIST_TOP - 54), "ПОСЛЕДНИЕ УЛУЧШЕНИЯ", text(30, 800),
             LEVEL_COLORS[3], 5)
    items = _latest(card)
    if not items:
        _note(image, LIST_TOP + 8, NO_PROGRESS_TITLE, NO_PROGRESS)
        return
    for index, (day, item) in enumerate(items):
        top = LIST_TOP + index * ROW
        if index:
            draw.line((MARGIN, top, RIGHT, top), fill=LINE, width=2)
        _item(image, day, item, top)
    # A short list leaves room to explain what counts.
    if len(items) < MAX_ITEMS:
        _note(image, LIST_TOP + len(items) * ROW + 8, "", HOW_IT_COUNTS)


def _footer(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    width = _tracked(draw, (MARGIN, H - 66), "АРНОЛЬД", display(26, 900), WHITE, 4)
    _tracked(draw, (MARGIN + width + 18, H - 63), "· AI-ТРЕНЕР", text(25, 700), DIM, 3)


def draw_heatmap(card: HeatmapCard) -> bytes:
    """The heatmap of ``card`` as PNG bytes, always W×H."""
    image = Image.new("RGB", (W, H), BG)
    _header(image, card)
    _summary(image, card)
    _grid(image, card)
    _legend(image)
    _improvements(image, card)
    _footer(image)
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()
