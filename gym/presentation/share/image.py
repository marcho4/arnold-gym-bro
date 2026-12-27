"""The share picture: a 1080×1920 story in dark neon, drawn with Pillow.

Everything that matters stays inside the story safe zone (y 250…1670): Instagram and
Telegram cover the top and the bottom of a story with their own controls.
"""

import io
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from ...application.journal import SETS, plural
from ...application.share import ShareCard
from ...domain.records import Record, RecordKind
from ...domain.workout import LoadKind

W, H = 1080, 1920
SAFE_TOP, SAFE_BOTTOM = 250, 1670
MARGIN = 84
INNER = W - 2 * MARGIN
MAX_RECORDS = 3
MIN_PHRASE_HEIGHT = 280
CARD_HEIGHT, CARD_GAP = 176, 18
LABEL_HEIGHT, MORE_HEIGHT = 66, 52
FONTS = Path(__file__).with_name("fonts")
EXERCISES = ("упражнение", "упражнения", "упражнений")
REPS = ("повтор", "повтора", "повторов")

BG = (11, 11, 16)
WHITE = (255, 255, 255)
MUTED = (168, 168, 184)
DIM = (110, 110, 128)
# Neon pairs for the text gradient and a third color for the background glow.
PALETTES = (
    ((255, 122, 0), (255, 45, 122), (123, 44, 255)),
    ((255, 45, 122), (160, 92, 255), (0, 200, 255)),
    ((255, 176, 0), (255, 64, 64), (217, 70, 239)),
    ((0, 229, 255), (124, 77, 255), (255, 45, 122)),
)
MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября",
    "октября", "ноября", "декабря",
)
WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")


@lru_cache(maxsize=64)
def font(name: str, size: int, weight: int) -> ImageFont.FreeTypeFont:
    face = ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)
    face.set_variation_by_axes([weight])
    return face


def display(size: int, weight: int = 800) -> ImageFont.FreeTypeFont:
    return font("Unbounded", size, weight)


def text(size: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    return font("Manrope", size, weight)


def number(value: float | int | None) -> str:
    """«32,5»: like the cards in the chat. Kept here so the picture needs no aiogram."""
    return f"{value:g}".replace(".", ",") if value is not None else "?"


# Drawing helpers.


def _gradient(size: tuple[int, int], start, end) -> Image.Image:
    width, height = size
    row = Image.new("RGB", (max(1, width), 1))
    span = max(1, width - 1)
    row.putdata([
        tuple(round(a + (b - a) * x / span) for a, b in zip(start, end)) for x in range(width)
    ])
    return row.resize((max(1, width), max(1, height)))


def _background(palette) -> Image.Image:
    first, second, third = palette
    small = Image.new("RGB", (W // 8, H // 8), (0, 0, 0))
    draw = ImageDraw.Draw(small)
    w, h = small.size
    draw.ellipse((w * 0.35, -h * 0.12, w * 1.35, h * 0.38), fill=first)
    draw.ellipse((-w * 0.55, h * 0.30, w * 0.45, h * 0.70), fill=second)
    draw.ellipse((w * 0.40, h * 0.78, w * 1.40, h * 1.18), fill=third)
    glow = small.filter(ImageFilter.GaussianBlur(w * 0.16)).resize((W, H), Image.BICUBIC)
    glow = Image.eval(glow, lambda value: int(value * 0.62))
    image = ImageChops.screen(Image.new("RGB", (W, H), BG), glow)
    # Darken the edges so the text in the middle stays readable.
    vignette = Image.radial_gradient("L").resize((W, H), Image.BICUBIC)
    vignette = Image.eval(vignette, lambda value: int(value * 0.55))
    image = Image.composite(Image.new("RGB", (W, H), BG), image, vignette)
    # A little film grain keeps the gradients from banding after JPEG recompression.
    grain = Image.effect_noise((W, H), 28).convert("RGB")
    return Image.blend(image, grain, 0.035)


def _paint(image: Image.Image, mask: Image.Image, origin: tuple[int, int], fill) -> None:
    """Fill ``mask`` at ``origin`` with a color or with an image of the same size."""
    layer = fill if isinstance(fill, Image.Image) else Image.new("RGB", mask.size, fill)
    image.paste(layer, origin, mask)


def _neon(image: Image.Image, lines: list[str], face, origin, leading: int, palette) -> None:
    """Lines in a gradient with a soft glow behind them."""
    x, y = origin
    width = max(round(face.getlength(line)) for line in lines) + 2
    ascent, descent = face.getmetrics()
    height = leading * (len(lines) - 1) + ascent + descent
    pad = 60
    mask = Image.new("L", (width + 2 * pad, height + 2 * pad), 0)
    draw = ImageDraw.Draw(mask)
    for index, line in enumerate(lines):
        draw.text((pad, pad + index * leading), line, font=face, fill=255)
    glow = mask.filter(ImageFilter.GaussianBlur(26)).point(lambda value: int(value * 0.55))
    _paint(image, glow, (x - pad, y - pad), palette[1])
    _paint(image, mask, (x - pad, y - pad), _gradient(mask.size, palette[0], palette[1]))


def _tracked(draw: ImageDraw.ImageDraw, xy, value: str, face, fill, tracking: int) -> int:
    """Letter-spaced capitals; returns the width drawn."""
    x, y = xy
    for char in value:
        draw.text((x, y), char, font=face, fill=fill)
        x += face.getlength(char) + tracking
    return round(x - xy[0] - tracking)


def _tracked_width(value: str, face, tracking: int) -> int:
    return round(sum(face.getlength(char) + tracking for char in value) - tracking)


def _clip(value: str, face, width: int) -> str:
    if face.getlength(value) <= width:
        return value
    while value and face.getlength(value + "…") > width:
        value = value[:-1]
    return value.rstrip() + "…"


def _wrap(words: list[str], face, width: int) -> list[str] | None:
    lines: list[str] = []
    for word in words:
        if face.getlength(word) > width:
            return None
        if lines and face.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    return lines


def _fit_phrase(phrase: str, height: int) -> tuple[ImageFont.FreeTypeFont, list[str], int]:
    """The largest size at which the phrase fits the box in at most four lines."""
    words = phrase.upper().split() or ["—"]
    for size in range(124, 39, -4):
        face, leading = display(size, 800), round(size * 1.14)
        lines = _wrap(words, face, INNER)
        if lines and len(lines) <= 4 and leading * len(lines) <= height:
            return face, lines, leading
    # Too long for the box even when small: keep the lines that fit and cut the last one.
    face, leading = display(40, 800), round(40 * 1.14)
    lines = _wrap([_clip(word, face, INNER) for word in words], face, INNER) or ["—"]
    room = max(1, height // leading)
    if len(lines) > room:
        lines = lines[:room]
        lines[-1] = _clip(lines[-1] + "…", face, INNER)
    return face, lines, leading


def _fit(value: str, make, sizes: range, width: int) -> ImageFont.FreeTypeFont:
    for size in sizes:
        face = make(size)
        if face.getlength(value) <= width:
            return face
    return make(sizes[-1])


# Content.


def _date_label(card: ShareCard) -> str:
    day = card.date
    label = f"{WEEKDAYS[day.weekday()]} · {day.day} {MONTHS[day.month - 1]}"
    if day.year != card.today.year:
        label += f" {day.year}"
    return label.upper()


def _value(record: Record) -> str:
    if record.load is LoadKind.BODYWEIGHT:
        return f"СВОЙ ВЕС × {record.reps}"
    return f"{number(record.kg)} КГ × {record.reps}"


def _qualifier(record: Record) -> str:
    return {
        LoadKind.PER_HAND: " · на руку",
        LoadKind.PER_SIDE: " · на сторону",
    }.get(record.load, "")


def _delta(record: Record) -> str:
    if record.kind is RecordKind.WEIGHT:
        return f"+{number(round(record.kg - record.previous_kg, 2))} КГ"
    return f"+{record.reps - record.previous_reps} ПОВТ."


def _before(record: Record) -> str:
    if record.load is LoadKind.BODYWEIGHT:
        return f"было {record.previous_reps}"
    return f"было {number(record.previous_kg)} × {record.previous_reps}"


def _word(count: int, forms: tuple[str, str, str]) -> str:
    return plural(count, forms).split(" ", 1)[1]


def _summary(card: ShareCard) -> str:
    totals = card.totals
    return " · ".join((
        plural(totals.exercises, EXERCISES),
        plural(totals.working_sets, SETS),
        plural(totals.repetitions, REPS),
    ))


# Blocks.


def _header(image: Image.Image, card: ShareCard, palette) -> None:
    draw = ImageDraw.Draw(image)
    bar = _gradient((132, 10), palette[0], palette[1])
    mask = Image.new("L", bar.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, *bar.size), radius=5, fill=255)
    image.paste(bar, (MARGIN, SAFE_TOP), mask)
    _tracked(draw, (MARGIN, SAFE_TOP + 40), _date_label(card), text(34, 800), WHITE, 3)
    if card.training_number:
        _tracked(
            draw, (MARGIN, SAFE_TOP + 92), f"ТРЕНИРОВКА №{card.training_number}",
            text(30, 700), MUTED, 3,
        )


def _phrase(image: Image.Image, phrase: str, top: int, bottom: int, palette) -> None:
    face, lines, leading = _fit_phrase(phrase, bottom - top)
    ascent, descent = face.getmetrics()
    height = leading * (len(lines) - 1) + ascent + descent
    _neon(image, lines, face, (MARGIN, top + max(0, (bottom - top - height) // 2)), leading,
          palette)


def _record_card(image: Image.Image, record: Record, top: int, height: int, palette) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(overlay).rounded_rectangle(
        (MARGIN, top, W - MARGIN, top + height), radius=36,
        fill=(255, 255, 255, 16), outline=(255, 255, 255, 34), width=2,
    )
    image.paste(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"))
    draw = ImageDraw.Draw(image)
    pad = 40
    left, right, width = MARGIN + pad, W - MARGIN - pad, INNER - 2 * pad
    delta_face = display(34, 800)
    delta = _delta(record)
    delta_width = round(delta_face.getlength(delta))
    gradient = _gradient((delta_width + 4, 50), palette[0], palette[1])
    mask = Image.new("L", gradient.size, 0)
    ImageDraw.Draw(mask).text((0, 0), delta, font=delta_face, fill=255)
    image.paste(gradient, (right - delta_width, top + 28), mask)
    name_face = text(36, 700)
    name = _clip(record.exercise + _qualifier(record), name_face, width - delta_width - 32)
    draw.text((left, top + 24), name, font=name_face, fill=MUTED)
    value = _value(record)
    before, before_face = _before(record), text(28, 600)
    before_width = round(before_face.getlength(before))
    value_face = _fit(value, lambda size: display(size, 700), range(60, 35, -2), width)
    value_width = round(value_face.getlength(value))
    draw.text((left, top + height - 34), value, font=value_face, fill=WHITE, anchor="ls")
    if value_width + 32 + before_width <= width:
        draw.text((right, top + height - 36), before, font=before_face, fill=DIM, anchor="rs")


def _records_height(shown: int, total: int) -> int:
    more = MORE_HEIGHT if total > shown else 0
    return LABEL_HEIGHT + shown * CARD_HEIGHT + (shown - 1) * CARD_GAP + more


def _records(image: Image.Image, card: ShareCard, shown: int, bottom: int, palette) -> None:
    """The first ``shown`` record cards stacked up from ``bottom``."""
    total = len(card.records)
    draw = ImageDraw.Draw(image)
    y = bottom
    if total > shown:
        more = f"+ ещё {total - shown}"
        draw.text((MARGIN + 8, y), more, font=text(32, 700), fill=MUTED, anchor="ls")
        y -= MORE_HEIGHT
    y -= shown * CARD_HEIGHT + (shown - 1) * CARD_GAP
    for index, record in enumerate(card.records[:shown]):
        _record_card(image, record, y + index * (CARD_HEIGHT + CARD_GAP), CARD_HEIGHT, palette)
    label = "НОВЫЙ РЕКОРД" if total == 1 else "НОВЫЕ РЕКОРДЫ"
    _tracked(draw, (MARGIN + 8, y - LABEL_HEIGHT), label, text(30, 800), palette[0], 6)


def _stats(image: Image.Image, card: ShareCard, top: int, palette) -> int:
    """Three big numbers for a day without records; returns their bottom."""
    totals = card.totals
    items = (
        (totals.exercises, EXERCISES), (totals.working_sets, SETS), (totals.repetitions, REPS),
    )
    column = INNER // 3
    draw = ImageDraw.Draw(image)
    label_face = text(30, 700)
    baseline = top + display(112, 800).getmetrics()[0]
    for index, (count, forms) in enumerate(items):
        x = MARGIN + index * column
        value = f"{count:,}".replace(",", " ")
        face = _fit(value, lambda size: display(size, 800), range(112, 47, -4), column - 24)
        # A long number is drawn smaller; it still stands on the same line as the others.
        _neon(image, [value], face, (x, baseline - face.getmetrics()[0]), 0, palette)
        draw.text((x + 4, top + 150), _word(count, forms).upper(), font=label_face, fill=MUTED)
    return top + 200


def _footer(image: Image.Image, card: ShareCard) -> None:
    draw = ImageDraw.Draw(image)
    y = SAFE_BOTTOM - 40
    width = _tracked(draw, (MARGIN, y), "АРНОЛЬД", display(30, 900), WHITE, 4)
    _tracked(draw, (MARGIN + width + 20, y + 4), "· AI-ТРЕНЕР", text(28, 700), DIM, 3)


def draw(card: ShareCard) -> bytes:
    """The story picture of ``card`` as JPEG bytes: Telegram recompresses photos anyway."""
    palette = PALETTES[card.date.toordinal() % len(PALETTES)]
    image = _background(palette)
    _header(image, card, palette)
    _footer(image, card)
    phrase_top = SAFE_TOP + 190
    if card.records:
        summary_y = SAFE_BOTTOM - 110
        ImageDraw.Draw(image).text(
            (MARGIN, summary_y), _summary(card), font=text(32, 600), fill=MUTED, anchor="ls"
        )
        bottom = summary_y - 56
        # Fewer cards rather than a squeezed phrase; the rest is counted in «+ ещё N».
        shown = min(MAX_RECORDS, len(card.records))
        while shown > 1 and (
            bottom - _records_height(shown, len(card.records)) - 60 - phrase_top
            < MIN_PHRASE_HEIGHT
        ):
            shown -= 1
        _records(image, card, shown, bottom, palette)
        records_top = bottom - _records_height(shown, len(card.records))
        _phrase(image, card.phrase, phrase_top, records_top - 60, palette)
    else:
        stats_top = SAFE_BOTTOM - 380
        _stats(image, card, stats_top, palette)
        _phrase(image, card.phrase, phrase_top, stats_top - 80, palette)
    out = io.BytesIO()
    # 4:4:4 keeps the thin red and pink strokes sharp.
    image.save(out, format="JPEG", quality=92, subsampling=0)
    return out.getvalue()
