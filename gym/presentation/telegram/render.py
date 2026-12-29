import re
from dataclasses import dataclass
from datetime import date, timedelta
from html import escape, unescape

from aiogram.filters.callback_data import CallbackData
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from ...application.journal import SETS, plural
from ...application.views import (
    CardView,
    DaysView,
    EntryView,
    ExercisesView,
    HelpView,
    HistoryView,
    MessageView,
    ProfileView,
    ProgramView,
    QuestionView,
    View,
)
from ...domain.workout import LoadKind, WorkoutSet
from .callbacks import (
    CancelData,
    DayData,
    DaysData,
    ExerciseData,
    HistoryData,
    ListData,
    OptionData,
    ProfileData,
    ProgramData,
    RenameData,
    RepeatData,
    ShareData,
    UndoData,
    UndoProfileData,
    UndoRenameData,
    day_code,
)

MAX_TEXT = 4000
MONTHS = ("янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")
WEEKDAYS = ("пн", "вт", "ср", "чт", "пт", "сб", "вс")
SET_NOTE = 120
DAY_NOTE = 160
LONG_NOTE = 300
DAY_BUTTONS = 8
EXERCISES = ("упражнение", "упражнения", "упражнений")

# How to fill every profile field, shown while it is empty.
PROFILE_EXAMPLES = {
    "height_cm": "рост 180",
    "weight_kg": "вешу 82",
    "age": "мне 27",
    "sex": "пол мужской",
    "goal": "моя цель — набрать массу",
    "experience": "тренируюсь два года",
    "equipment": "дома гантели до 24 кг",
    "days_per_week": "могу тренироваться 3 раза в неделю",
    "session_minutes": "на тренировку есть час",
    "activity_level": "работа сидячая",
    "diet_preferences": "не ем молочное",
}

HELP = """<b>Арнольд — дневник тренировок и тренер</b>

Пишите или диктуйте голосом прямо в зале:
• «Жим лёжа 60 на 12, 70 на 10» — запишу подходы
• «Разминка 40 на 12, потом 60 на 10» — отмечу разминочный подход
• «Ещё 70 на 8» — добавлю к текущему упражнению
• «В последнем 9», «во втором 65» — исправлю
• «Удали последний подход», «отмени» — уберу
• «Как в прошлый раз» — повторю прошлую тренировку
• «Переименуй в жим лёжа» или ✏️ под карточкой — исправлю название упражнения
• «Вчера присед 100 на 5» — запишу задним числом
• «Что я делал вчера?», «покажи прошлую тренировку» — покажу день целиком
• «📸 Поделиться» под карточкой дня — картинка для сторис с рекордами дня

Тренеру — обычным вопросом: «как растёт мой жим?», «составь программу на 3 дня».

О себе — тоже обычным сообщением: «вешу 82», «рост 180, мне 27», «запомни: тренируюсь по утрам», «удали мой вес». Всё, что бот о вас знает, видно в /profile; это учитывают тренер и программа. О травмах, болезнях и лекарствах не пишите: такие сообщения бот не сохраняет и не передаёт AI.

/program — подробная программа под вашу цель по вашему дневнику. Сохраняется, составляется раз в 30 дней; лучше после 2–3 недель записей.

Вес без единицы — в кг. Уточняйте «на руку», «на сторону» или «свой вес». Ошиблись — нажмите «↩️ Отменить» под карточкой.

Команды — в меню слева от поля ввода:
/today — тренировка за сегодня
/yesterday — тренировка за вчера
/days — тренировки по дням
/exercises — упражнения и история
/hitmap — карта прогресса: в какие дни вы стали сильнее
/program — моя программа тренировок
/profile — данные о себе и заметки
/undo — отменить последнее изменение
/cancel — сбросить незаконченный ввод

Голос и текст обрабатывает AI-сервис."""


@dataclass(frozen=True)
class Rendered:
    text: str
    markup: InlineKeyboardMarkup | None = None
    html: bool = True


def _keyboard(rows: list[list[tuple[str, CallbackData]]]) -> InlineKeyboardMarkup | None:
    rows = [row for row in rows if row]
    if not rows:
        return None
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=label, callback_data=data.pack()) for label, data in row]
        for row in rows
    ])


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def number(value: float | int | None) -> str:
    return f"{value:g}".replace(".", ",") if value is not None else "?"


def short_date(day: date, today: date) -> str:
    text = f"{day.day} {MONTHS[day.month - 1]}"
    return text if day.year == today.year else f"{text} {day.year}"


def day_label(day: date, today: date) -> str:
    text = f"{WEEKDAYS[day.weekday()]}, {short_date(day, today)}"
    if day == today:
        return f"Сегодня · {text}"
    if day == today - timedelta(days=1):
        return f"Вчера · {text}"
    return text.capitalize()


def day_button(day: date, today: date) -> str:
    """A short day name for buttons: «Сегодня», «Вчера», «Пн, 8 дек»."""
    if day == today:
        return "Сегодня"
    if day == today - timedelta(days=1):
        return "Вчера"
    return f"{WEEKDAYS[day.weekday()]}, {short_date(day, today)}".capitalize()


def _pairs(buttons: list[tuple[str, CallbackData]]) -> list[list[tuple[str, CallbackData]]]:
    return [buttons[index: index + 2] for index in range(0, len(buttons), 2)]


def set_line(position: int, item: WorkoutSet) -> str:
    weight = {
        LoadKind.KG: f"{number(item.kg)} кг",
        LoadKind.PER_HAND: f"{number(item.kg)} кг на руку",
        LoadKind.PER_SIDE: f"{number(item.kg)} кг на сторону",
        LoadKind.BODYWEIGHT: "свой вес",
    }[item.load]
    line = f"{position}. {weight} × {item.reps}"
    if item.is_warmup:
        line += " · разминка"
    if item.rir is not None:
        line += f" · RIR {item.rir}"
    if item.note:
        line += f" · {_clip(item.note, SET_NOTE)}"
    return line


def compact(sets: tuple[WorkoutSet, ...]) -> str:
    """One line for a session: «60×12 · 70×10» with a shared unit named once."""
    if not sets:
        return "только заметка"
    kinds = {item.load for item in sets}
    if kinds == {LoadKind.BODYWEIGHT}:
        return "свой вес × " + " · ".join(str(item.reps) for item in sets)
    if len(kinds) == 1:
        suffix = {LoadKind.PER_HAND: " (на руку)", LoadKind.PER_SIDE: " (на сторону)"}
        return " · ".join(f"{number(i.kg)}×{i.reps}" for i in sets) + suffix.get(
            next(iter(kinds)), ""
        )
    marks = {LoadKind.KG: "", LoadKind.PER_HAND: "/рука", LoadKind.PER_SIDE: "/сторона"}
    return " · ".join(
        f"св.вес×{i.reps}" if i.load is LoadKind.BODYWEIGHT
        else f"{number(i.kg)}{marks[i.load]}×{i.reps}"
        for i in sets
    )


def _entry_lines(entry: EntryView) -> list[str]:
    lines = [escape(set_line(n, item)) for n, item in enumerate(entry.sets, 1)]
    if entry.session_note:
        lines.append(f"💬 {escape(_clip(entry.session_note, LONG_NOTE))}")
    if entry.plan:
        lines.append(f"🎯 В следующий раз: {escape(_clip(entry.plan, LONG_NOTE))}")
    return lines


def _fit(text: str, markup: InlineKeyboardMarkup | None = None) -> Rendered | None:
    if len(text) <= MAX_TEXT:
        return None
    plain = unescape(re.sub(r"<[^>]+>", "", text))
    return Rendered(_clip(plain, MAX_TEXT), markup, html=False)


def _head(view: CardView) -> list[str]:
    lines = [f"✅ {escape(notice)}" for notice in view.notices]
    if view.warning:
        lines.append(f"⚠️ {escape(view.warning)}")
    if lines:
        lines.append("")
    lines.append(f"<b>{day_label(view.date, view.today)}</b>")
    return lines


def _undo(view: CardView) -> tuple[str, CallbackData] | None:
    if view.undo_profile:
        return ("↩️ Отменить", UndoProfileData(id=view.undo_profile))
    if view.undo_rename:
        return ("↩️ Отменить", UndoRenameData(id=view.undo_rename))
    if view.undo_revision:
        return ("↩️ Отменить", UndoData(rev=view.undo_revision))
    return None


def _transcript(view: CardView | ProfileView) -> list[str]:
    if not view.transcript:
        return []
    return ["", f"🎙 <i>«{escape(_clip(view.transcript, LONG_NOTE))}»</i>"]


def card(view: CardView) -> Rendered:
    """The exercise in focus, or the whole day without a focus."""
    if view.exercise is None:
        return day_card(view)
    lines = _head(view)
    lines += ["", f"🏋️ <b>{escape(view.exercise)}</b>"]
    entry = view.entry
    if entry is not None:
        lines += _entry_lines(entry)
    if entry is None or not entry.sets:
        lines.append(
            "Подходов пока нет. Скажите, например: «60 на 12»."
            if view.date == view.today else "Подходов нет."
        )
    if view.previous:
        lines.append(
            f"<i>Прошлый раз, {short_date(view.previous.date, view.today)}: "
            f"{escape(compact(view.previous.sets))}</i>"
        )
        if view.previous.plan and (entry is None or not entry.sets):
            lines.append(f"<i>🎯 План: {escape(_clip(view.previous.plan, LONG_NOTE))}</i>")
    lines += _transcript(view)
    actions: list[tuple[str, CallbackData]] = []
    if undo := _undo(view):
        actions.append(undo)
    if view.can_repeat and view.exercise_id is not None:
        actions.append(("🔁 Как в прошлый раз", RepeatData(ex=view.exercise_id)))
    rows = [actions, [
        ("📖 История", HistoryData(ex=view.exercise_id, off=0)),
        ("✏️ Название", RenameData(ex=view.exercise_id)),
    ], [
        ("📅 День", DayData(day=day_code(view.date))),
        ("📋 Упражнения", ListData(off=0)),
    ]]
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def day_card(view: CardView) -> Rendered:
    """A training day: every exercise with its sets, and steps to the days around it."""
    lines = _head(view)
    entries = view.others
    if entries:
        sets = sum(len(entry.sets) for entry in entries)
        lines.append(plural(len(entries), EXERCISES) + (f" · {plural(sets, SETS)}" if sets else ""))
        for entry in entries:
            lines += ["", f"<b>{escape(entry.exercise)}</b>"]
            if entry.sets:
                lines.append(escape(compact(entry.sets)))
            if entry.session_note:
                lines.append(f"💬 {escape(_clip(entry.session_note, DAY_NOTE))}")
            if entry.plan:
                lines.append(f"🎯 План: {escape(_clip(entry.plan, DAY_NOTE))}")
    elif view.date == view.today:
        lines += ["", "Записей нет. Продиктуйте упражнение и подходы: «жим лёжа 60 на 12»."]
    else:
        lines += ["", "В этот день тренировок не записано."]
    lines += _transcript(view)
    rows: list[list[tuple[str, CallbackData]]] = []
    if undo := _undo(view):
        rows.append([undo])
    rows += _pairs([
        (entry.exercise, ExerciseData(ex=entry.exercise_id, day=day_code(view.date)))
        for entry in entries[:DAY_BUTTONS]
    ])
    steps = []
    if view.earlier:
        steps.append((f"← {day_button(view.earlier, view.today)}",
                      DayData(day=day_code(view.earlier))))
    if view.later:
        steps.append((f"{day_button(view.later, view.today)} →",
                      DayData(day=day_code(view.later))))
    rows.append(steps)
    if any(not item.is_warmup for entry in entries for item in entry.sets):
        rows.append([("📸 Поделиться", ShareData(day=day_code(view.date)))])
    rows.append([("📅 Тренировки", DaysData(off=0)), ("📋 Упражнения", ListData(off=0))])
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def days(view: DaysView) -> Rendered:
    today = view.today
    if not view.items and not view.offset:
        return Rendered(
            "Пока нет ни одной тренировки. Продиктуйте упражнение и подходы: «жим лёжа 60 на 12»."
        )
    lines = ["<b>📅 Тренировки по дням</b>"]
    if not view.items:
        lines += ["", "Раньше записей нет."]
    for item in view.items:
        count = plural(len(item.exercises), EXERCISES)
        if item.set_count:
            count += f", {plural(item.set_count, SETS)}"
        lines += [
            "",
            f"<b>{day_label(item.date, today)}</b> · {count}",
            escape(_clip(", ".join(item.exercises), LONG_NOTE)),
        ]
    rows = _pairs([
        (day_button(item.date, today), DayData(day=day_code(item.date))) for item in view.items
    ])
    navigation = []
    if view.offset:
        navigation.append(("← Новее", DaysData(off=max(0, view.offset - view.page_size))))
    if view.has_more:
        navigation.append(("Раньше →", DaysData(off=view.offset + view.page_size)))
    rows += [navigation, [("📋 Упражнения", ListData(off=0))]]
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def exercises(view: ExercisesView) -> Rendered:
    if not view.total:
        text = "Пока нет ни одной записи. Продиктуйте упражнение и подходы: «жим лёжа 60 на 12»."
        return Rendered(text)
    lines = []
    if view.notice:
        lines += [f"⚠️ {escape(view.notice)}", ""]
    last = view.offset + len(view.items)
    lines.append(f"<b>📋 Мои упражнения</b> · {view.offset + 1}–{last} из {view.total}")
    lines.append("Выберите, чтобы открыть прошлый раз и историю.")
    today = view.today
    rows = [
        [(
            f"{item.name} · {short_date(item.last_date, today)}" if item.last_date else item.name,
            ExerciseData(ex=item.id),
        )]
        for item in view.items
    ]
    navigation = []
    if view.offset:
        navigation.append(("← Назад", ListData(off=max(0, view.offset - view.page_size))))
    if last < view.total:
        navigation.append(("Далее →", ListData(off=last)))
    rows += [navigation, [("📅 Тренировки по дням", DaysData(off=0))]]
    return Rendered("\n".join(lines), _keyboard(rows))


def history(view: HistoryView) -> Rendered:
    today = view.today
    lines = [f"<b>📖 {escape(view.exercise)}</b>"]
    if not view.entries:
        lines.append("Записей нет.")
    for entry in view.entries:
        lines += ["", f"<b>{day_label(entry.date, today)}</b>", *_entry_lines(entry)]
    navigation = []
    if view.offset:
        navigation.append((
            "← Новее", HistoryData(ex=view.exercise_id, off=max(0, view.offset - view.page_size))
        ))
    if view.has_more:
        navigation.append(("Раньше →", HistoryData(ex=view.exercise_id, off=view.offset + view.page_size)))
    rows = [navigation, [("⬅️ К упражнению", ExerciseData(ex=view.exercise_id))]]
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def question(view: QuestionView) -> Rendered:
    lines = [f"❓ {escape(view.text)}"]
    if view.transcript:
        lines += ["", f"🎙 <i>«{escape(_clip(view.transcript, LONG_NOTE))}»</i>"]
    rows = [[(_clip(option, 60), OptionData(pid=view.pending_id, i=i))]
            for i, option in enumerate(view.options)]
    rows.append([("✖️ Отмена", CancelData(pid=view.pending_id))])
    return Rendered("\n".join(lines), _keyboard(rows))


def program(view: ProgramView) -> Rendered:
    lines = []
    if view.notice:
        lines += [f"ℹ️ {escape(view.notice)}", ""]
    lines.append("<b>🗓 Программа тренировок</b>")
    if view.goal:
        lines.append(f"Цель: {escape(_clip(view.goal, LONG_NOTE))}")
    else:
        lines.append("Цель не указана. Напишите /program и цель, например:")
        lines.append("<i>/program набрать мышечную массу</i>")
    lines.append(
        f"Текущая программа — от {short_date(view.program_date, view.today)}."
        if view.program_date else "Сохранённой программы пока нет."
    )
    if view.generating:
        lines.append("⏳ Новая программа составляется, пришлю её отдельным сообщением.")
    elif view.available_on:
        lines.append(
            f"Новую можно составить с {short_date(view.available_on, view.today)}: "
            "программа генерируется раз в 30 дней."
        )
    if view.warning and not view.generating and view.available_on is None:
        lines += ["", f"⚠️ {escape(view.warning)}"]
    rows: list[list[tuple[str, CallbackData]]] = []
    if view.picking:
        lines += ["", "Сколько тренировок в неделю?"]
        rows.append([(str(n), ProgramData(act="g", n=n)) for n in (2, 3, 4, 5, 6)])
        rows.append([("🤖 На усмотрение тренера", ProgramData(act="g", n=0))])
        rows.append([("✖️ Отмена", ProgramData(act="o"))])
    else:
        if view.program_id:
            rows.append([("📋 Моя программа", ProgramData(act="s"))])
        if view.goal and view.available_on is None and not view.generating:
            label = "✨ Новая программа" if view.program_id else "✨ Составить программу"
            rows.append([(label, ProgramData(act="p"))])
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def profile(view: ProfileView) -> Rendered:
    """Everything known about the person, the empty fields and how to fill them."""
    lines = [f"✅ {escape(notice)}" for notice in view.notices]
    if view.warning:
        lines.append(f"⚠️ {escape(view.warning)}")
    if lines:
        lines.append("")
    lines.append("<b>👤 О себе</b>")
    filled = [item for item in view.items if item.value is not None]
    for item in filled:
        line = f"{item.label}: <b>{escape(item.value)}</b>"
        if item.stated_on:
            line += f" · {short_date(item.stated_on, view.today)}"
        lines.append(line)
    if view.notes:
        lines += ["", "<b>📝 Заметки</b>"]
        lines += [
            f"{n}. {escape(note.text)} · {short_date(note.date, view.today)}"
            for n, note in enumerate(view.notes, 1)
        ]
    rows: list[list[tuple[str, CallbackData]]] = []
    if view.clearing:
        lines += ["", "Что удалить? Удалённое можно вернуть кнопкой «↩️ Отменить»."]
        rows += _pairs([(f"🗑 {i.label}", ProfileData(act="d", key=i.key)) for i in filled])
        rows += [
            [(f"🗑 {n}. {_clip(note.text, 40)}", ProfileData(act="n", key=note.id))]
            for n, note in enumerate(view.notes, 1)
        ]
        rows += [[("🗑 Удалить всё", ProfileData(act="a"))], [("⬅️ Назад", ProfileData())]]
    else:
        empty = [item for item in view.items if item.value is None]
        if empty:
            lines += ["", "<b>Не указано</b> — просто скажите или напишите:"]
            lines += [f"• {i.label}: «{PROFILE_EXAMPLES[i.key]}»" for i in empty]
        if not view.notes:
            lines += ["", "📝 Заметок нет. Добавить: «запомни: тренируюсь по утрам»."]
        lines += ["", "<i>Тренер и /program видят ровно эти данные. Исправить — сообщением.</i>"]
        lines += _transcript(view)
        if view.undo_id:
            rows.append([("↩️ Отменить", UndoProfileData(id=view.undo_id))])
        if filled or view.notes:
            rows.append([("🗑 Удалить данные", ProfileData(act="c"))])
        rows.append([("📅 Сегодня", DayData(day=0))])
    text, markup = "\n".join(lines), _keyboard(rows)
    return _fit(text, markup) or Rendered(text, markup)


def render(view: View) -> Rendered:
    if isinstance(view, CardView):
        return card(view)
    if isinstance(view, ExercisesView):
        return exercises(view)
    if isinstance(view, HistoryView):
        return history(view)
    if isinstance(view, DaysView):
        return days(view)
    if isinstance(view, QuestionView):
        return question(view)
    if isinstance(view, ProgramView):
        return program(view)
    if isinstance(view, ProfileView):
        return profile(view)
    if isinstance(view, HelpView):
        return Rendered(HELP)
    if isinstance(view, MessageView):
        return Rendered(view.text, html=False)
    raise TypeError(f"unknown view {type(view).__name__}")
