from datetime import date

from aiogram.filters.callback_data import CallbackData

from ...application.views import (
    CancelPending,
    ChooseOption,
    GenerateProgram,
    ListDays,
    ListExercises,
    OpenDay,
    OpenExercise,
    OpenHistory,
    OpenProgram,
    PickProgram,
    ProgramAction,
    Refresh,
    RepeatLast,
    ShowProgram,
    Undo,
    UserAction,
)


class UndoData(CallbackData, prefix="u"):
    rev: int


class ExerciseData(CallbackData, prefix="x"):
    ex: int
    day: int = 0


class RepeatData(CallbackData, prefix="r"):
    ex: int


class HistoryData(CallbackData, prefix="h"):
    ex: int
    off: int = 0


class ListData(CallbackData, prefix="l"):
    off: int = 0


class OptionData(CallbackData, prefix="o"):
    pid: str
    i: int


class CancelData(CallbackData, prefix="c"):
    pid: str = ""


class DayData(CallbackData, prefix="d"):
    day: int = 0


class DaysData(CallbackData, prefix="w"):
    off: int = 0


class ProgramData(CallbackData, prefix="p"):
    act: str  # o: open, s: show, p: pick days, g: generate
    n: int = 0  # days a week for g; 0 lets the coach choose


def decode_program(data: str | None) -> ProgramAction:
    try:
        item = ProgramData.unpack(data or "")
    except (ValueError, TypeError):
        return OpenProgram()
    if item.act == "s":
        return ShowProgram()
    if item.act == "p":
        return PickProgram()
    if item.act == "g":
        return GenerateProgram(item.n or None)
    return OpenProgram()


def day_code(day: date | None) -> int:
    return int(f"{day:%Y%m%d}") if day else 0


def _day(code: int) -> date | None:
    if not code:
        return None
    return date(code // 10000, code // 100 % 100, code % 100)


def decode(data: str | None) -> UserAction:
    """Unknown payloads, including buttons of the previous bot version, just refresh."""
    try:
        prefix = (data or "").split(":", 1)[0]
        if prefix == "u":
            return Undo(UndoData.unpack(data).rev or None)
        if prefix == "x":
            item = ExerciseData.unpack(data)
            return OpenExercise(item.ex, _day(item.day))
        if prefix == "r":
            return RepeatLast(RepeatData.unpack(data).ex)
        if prefix == "h":
            item = HistoryData.unpack(data)
            return OpenHistory(item.ex, item.off)
        if prefix == "l":
            return ListExercises(ListData.unpack(data).off)
        if prefix == "o":
            item = OptionData.unpack(data)
            return ChooseOption(item.pid, item.i)
        if prefix == "c":
            return CancelPending(CancelData.unpack(data).pid or None)
        if prefix == "d":
            return OpenDay(_day(DayData.unpack(data).day))
        if prefix == "w":
            return ListDays(DaysData.unpack(data).off)
    except (ValueError, TypeError):
        pass
    return Refresh()
