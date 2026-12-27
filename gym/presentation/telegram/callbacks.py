from datetime import date

from aiogram.filters.callback_data import CallbackData

from ...application.views import (
    CancelPending,
    ChooseOption,
    ForgetProfile,
    GenerateProgram,
    ListDays,
    ListExercises,
    OpenDay,
    OpenExercise,
    OpenHistory,
    OpenProfile,
    OpenProgram,
    PickProgram,
    ProgramAction,
    Refresh,
    RenameExercise,
    RepeatLast,
    ShowProgram,
    Undo,
    UserAction,
)


class UndoData(CallbackData, prefix="u"):
    rev: int


class UndoRenameData(CallbackData, prefix="n"):
    id: int


class RenameData(CallbackData, prefix="e"):
    ex: int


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


class UndoProfileData(CallbackData, prefix="v"):
    id: str


class ProfileData(CallbackData, prefix="f"):
    act: str = "o"  # o: open, c: choose what to delete, d: delete a field, n: a note, a: all
    key: str = ""   # the field for d, the note id for n


class ShareData(CallbackData, prefix="s"):
    day: int  # day_code of the training day to draw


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
        if prefix == "n":
            return Undo(rename_id=UndoRenameData.unpack(data).id)
        if prefix == "v":
            return Undo(profile_id=UndoProfileData.unpack(data).id)
        if prefix == "f":
            item = ProfileData.unpack(data)
            if item.act == "a":
                return ForgetProfile()
            if item.act == "d" and item.key:
                return ForgetProfile(key=item.key)
            if item.act == "n" and item.key:
                return ForgetProfile(note_id=item.key)
            return OpenProfile(clearing=item.act == "c")
        if prefix == "e":
            return RenameExercise(RenameData.unpack(data).ex)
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
