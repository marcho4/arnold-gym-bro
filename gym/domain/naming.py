from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import TypeVar

from .errors import DomainError

MAX_NAME = 200
SIMILAR = 0.5  # SequenceMatcher ratio for «looks like the same name»
# Words that point at an exercise without naming it: «тот же тренажёр».
FILLER = frozenset({"тот", "этот", "же", "самый", "тренажёр", "тренажер", "упражнение"})

T = TypeVar("T")


def normalize_name(name: str) -> str:
    """The unique key of an exercise. Matches values stored by every earlier version."""
    return " ".join(name.split()).lower()


def clean_name(name: str) -> str:
    """A display name: single spaces and a capital first letter."""
    if not isinstance(name, str):
        raise DomainError("Укажите упражнение.")
    cleaned = " ".join(name.split())
    if not cleaned or len(cleaned) > MAX_NAME:
        raise DomainError("Название упражнения должно содержать от 1 до 200 символов.")
    return cleaned[0].upper() + cleaned[1:]


def fold_name(name: str) -> str:
    """The key two names share when they differ only by case, spaces or «ё»."""
    return normalize_name(name).replace("ё", "е")


def _same_stem(left: str, right: str) -> bool:
    # «жиме» ~ «жим», «тяге» ~ «тяга», «присед» ~ «приседания».
    if min(len(left), len(right)) >= 3 and (left.startswith(right) or right.startswith(left)):
        return True
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    return common >= max(3, min(len(left), len(right)) - 1)


def find_candidates(query: str, items: Iterable[T], name_of=lambda item: item.name) -> list[T]:
    """Known exercises a reference may mean. An exact name always wins alone.

    Only a one-word reference («жим», «на тяге») is matched by stem. A longer new
    name is a new exercise and never silently becomes an alias of an old one,
    unless it says «тот же …».
    """
    items = list(items)
    exact = normalize_name(query)
    for item in items:
        if normalize_name(name_of(item)) == exact:
            return [item]
    normal = fold_name(query)
    for item in items:
        if fold_name(name_of(item)) == normal:
            return [item]
    raw_words = normal.split()
    words = [word for word in raw_words if word not in FILLER]
    if not words or (len(words) > 1 and len(words) == len(raw_words)):
        return []
    found = []
    for item in items:
        name_words = [own for own in fold_name(name_of(item)).split() if len(own) >= 3]
        if all(any(_same_stem(word, own) for own in name_words) for word in words):
            found.append(item)
    return found


def similar(name: str, items: Iterable[T], limit: int, name_of=lambda item: item.name) -> list[T]:
    """Up to ``limit`` items whose names look like ``name``, then the most recent ones.

    ``items`` are expected newest first; that order breaks ties and fills the rest.
    """
    items = list(items)
    target = fold_name(name)
    scored = [
        (SequenceMatcher(None, target, fold_name(name_of(item))).ratio(), -index, item)
        for index, item in enumerate(items)
    ]
    close = [item for ratio, _, item in sorted(scored, key=lambda x: x[:2], reverse=True)
             if ratio >= SIMILAR]
    rest = [item for item in items if not any(item is chosen for chosen in close)]
    return [*close, *rest][:limit]
