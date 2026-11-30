"""Поиск словарных названий в тексте без ложных срабатываний на вложенных названиях."""

import re

from assistant.infra.grounding import find_names


def _inflected(name: str) -> re.Pattern:
    stems = (re.escape(word[: max(4, len(word) - 2)]) + r"\w*" for word in name.lower().split())
    return re.compile(r"(?<!\w)" + r"\s+".join(stems))


def exact_names(text: str, vocabulary: dict[str, list[str]], inflected: bool = False) -> list[tuple[str, str]]:
    lowered = text.lower()
    kept = set()
    # «компрессор» входит в «КомпрессорМаш»: длинные названия вычёркиваются из текста раньше коротких.
    for kind, name in sorted(find_names(text, vocabulary), key=lambda item: -len(item[1])):
        needle = name.lower()
        if needle in lowered:
            kept.add((kind, name))
            lowered = lowered.replace(needle, " " * len(needle))
    known = [(kind, name) for kind, names in vocabulary.items() for name in names]
    if inflected:
        for kind, name in sorted(known, key=lambda item: -len(item[1])):
            pattern = _inflected(name)
            if (kind, name) not in kept and pattern.search(lowered):
                kept.add((kind, name))
                lowered = pattern.sub(lambda match: " " * len(match.group()), lowered)
    return [item for item in known if item in kept]
