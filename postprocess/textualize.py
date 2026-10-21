from __future__ import annotations

import re
from typing import Literal

Mode = Literal["natural", "descriptive"]

PAUSE_RULES: list[tuple[float, float, str]] = [
    (0.0, 0.3, ""),
    (0.3, 0.8, ","),
    (0.8, 1.5, "..."),
    (1.5, float("inf"), "...  "),
]

NONVERBAL_NATURAL = {
    "SIGH": "", "BREATH": "", "COUGH": "", "THROAT_CLEAR": "",
    "GASP": "", "LAUGH": "", "CRY": "", "DISTRESS_SOUND": "",
    "SILENCE": "",
}
NONVERBAL_DESCRIPTIVE = {
    "SIGH": "(sighs)", "BREATH": "(breathes)", "COUGH": "(coughs)",
    "THROAT_CLEAR": "(clears throat)", "GASP": "(gasps)", "LAUGH": "(laughs)",
    "CRY": "(crying)", "DISTRESS_SOUND": "(sounds distressed)",
    "SILENCE": "(silence)",
}

EMOTION_PUNCTUATION = {
    "EXCITED": "!", "ANGRY": "!", "HAPPY": "!",
    "SAD": "...", "ANXIOUS": "...", "FLAT": ".", "NEUTRAL": ".",
}

_TAG_SPLIT_RE = re.compile(r"(\[[^\[\]]+\])")
_PAUSE_RE = re.compile(r"^\[PAUSE:(\d+(?:\.\d+)?)s\]$", re.IGNORECASE)
_EMOTION_RE = re.compile(r"^\[EMOTION:([A-Za-z]+)\]$", re.IGNORECASE)
_BARE_RE = re.compile(r"^\[([A-Za-z_]+)\]$")


class TagParseError(ValueError):
    pass


def _pause_punct(seconds: float) -> str:
    for lo, hi, punct in PAUSE_RULES:
        if lo <= seconds < hi:
            return punct
    return PAUSE_RULES[-1][2]


def _tokenize(tagged_text: str) -> list[tuple[str, object]]:
    tokens: list[tuple[str, object]] = []
    for chunk in _TAG_SPLIT_RE.split(tagged_text):
        if not chunk:
            continue
        if chunk.startswith("[") and chunk.endswith("]"):
            m = _PAUSE_RE.match(chunk)
            if m:
                tokens.append(("pause", float(m.group(1))))
                continue
            m = _EMOTION_RE.match(chunk)
            if m:
                tokens.append(("emotion", m.group(1).upper()))
                continue
            m = _BARE_RE.match(chunk)
            if m:
                tag = m.group(1).upper()
                if tag not in NONVERBAL_NATURAL:
                    raise TagParseError(f"unknown tag: {chunk!r}")
                tokens.append(("nonverbal", tag))
                continue
            raise TagParseError(f"malformed tag: {chunk!r}")
        else:
            for word in chunk.split():
                tokens.append(("word", word))
    return tokens


def textualize(tagged_text: str, mode: Mode = "natural") -> str:
    if mode not in ("natural", "descriptive"):
        raise ValueError(f"unknown mode: {mode!r}")

    nonverbal_map = NONVERBAL_NATURAL if mode == "natural" else NONVERBAL_DESCRIPTIVE

    tokens = _tokenize(tagged_text)

    result = ""
    trailing_pause_len = 0
    final_emotion: str | None = None

    def append_content(text: str) -> None:
        nonlocal result, trailing_pause_len
        if not text:
            return
        if result == "" or result[-1] == " ":
            result += text
        else:
            result += " " + text
        trailing_pause_len = 0

    def append_pause_punct(punct: str) -> None:
        nonlocal result, trailing_pause_len
        if not punct or result == "":
            return
        result += punct
        trailing_pause_len = len(punct)

    for kind, value in tokens:
        if kind == "word":
            append_content(str(value))
        elif kind == "nonverbal":
            append_content(nonverbal_map[str(value)])
        elif kind == "pause":
            append_pause_punct(_pause_punct(float(value)))
        elif kind == "emotion":
            final_emotion = str(value)

    if final_emotion is not None and result != "":
        if trailing_pause_len:
            result = result[:-trailing_pause_len]
        result = result.rstrip()
        if mode == "natural":
            result += EMOTION_PUNCTUATION.get(final_emotion, ".")
        else:
            result += EMOTION_PUNCTUATION.get(final_emotion, ".")

    return result.rstrip()
