from __future__ import annotations

import re

NONVERBAL_TAGS = [
    "LAUGH",
    "SIGH",
    "BREATH",
    "COUGH",
    "THROAT_CLEAR",
    "CRY",
    "GASP",
    "PAUSE",
    "DISTRESS_SOUND",
]

NONVERBAL_TAGS_NO_DURATION = [t for t in NONVERBAL_TAGS if t != "PAUSE"]

EMOTION_TAGS = [
    "NEUTRAL",
    "HAPPY",
    "SAD",
    "ANGRY",
    "ANXIOUS",
    "FLAT",
    "EXCITED",
]

SILENCE_TAG = "SILENCE"

MIN_EXAMPLES_PER_CATEGORY = 200

PAUSE_TAG_RE = re.compile(r"^\[PAUSE:(\d+(?:\.\d+)?)s\]$", re.IGNORECASE)
EMOTION_TAG_RE = re.compile(r"^\[EMOTION:([A-Za-z]+)\]$", re.IGNORECASE)
BARE_TAG_RE = re.compile(r"^\[([A-Za-z_]+)\]$", re.IGNORECASE)
ANY_TAG_RE = re.compile(r"\[[^\[\]]+\]")

def format_pause_tag(seconds: float) -> str:
    return f"[PAUSE:{seconds:.1f}s]"

def format_emotion_tag(emotion: str) -> str:
    if emotion not in EMOTION_TAGS:
        raise ValueError(f"unknown emotion tag: {emotion!r}")
    return f"[EMOTION:{emotion}]"

def format_nonverbal_tag(tag: str) -> str:
    if tag not in NONVERBAL_TAGS_NO_DURATION:
        raise ValueError(f"unknown or duration-bearing non-verbal tag: {tag!r}")
    return f"[{tag}]"

def all_special_tokens() -> list[str]:
    tokens = [f"[{t}]" for t in NONVERBAL_TAGS_NO_DURATION]
    tokens.append("[PAUSE")
    tokens.extend(f"[EMOTION:{e}]" for e in EMOTION_TAGS)
    tokens.append(f"[{SILENCE_TAG}]")
    return tokens
