"""
Shared paralinguistic tag vocabulary.

This is the single source of truth for tag names used by:
  - training-target construction (data/build_training_set.py)
  - the fine-tuned decoder's special tokens (model/tokenizer_setup.py)
  - the Layer 2 classifier head's label set (model/classifier_head.py)
  - evaluation (eval/compute_tag_f1.py, eval/compute_hallucination_rate.py)
  - the deterministic textualizer (postprocess/textualize.py)

Do not redefine these lists elsewhere — import from here.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Non-verbal vocalization categories. PAUSE is special: it always carries a
# duration argument, e.g. "[PAUSE:1.2s]", rather than appearing bare.
# DISTRESS_SOUND is the fallback bucket for rare categories collapsed during
# data preparation (see data/normalize_labels.py) because they had fewer than
# MIN_EXAMPLES_PER_CATEGORY training examples.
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

# Non-verbal categories that never take a duration argument (all of them
# except PAUSE). Useful for validating/parsing tag strings.
NONVERBAL_TAGS_NO_DURATION = [t for t in NONVERBAL_TAGS if t != "PAUSE"]

# Utterance-level emotion labels. Exactly one EMOTION tag is emitted per
# utterance, appended at the end.
EMOTION_TAGS = [
    "NEUTRAL",
    "HAPPY",
    "SAD",
    "ANGRY",
    "ANXIOUS",
    "FLAT",
    "EXCITED",
]

# Special control tag for silence-only / non-speech input (see Edge Cases in
# the project spec). Not part of NONVERBAL_TAGS because it replaces the
# entire transcript rather than annotating a point within it.
SILENCE_TAG = "SILENCE"

# Rare-category collapse threshold, referenced by data/normalize_labels.py.
MIN_EXAMPLES_PER_CATEGORY = 200

# ---------------------------------------------------------------------------
# Inline formats
# ---------------------------------------------------------------------------
#   Non-verbal event -> "[TAG]"                inserted at point of occurrence
#   Pause             -> "[PAUSE:<seconds>s]"   one decimal place
#   Emotion           -> "[EMOTION:<tag>]"      appended once at utterance end
#   Silence           -> "[SILENCE]"            replaces the entire transcript

PAUSE_TAG_RE = re.compile(r"^\[PAUSE:(\d+(?:\.\d+)?)s\]$", re.IGNORECASE)
# IGNORECASE matters here: the project's own required example uses lowercase
# ("[EMOTION:flat]"), and decoder-generated text isn't guaranteed to match
# the canonical uppercase casing used in training targets. Every caller that
# extracts group(1) already normalizes with .upper() before comparing
# against the canonical NONVERBAL_TAGS / EMOTION_TAGS lists.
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
    """Every literal tag token to register with the tokenizer.

    PAUSE is registered as a bare marker "[PAUSE]"; the duration is generated
    as ordinary numeral/unit tokens following it (":1.2s]") rather than as a
    combinatorial explosion of one special token per duration value. See
    model/tokenizer_setup.py for how the two are stitched back together.
    """
    tokens = [f"[{t}]" for t in NONVERBAL_TAGS_NO_DURATION]
    tokens.append("[PAUSE")
    tokens.extend(f"[EMOTION:{e}]" for e in EMOTION_TAGS)
    tokens.append(f"[{SILENCE_TAG}]")
    return tokens
