from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS_NO_DURATION

NVSPEECH_NONVERBAL_MAP: dict[str, str] = {
    "laugh": "LAUGH", "laughter": "LAUGH", "chuckle": "LAUGH", "giggle": "LAUGH",
    "sigh": "SIGH", "sighing": "SIGH",
    "breath": "BREATH", "breathing": "BREATH", "inhale": "BREATH", "exhale": "BREATH",
    "cough": "COUGH", "coughing": "COUGH",
    "throat clearing": "THROAT_CLEAR", "throat_clear": "THROAT_CLEAR", "clear throat": "THROAT_CLEAR",
    "cry": "CRY", "crying": "CRY", "sob": "CRY", "sobbing": "CRY",
    "gasp": "GASP", "gasping": "GASP",
    "moan": "DISTRESS_SOUND", "groan": "DISTRESS_SOUND", "whimper": "DISTRESS_SOUND",
    "sniff": "DISTRESS_SOUND", "sniffle": "DISTRESS_SOUND", "yawn": "DISTRESS_SOUND",
    "stutter": "DISTRESS_SOUND", "hesitation": "DISTRESS_SOUND", "filler": "DISTRESS_SOUND",
    "mumble": "DISTRESS_SOUND", "whisper": "DISTRESS_SOUND", "screech": "DISTRESS_SOUND",
    "grunt": "DISTRESS_SOUND", "hiccup": "DISTRESS_SOUND", "swallow": "DISTRESS_SOUND",
    "lip smack": "DISTRESS_SOUND", "click": "DISTRESS_SOUND", "clear_throat": "THROAT_CLEAR",
}

NONVERBALTTS_EMOJI_MAP: dict[str, str] = {
    "🌬️": "BREATH", "🌬": "BREATH",
    "🤣": "LAUGH",
    "😷": "COUGH",
    "😤": "DISTRESS_SOUND",
    "😖": "DISTRESS_SOUND",
    "👃": "DISTRESS_SOUND",
    "🗣️": "DISTRESS_SOUND", "🗣": "DISTRESS_SOUND",
    "🤧": "DISTRESS_SOUND",
    "😴": "DISTRESS_SOUND",
    "🐖": "DISTRESS_SOUND",
}

NONVERBALTTS_NONVERBAL_MAP: dict[str, str] = {**NVSPEECH_NONVERBAL_MAP, **NONVERBALTTS_EMOJI_MAP}

NONVERBALTTS_EMOTION_MAP: dict[str, str] = {
    "neutral": "NEUTRAL", "happy": "HAPPY", "happiness": "HAPPY", "joy": "HAPPY",
    "sad": "SAD", "sadness": "SAD",
    "angry": "ANGRY", "anger": "ANGRY",
    "anxious": "ANXIOUS", "fear": "ANXIOUS", "fearful": "ANXIOUS", "worried": "ANXIOUS",
    "flat": "FLAT", "bored": "FLAT", "monotone": "FLAT",
    "excited": "EXCITED", "surprise": "EXCITED", "surprised": "EXCITED",
    "disgusted": "NEUTRAL", "disgust": "NEUTRAL", "other": "NEUTRAL",
}

IEMOCAP_EMOTION_MAP: dict[str, str] = {
    "neu": "NEUTRAL", "neutral": "NEUTRAL",
    "hap": "HAPPY", "happiness": "HAPPY", "happy": "HAPPY",
    "exc": "EXCITED", "excited": "EXCITED",
    "sad": "SAD", "sadness": "SAD",
    "ang": "ANGRY", "anger": "ANGRY", "angry": "ANGRY",
    "fru": "ANGRY", "frustration": "ANGRY", "frustrated": "ANGRY",
    "fea": "ANXIOUS", "fear": "ANXIOUS",
    "sur": "NEUTRAL", "surprise": "NEUTRAL",
    "dis": "NEUTRAL", "disgust": "NEUTRAL",
    "oth": "NEUTRAL", "other": "NEUTRAL", "xxx": "NEUTRAL",
}

MELD_EMOTION_MAP: dict[str, str] = {
    "neutral": "NEUTRAL",
    "joy": "HAPPY",
    "sadness": "SAD",
    "anger": "ANGRY",
    "fear": "ANXIOUS",
    "surprise": "NEUTRAL",
    "disgust": "NEUTRAL",
}

SOURCE_NONVERBAL_MAPS = {
    "nvspeech": NVSPEECH_NONVERBAL_MAP,
    "nonverbaltts": NONVERBALTTS_NONVERBAL_MAP,
}
SOURCE_EMOTION_MAPS = {
    "nonverbaltts": NONVERBALTTS_EMOTION_MAP,
    "iemocap": IEMOCAP_EMOTION_MAP,
    "meld": MELD_EMOTION_MAP,
}

@dataclass
class MappingAudit:
    source: str
    kind: str
    seen: Counter = field(default_factory=Counter)
    mapped: Counter = field(default_factory=Counter)
    unmapped: Counter = field(default_factory=Counter)
    raw_label_target: dict = field(default_factory=dict)

    def record(self, raw_label: str, target: str | None) -> None:
        self.seen[raw_label] += 1
        self.raw_label_target[raw_label] = target
        if target is None:
            self.unmapped[raw_label] += 1
        else:
            self.mapped[target] += 1

    def print_table(self) -> None:
        print(f"\n=== Label mapping audit: {self.source} ({self.kind}) ===")
        print(f"{'raw label':30s} {'count':>8s}  ->  target")
        for raw, count in self.seen.most_common():
            target = self.raw_label_target.get(raw)
            arrow = f"-> {target}" if target else "-> ** UNMAPPED, please extend the map **"
            print(f"{raw:30s} {count:8d}  {arrow}")
        if self.unmapped:
            total_unmapped = sum(self.unmapped.values())
            print(
                f"\nWARNING: {total_unmapped} examples across "
                f"{len(self.unmapped)} raw label(s) had no mapping and were dropped."
            )

def _lookup(source: str, kind: str, raw_label: str) -> str | None:
    key = raw_label.strip().lower()
    table = (SOURCE_NONVERBAL_MAPS if kind == "nonverbal" else SOURCE_EMOTION_MAPS).get(source, {})
    return table.get(key)

def normalize_label(source: str, kind: str, raw_label: str, audit: MappingAudit | None = None) -> str | None:
    target = _lookup(source, kind, raw_label)
    if audit is not None:
        audit.record(raw_label, target)
    if target is not None:
        valid = NONVERBAL_TAGS_NO_DURATION if kind == "nonverbal" else EMOTION_TAGS
        assert target in valid, f"map for {source}/{kind} points at unknown tag {target!r}"
    return target


def normalize_dataset_labels(
    source: str, kind: str, raw_labels: list[str]
) -> tuple[list[str | None], MappingAudit]:
    audit = MappingAudit(source=source, kind=kind)
    normalized = [normalize_label(source, kind, raw, audit) for raw in raw_labels]
    return normalized, audit


def write_mapping_report(audits: list[MappingAudit], out_path: str) -> None:
    lines = ["# Label Mapping Report", ""]
    for audit in audits:
        lines.append(f"## {audit.source} ({audit.kind})")
        lines.append("")
        lines.append("| raw label | count | target |")
        lines.append("|---|---:|---|")
        for raw, count in audit.seen.most_common():
            target = audit.raw_label_target.get(raw) or "**UNMAPPED**"
            lines.append(f"| {raw} | {count} | {target} |")
        lines.append("")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")
