from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import yaml

from data.audio_preprocessing import is_effectively_silent, load_audio
from data.normalize_labels import (
    MappingAudit,
    normalize_label,
    write_mapping_report,
)
from data.tag_schema import (
    EMOTION_TAGS,
    NONVERBAL_TAGS_NO_DURATION,
    MIN_EXAMPLES_PER_CATEGORY,
    format_emotion_tag,
    format_nonverbal_tag,
    format_pause_tag,
)

@dataclass
class RawExample:
    audio_path: str
    words: list[str]
    events: list[tuple[int, str, str | float]] = field(default_factory=list)
    emotion_raw: str | None = None
    source: str = ""

@dataclass
class BuiltExample:
    audio_path: str
    tagged_text: str
    source: str
    tag_categories: set[str]

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def _parse_bracket_annotated_text(text: str) -> tuple[list[str], list[tuple[int, str, str]]]:
    words: list[str] = []
    events: list[tuple[int, str, str]] = []
    for tok in text.split():
        m = re.match(r"^\[([^\[\]]+)\]$", tok)
        if m:
            events.append((len(words), "nonverbal", m.group(1)))
        else:
            words.append(tok)
    return words, events


_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF☀-➿️]"
)


def _parse_emoji_annotated_text(text: str) -> tuple[list[str], list[tuple[int, str, str]]]:
    words: list[str] = []
    events: list[tuple[int, str, str]] = []
    for tok in text.split():
        stripped = _EMOJI_RE.sub("", tok)
        emojis = [e for e in _EMOJI_RE.findall(tok) if e not in ("️", "︎")]
        for emoji in emojis:
            events.append((len(words), "nonverbal", emoji))
        if stripped:
            words.append(stripped)
    return words, events


def _audio_out_path(cache_dir: str, source: str, split: str, idx: int) -> str:
    return os.path.join(cache_dir, source, f"{split}_{idx:06d}.wav")


def extract_nvspeech(raw_dir: str, cache_dir: str) -> list[RawExample]:
    from datasets import load_from_disk

    from data.audio_preprocessing import materialize_hf_audio

    ds = load_from_disk(os.path.join(raw_dir, "nvspeech"))
    text_field_candidates = ["text", "caption", "transcription", "json_text"]
    out = []
    for split_name in ds.keys() if hasattr(ds, "keys") else ["train"]:
        split = ds[split_name] if hasattr(ds, "keys") else ds
        for i, row in enumerate(split):
            text_field = next((f for f in text_field_candidates if f in row), None)
            if text_field is None:
                raise KeyError(
                    f"none of {text_field_candidates} found in an Emilia-NV row; "
                    f"actual keys: {list(row.keys())} — update text_field_candidates"
                )
            words, events = _parse_bracket_annotated_text(row[text_field])
            audio_path = _audio_out_path(cache_dir, "nvspeech", split_name, i)
            materialize_hf_audio(row["audio"], audio_path)
            out.append(RawExample(audio_path, words, events, None, "nvspeech"))
    return out


def extract_nonverbaltts(raw_dir: str, cache_dir: str) -> list[RawExample]:
    from datasets import load_from_disk

    from data.audio_preprocessing import materialize_hf_audio

    ds = load_from_disk(os.path.join(raw_dir, "nonverbaltts"))
    out = []
    for split_name in ds.keys() if hasattr(ds, "keys") else ["train"]:
        split = ds[split_name] if hasattr(ds, "keys") else ds
        for i, row in enumerate(split):
            if not row.get("Result"):
                continue
            words, events = _parse_emoji_annotated_text(row["Result"])
            audio_path = _audio_out_path(cache_dir, "nonverbaltts", split_name, i)
            materialize_hf_audio(row["audio"], audio_path)
            out.append(RawExample(audio_path, words, events, row.get("Emotion"), "nonverbaltts"))
    return out


def extract_iemocap(raw_dir: str, cache_dir: str) -> list[RawExample]:
    from datasets import load_from_disk

    from data.audio_preprocessing import materialize_hf_audio

    ds = load_from_disk(os.path.join(raw_dir, "iemocap"))
    out = []
    for split_name in ds.keys() if hasattr(ds, "keys") else ["train"]:
        split = ds[split_name] if hasattr(ds, "keys") else ds
        for i, row in enumerate(split):
            if not row.get("transcription"):
                continue
            audio_path = _audio_out_path(cache_dir, "iemocap", split_name, i)
            materialize_hf_audio(row["audio"], audio_path)
            out.append(
                RawExample(audio_path, row["transcription"].split(), [], row.get("major_emotion"), "iemocap")
            )
    return out


def extract_meld(raw_dir: str, cache_dir: str) -> list[RawExample]:
    from datasets import load_from_disk

    from data.audio_preprocessing import materialize_hf_audio

    ds = load_from_disk(os.path.join(raw_dir, "meld"))
    out = []
    for split_name in ds.keys() if hasattr(ds, "keys") else ["train"]:
        split = ds[split_name] if hasattr(ds, "keys") else ds
        for i, row in enumerate(split):
            if not row.get("Utterance"):
                continue
            audio_path = _audio_out_path(cache_dir, "meld", split_name, i)
            materialize_hf_audio(row["audio"], audio_path)
            out.append(RawExample(audio_path, row["Utterance"].split(), [], row.get("Emotion"), "meld"))
    return out


EXTRACTORS = {
    "nvspeech": extract_nvspeech,
    "nonverbaltts": extract_nonverbaltts,
    "iemocap": extract_iemocap,
    "meld": extract_meld,
}

def build_tagged_text(
    ex: RawExample,
    nonverbal_audit: MappingAudit,
    emotion_audit: MappingAudit,
    rare_category_counts: Counter,
) -> BuiltExample | None:
    words = list(ex.words)
    tag_categories: set[str] = set()

    for idx, kind, value in sorted(ex.events, key=lambda e: -e[0]):
        if kind == "nonverbal":
            target = normalize_label(ex.source, "nonverbal", str(value), nonverbal_audit)
            if target is None:
                continue
            rare_category_counts[target] += 1
            words.insert(idx, format_nonverbal_tag(target))
            tag_categories.add(target)
        elif kind == "pause":
            words.insert(idx, format_pause_tag(float(value)))
            tag_categories.add("PAUSE")

    emotion_tag = None
    if ex.emotion_raw is not None:
        emotion_tag = normalize_label(ex.source, "emotion", str(ex.emotion_raw), emotion_audit)

    tagged_words = list(words)
    if emotion_tag is not None:
        tagged_words.append(format_emotion_tag(emotion_tag))
        tag_categories.add(f"EMOTION:{emotion_tag}")

    if not tagged_words:
        return None

    return BuiltExample(
        audio_path=ex.audio_path,
        tagged_text=" ".join(tagged_words),
        source=ex.source,
        tag_categories=tag_categories,
    )


def collapse_rare_categories(
    examples: list[BuiltExample], min_examples: int
) -> list[BuiltExample]:
    counts = Counter()
    for ex in examples:
        for cat in ex.tag_categories:
            if cat in NONVERBAL_TAGS_NO_DURATION and cat != "DISTRESS_SOUND":
                counts[cat] += 1

    to_collapse = {cat for cat, n in counts.items() if n < min_examples}
    if to_collapse:
        print(f"Collapsing rare categories into DISTRESS_SOUND: {sorted(to_collapse)}")

    if not to_collapse:
        return examples

    out = []
    for ex in examples:
        text = ex.tagged_text
        for cat in to_collapse:
            text = text.replace(f"[{cat}]", "[DISTRESS_SOUND]")
        new_categories = {
            ("DISTRESS_SOUND" if c in to_collapse else c) for c in ex.tag_categories
        }
        out.append(BuiltExample(ex.audio_path, text, ex.source, new_categories))
    return out


def stratified_split(
    examples: list[BuiltExample], train: float, val: float, test: float, seed: int
) -> dict[str, list[BuiltExample]]:
    assert abs(train + val + test - 1.0) < 1e-6
    rng = random.Random(seed)

    buckets: dict[tuple[str, str], list[BuiltExample]] = defaultdict(list)
    for ex in examples:
        primary = sorted(ex.tag_categories)[0] if ex.tag_categories else "NONE"
        buckets[(ex.source, primary)].append(ex)

    splits: dict[str, list[BuiltExample]] = {"train": [], "val": [], "test": []}
    for key, bucket in buckets.items():
        rng.shuffle(bucket)
        n = len(bucket)
        n_train = int(n * train)
        n_val = int(n * val)
        splits["train"].extend(bucket[:n_train])
        splits["val"].extend(bucket[n_train:n_train + n_val])
        splits["test"].extend(bucket[n_train + n_val:])

    for name in splits:
        rng.shuffle(splits[name])
    return splits


def stratified_subsample(examples: list[BuiltExample], target_size: int, seed: int) -> list[BuiltExample]:
    if len(examples) <= target_size:
        return examples
    rng = random.Random(seed)
    buckets: dict[str, list[BuiltExample]] = defaultdict(list)
    for ex in examples:
        primary = sorted(ex.tag_categories)[0] if ex.tag_categories else "NONE"
        buckets[primary].append(ex)

    fraction = target_size / len(examples)
    out: list[BuiltExample] = []
    for bucket in buckets.values():
        rng.shuffle(bucket)
        k = max(1, round(len(bucket) * fraction))
        out.extend(bucket[:k])
    rng.shuffle(out)
    return out[:target_size]


def print_class_balance(examples: list[BuiltExample], out_path: str | None = None) -> None:
    counts = Counter()
    for ex in examples:
        for cat in ex.tag_categories:
            counts[cat] += 1

    lines = ["# Class Balance", "", f"Total examples: {len(examples)}", "", "| category | count |", "|---|---:|"]
    print(f"\n=== Class balance ({len(examples)} examples) ===")
    for cat, n in counts.most_common():
        print(f"{cat:25s} {n}")
        lines.append(f"| {cat} | {n} |")

    if out_path:
        with open(out_path, "w") as f:
            f.write("\n".join(lines))
        print(f"Wrote {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subsample", action="store_true", help="local-iteration stratified subsample")
    group.add_argument("--full", action="store_true", help="full merged set, for the final overnight run")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg["data"]["raw_dir"]
    processed_dir = cfg["data"]["processed_dir"]
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)

    cache_dir = os.path.join(processed_dir, "audio_cache")

    raw_examples: list[RawExample] = []
    for source_cfg in cfg["data"]["sources"]:
        name = source_cfg["name"]
        if name not in EXTRACTORS:
            continue
        if not os.path.isdir(os.path.join(raw_dir, name)):
            print(f"SKIPPING {name!r}: not found under {raw_dir} (not downloaded / gated / opted out).")
            continue
        print(f"Extracting {name} ...")
        raw_examples.extend(EXTRACTORS[name](raw_dir, cache_dir))

    nonverbal_audit = MappingAudit(source="ALL_SOURCES", kind="nonverbal")
    emotion_audit = MappingAudit(source="ALL_SOURCES", kind="emotion")
    rare_category_counts: Counter = Counter()

    built: list[BuiltExample] = []
    for ex in raw_examples:
        b = build_tagged_text(ex, nonverbal_audit, emotion_audit, rare_category_counts)
        if b is not None:
            built.append(b)

    write_mapping_report(
        [nonverbal_audit, emotion_audit],
        os.path.join(cfg["paths"]["results_dir"], "label_mapping.md"),
    )

    built = collapse_rare_categories(built, cfg["data"]["min_examples_per_category"])

    if args.subsample:
        built = stratified_subsample(built, cfg["data"]["local_iteration_subsample_size"], cfg["data"]["seed"])

    print_class_balance(built, os.path.join(cfg["paths"]["results_dir"], "class_balance.md"))

    splits = stratified_split(
        built,
        cfg["data"]["train_split"],
        cfg["data"]["val_split"],
        cfg["data"]["test_split"],
        cfg["data"]["seed"],
    )

    tag = "subsample" if args.subsample else "full"
    for split_name, split_examples in splits.items():
        out_path = os.path.join(processed_dir, f"{split_name}_{tag}.jsonl")
        with open(out_path, "w") as f:
            for ex in split_examples:
                f.write(json.dumps({
                    "audio_path": ex.audio_path,
                    "tagged_text": ex.tagged_text,
                    "source": ex.source,
                }) + "\n")
        print(f"Wrote {len(split_examples)} examples to {out_path}")


if __name__ == "__main__":
    main()
