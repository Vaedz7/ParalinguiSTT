"""
Hallucination rate on the tag-free control set — a required metric, not
optional (see project spec). Any tag emitted at all on clean, tag-free
speech (no non-verbal events, neutral/unlabeled tone — e.g. a LibriSpeech
subset) is by definition a false positive with no possible correct answer.

Runs both Layer 1 (decoder tags, confidence-gated) and Layer 1+2
(classifier-merged) on the same control set and reports the rate per
pipeline, per tag category, in results/hallucination_rate.md. Whichever
pipeline wins here without meaningfully hurting F1 (see
eval/compute_tag_f1.py) is the one that ships in the demo — report both
regardless, per the spec.
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import yaml

from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE, BARE_TAG_RE, PAUSE_TAG_RE


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def extract_emitted_categories(tagged_text: str) -> set[str]:
    cats = set()
    for span in ANY_TAG_RE.finditer(tagged_text):
        tag = span.group(0)
        if PAUSE_TAG_RE.match(tag):
            cats.add("PAUSE")
        elif EMOTION_TAG_RE.match(tag):
            cats.add(f"EMOTION:{EMOTION_TAG_RE.match(tag).group(1).upper()}")
        else:
            m = BARE_TAG_RE.match(tag)
            if m:
                cats.add(m.group(1).upper())
    return cats


def compute_hallucination_rate(control_outputs: list[str]) -> tuple[float, dict[str, int]]:
    """control_outputs: one tagged-text string per control-set utterance,
    produced by a single pipeline. Returns (rate, per_category_counts) where
    rate = fraction of utterances with >=1 emitted tag of any kind, and the
    counts break down which categories were hallucinated and how often.
    """
    per_category = Counter()
    n_with_any_tag = 0
    for text in control_outputs:
        cats = extract_emitted_categories(text)
        if cats:
            n_with_any_tag += 1
        for cat in cats:
            per_category[cat] += 1
    rate = n_with_any_tag / len(control_outputs) if control_outputs else 0.0
    return rate, dict(per_category)


def write_report(results_by_pipeline: dict[str, tuple[float, dict[str, int]]], n_examples: int, out_path: str, max_rate: float) -> None:
    lines = [
        "# Hallucination Rate — Tag-Free Control Set",
        "",
        f"Control set size: {n_examples} utterances (clean speech, no non-verbal events, neutral tone).",
        f"Any tag emitted at all is a false positive by construction. Required: below {max_rate:.0%}.",
        "",
        "| pipeline | hallucination rate | verdict |",
        "|---|---:|---|",
    ]
    for pipeline, (rate, _) in results_by_pipeline.items():
        verdict = "PASS" if rate < max_rate else "FAIL"
        lines.append(f"| {pipeline} | {rate:.2%} | {verdict} |")

    lines += ["", "## Per-category breakdown", ""]
    for pipeline, (_, per_category) in results_by_pipeline.items():
        lines.append(f"### {pipeline}")
        lines.append("")
        lines.append("| category | false positives |")
        lines.append("|---|---:|")
        for cat, n in sorted(per_category.items(), key=lambda x: -x[1]):
            lines.append(f"| {cat} | {n} |")
        lines.append("")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer1-outputs", required=True, help="jsonl of {id, tagged_text} from Layer 1")
    parser.add_argument("--layer1plus2-outputs", required=True, help="jsonl of {id, tagged_text} from Layer 1+2")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_path = args.out or os.path.join(cfg["paths"]["results_dir"], "hallucination_rate.md")

    def load_texts(path):
        return [json.loads(l)["tagged_text"] for l in open(path)]

    l1_texts = load_texts(args.layer1_outputs)
    l12_texts = load_texts(args.layer1plus2_outputs)

    results = {
        "Layer 1 (decoder, confidence-gated)": compute_hallucination_rate(l1_texts),
        "Layer 1+2 (classifier-merged)": compute_hallucination_rate(l12_texts),
    }
    write_report(results, len(l1_texts), out_path, cfg["tag_reliability"]["hallucination_rate_max"])
