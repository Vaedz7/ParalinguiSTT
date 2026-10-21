"""
Per-tag F1, computed separately for each category — never averaged across
categories, per the project's success criteria (rare categories score far
lower than common ones and an average hides that).

Two independent pipelines can be scored with the same function: Layer 1
(confidence-gated decoder tags) and Layer 1+2 (classifier-merged tags) —
compare_pipelines() runs both and writes results/tag_f1_by_category.md with
one row per tag, side by side.
"""
from __future__ import annotations

from collections import defaultdict

from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE, PAUSE_TAG_RE, BARE_TAG_RE


def _extract_categories(tagged_text: str) -> set[str]:
    """Reduces a tagged string to the set of tag *categories* present
    (PAUSE collapses all durations to one category; EMOTION:<x> is its own
    category per emotion value) — presence/absence per utterance is what
    F1 is computed over, not exact position.
    """
    cats = set()
    for span in ANY_TAG_RE.finditer(tagged_text):
        tag = span.group(0)
        if PAUSE_TAG_RE.match(tag):
            cats.add("PAUSE")
        elif EMOTION_TAG_RE.match(tag):
            # Prefixed to match the "EMOTION:<x>" category naming used
            # everywhere else (compute_hallucination_rate.py, train.py's
            # all_tag_categories, build_training_set.py's tag_categories) —
            # without the prefix this can never match those category names.
            cats.add(f"EMOTION:{EMOTION_TAG_RE.match(tag).group(1).upper()}")
        else:
            m = BARE_TAG_RE.match(tag)
            if m:
                cats.add(m.group(1).upper())
    return cats


def compute_tag_f1(
    predictions: list[str], references: list[str], categories: list[str]
) -> dict[str, dict[str, float]]:
    """predictions/references are parallel lists of tagged text.
    Returns {category: {precision, recall, f1, support}}.
    "support" = number of reference utterances containing that category —
    this is what min-200-support checkpoint selection filters on.
    """
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    support = defaultdict(int)

    for pred, ref in zip(predictions, references):
        pred_cats = _extract_categories(pred)
        ref_cats = _extract_categories(ref)
        for cat in categories:
            in_pred = cat in pred_cats
            in_ref = cat in ref_cats
            if in_ref:
                support[cat] += 1
            if in_pred and in_ref:
                tp[cat] += 1
            elif in_pred and not in_ref:
                fp[cat] += 1
            elif not in_pred and in_ref:
                fn[cat] += 1

    results = {}
    for cat in categories:
        p = tp[cat] / (tp[cat] + fp[cat]) if (tp[cat] + fp[cat]) else 0.0
        r = tp[cat] / (tp[cat] + fn[cat]) if (tp[cat] + fn[cat]) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        results[cat] = {"precision": p, "recall": r, "f1": f1, "support": support[cat]}
    return results


def avg_f1_over_min_support(f1_by_category: dict[str, dict[str, float]], min_support: int) -> float:
    """Used by model/train.py for checkpoint selection: average F1 across
    only the categories with enough validation examples to be meaningful.
    """
    eligible = [v["f1"] for v in f1_by_category.values() if v["support"] >= min_support]
    return sum(eligible) / len(eligible) if eligible else 0.0


def write_report(
    results_by_pipeline: dict[str, dict[str, dict[str, float]]], out_path: str
) -> None:
    pipelines = list(results_by_pipeline.keys())
    all_categories = sorted({c for r in results_by_pipeline.values() for c in r})

    lines = ["# Tag F1 by Category", "", "One row per tag category. Never averaged across categories.", ""]
    header = "| category | " + " | ".join(f"{p} P/R/F1 (support)" for p in pipelines) + " |"
    sep = "|---|" + "---|" * len(pipelines)
    lines += [header, sep]
    for cat in all_categories:
        cells = []
        for p in pipelines:
            v = results_by_pipeline[p].get(cat)
            if v is None:
                cells.append("-")
            else:
                cells.append(f"{v['precision']:.2f} / {v['recall']:.2f} / {v['f1']:.2f} (n={v['support']})")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")
