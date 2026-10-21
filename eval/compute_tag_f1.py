from __future__ import annotations

from collections import defaultdict

from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE, PAUSE_TAG_RE, BARE_TAG_RE


def _extract_categories(tagged_text: str) -> set[str]:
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


def compute_tag_f1(
    predictions: list[str], references: list[str], categories: list[str]
) -> dict[str, dict[str, float]]:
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
