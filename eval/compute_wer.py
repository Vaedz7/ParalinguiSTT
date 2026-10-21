"""
Word error rate, tags stripped from both prediction and reference before
scoring — success criterion is WER within 3 points of the base model's
un-fine-tuned WER on the same test set, so this also supports scoring a
plain (non-tag-aware) base-model baseline for comparison.
"""
from __future__ import annotations

import jiwer

from model.inference import strip_tags


def compute_wer(predictions: list[str], references: list[str], tags_present: bool = True) -> float:
    preds = [strip_tags(p) if tags_present else p for p in predictions]
    refs = [strip_tags(r) if tags_present else r for r in references]
    return jiwer.wer(refs, preds)


def write_comparison(
    base_model_wer: float, fine_tuned_wer: float, out_path: str
) -> None:
    delta = fine_tuned_wer - base_model_wer
    verdict = "PASS" if delta <= 0.03 else "FAIL"
    lines = [
        "# WER Comparison",
        "",
        f"- Base model WER (un-fine-tuned, tags n/a): {base_model_wer:.4f}",
        f"- Fine-tuned model WER (tags stripped): {fine_tuned_wer:.4f}",
        f"- Delta: {delta:+.4f} ({'within' if verdict == 'PASS' else 'exceeds'} the 3-point / 0.03 budget)",
        f"- Success criterion: {verdict}",
    ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="jsonl with {id, text} fine-tuned predictions")
    parser.add_argument("--base-predictions", required=True, help="jsonl with {id, text} base-model predictions")
    parser.add_argument("--references", required=True, help="jsonl with {id, tagged_text}")
    parser.add_argument("--out", default="results/wer_comparison.md")
    args = parser.parse_args()

    def load(path):
        rows = {}
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                rows[row["id"]] = row.get("text") or row.get("tagged_text")
        return rows

    preds = load(args.predictions)
    base_preds = load(args.base_predictions)
    refs = load(args.references)
    ids = sorted(set(preds) & set(base_preds) & set(refs))

    ft_wer = compute_wer([preds[i] for i in ids], [refs[i] for i in ids])
    base_wer = compute_wer([base_preds[i] for i in ids], [refs[i] for i in ids])
    write_comparison(base_wer, ft_wer, args.out)
