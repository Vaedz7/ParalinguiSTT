from __future__ import annotations

import json
import os
import re

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import yaml

from eval import run_full_eval as ev
from eval.compute_hallucination_rate import compute_hallucination_rate
from eval.compute_tag_f1 import compute_tag_f1
from eval.compute_wer import compute_wer
from model.inference import generate_with_scores, reconstruct_tag_confidences

V2_CACHE = "results/v2/cache"
SPOKEN_EMOTION = re.compile(r"\[EMOTION:(?!NEUTRAL)[A-Z]+\]")

def drop_neutral(text: str) -> str:
    return " ".join(text.replace("[EMOTION:NEUTRAL]", "").split())

def as_scored(text: str) -> str:
    return text if SPOKEN_EMOTION.search(text) else f"{text} [EMOTION:NEUTRAL]"

def read(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]

def collect_v2(cfg: dict, sets: dict[str, list[dict]]) -> dict[str, list[dict]]:
    import torch

    from data.audio_preprocessing import load_audio

    os.makedirs(V2_CACHE, exist_ok=True)
    models = None
    out = {}
    for name, rows in sets.items():
        path = os.path.join(V2_CACHE, f"{name}.jsonl")
        done = read(path) if os.path.isfile(path) else []
        if len(done) < len(rows):
            models = models or ev.Models(cfg)
            with open(path, "a") as f:
                for i, row in enumerate(rows[len(done):], len(done) + 1):
                    ids, probs = generate_with_scores(
                        models.processor, models.model, load_audio(row["audio_path"]), models.device
                    )
                    tokens = [] if ids is None else reconstruct_tag_confidences(models.processor.tokenizer, ids, probs)
                    record = {"reference": row["tagged_text"], "l1": [[t.text, t.is_tag, t.probability] for t in tokens]}
                    f.write(json.dumps(record) + "\n")
                    f.flush()
                    done.append(record)
                    if i % 200 == 0:
                        torch.mps.empty_cache()
                        print(f"{name} {i}/{len(rows)}", flush=True)
        out[name] = done
    return out

def main() -> None:
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open("config_v2.yaml") as f:
        cfg_v2 = yaml.safe_load(f)
    window = cfg["tag_reliability"]["layer2_classifier_window_seconds"]
    max_rate = cfg["tag_reliability"]["hallucination_rate_max"]
    min_support = cfg["data"]["min_examples_per_category"]

    audio = os.path.join(cfg["data"]["processed_dir"], "audio_cache")
    sets = {
        "val": read(os.path.join(cfg["data"]["processed_dir"], "val_subsample.jsonl")),
        "dev_control": ev.librispeech_clips("validation", os.path.join(audio, "librispeech_devcontrol"), 42),
        "test": read(os.path.join(cfg["data"]["processed_dir"], "test_subsample.jsonl")),
        "control": ev.librispeech_clips("test", os.path.join(audio, "librispeech_control"), None),
    }
    old = {name: read(f"results/cache/{name}.jsonl") for name in sets}
    new = collect_v2(cfg_v2, sets)

    versions = {
        "Layer 1 (original)": (old, ev.layer1_text),
        "Layer 1 (retrained)": (new, ev.layer1_text),
        "Layer 1+2 (original)": (old, lambda r, t: ev.layer2_text(r, t, window)),
    }
    rows, per_tag = [], {}
    for name, (records, render) in versions.items():
        show = lambda r, t, render=render: drop_neutral(render(r, t))
        sweep, best, constrained = ev.tune(
            lambda r, t: as_scored(show(r, t)) if r["reference"] is not None else show(r, t),
            records["val"], [], min_support, 2.0,
        )
        rates = {t: compute_hallucination_rate([show(r, t) for r in records["dev_control"]])[0] for t in ev.THRESHOLDS}
        passing = [s for s in sweep if rates[s[0]] < max_rate]
        picks = {"best tag score": best[0]}
        if passing:
            picks[f"under {max_rate:.0%} on clean speech"] = max(passing, key=lambda s: s[1])[0]
        refs = [r["reference"] for r in records["test"]]
        for goal, t in picks.items():
            shown = [show(r, t) for r in records["test"]]
            f1 = compute_tag_f1([as_scored(s) for s in shown], refs, ev.CATEGORIES)
            common = [v["f1"] for v in f1.values() if v["support"] >= min_support]
            rate, _ = compute_hallucination_rate([show(r, t) for r in records["control"]])
            rows.append((name, goal, t, sum(common) / len(common), rate, compute_wer(shown, refs)))
            if goal == "best tag score":
                per_tag[name] = f1

    lines = [
        "# Before and After the Retrain",
        "",
        "Neutral means no tag. Thresholds tuned on validation + dev control; numbers below are on the test set "
        "and the test control set.",
        "",
        "| model | threshold chosen for | t | tag score (mean F1, common tags) | clean clips wrongly tagged | WER |",
        "|---|---|---:|---:|---:|---:|",
    ]
    lines += [f"| {n} | {g} | {t} | {s:.3f} | {h:.1%} | {w:.4f} |" for n, g, t, s, h, w in rows]
    lines += ["", "## F1 per tag (best-tag-score threshold)", "", "| tag | " + " | ".join(per_tag) + " | n |",
              "|---|" + "---:|" * (len(per_tag) + 1)]
    first = next(iter(per_tag.values()))
    for cat in ev.CATEGORIES:
        if first[cat]["support"]:
            lines.append(f"| {cat} | " + " | ".join(f"{per_tag[n][cat]['f1']:.2f}" for n in per_tag)
                         + f" | {first[cat]['support']} |")
    os.makedirs("results", exist_ok=True)
    with open("results/v2_comparison.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("=== DONE ===", flush=True)

if __name__ == "__main__":
    main()
