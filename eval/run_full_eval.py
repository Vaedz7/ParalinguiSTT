from __future__ import annotations

import json
import os
import random
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import yaml

from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS, NONVERBAL_TAGS_NO_DURATION
from eval.compute_hallucination_rate import compute_hallucination_rate
from eval.compute_hallucination_rate import write_report as write_hallucination_report
from eval.compute_tag_f1 import compute_tag_f1
from eval.compute_tag_f1 import write_report as write_f1_report
from eval.compute_wer import compute_wer, write_comparison
from merge.align_and_merge import (
    WordTimestamp,
    classifier_probabilities,
    detections_from_probabilities,
    get_word_timestamps,
    merge_detections_into_transcript,
)
from model.inference import TaggedToken, gate_tokens, generate_with_scores, reconstruct_tag_confidences

CACHE_DIR = "results/cache"
CONTROL_CLIPS = 300
THRESHOLDS = [round(0.05 * i, 2) for i in range(20)] + [0.97, 0.99, 0.995, 0.999]
CATEGORIES = NONVERBAL_TAGS + [f"EMOTION:{e}" for e in EMOTION_TAGS]

def librispeech_clips(split: str, out_dir: str, sample_seed: int | None) -> list[dict]:
    from datasets import load_dataset, load_from_disk

    from data.audio_preprocessing import materialize_hf_audio

    paths = [os.path.join(out_dir, f"{i:05d}.wav") for i in range(CONTROL_CLIPS)]
    if not all(os.path.isfile(p) for p in paths):
        if split == "test":
            ds = load_from_disk("data/raw/librispeech_clean_subset")
            indices = range(CONTROL_CLIPS)
        else:
            ds = load_dataset("openslr/librispeech_asr", "clean", split=split)
            indices = random.Random(sample_seed).sample(range(len(ds)), CONTROL_CLIPS)
        for path, index in zip(paths, indices):
            materialize_hf_audio(ds[index]["audio"], path)
    return [{"audio_path": p, "tagged_text": None} for p in paths]

class Models:
    def __init__(self, cfg: dict):
        import torch
        from peft import PeftModel
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        from model.classifier_head import ParalinguisticClassifierHead
        from model.tokenizer_setup import setup_tokenizer_and_model

        name = cfg["model"]["base_model"]
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.window = cfg["tag_reliability"]["layer2_classifier_window_seconds"]
        self.processor, model = setup_tokenizer_and_model(name)
        self.model = PeftModel.from_pretrained(model, cfg["paths"]["lora_adapter_dir"]).to(self.device).eval()
        self.head = ParalinguisticClassifierHead(
            self.model.config.d_model, len(NONVERBAL_TAGS_NO_DURATION), len(EMOTION_TAGS)
        )
        self.head.load_state_dict(
            torch.load(os.path.join(cfg["paths"]["classifier_head_dir"], "head.pt"), map_location=self.device)
        )
        self.head.to(self.device)
        self.base_processor = WhisperProcessor.from_pretrained(name)
        self.base = WhisperForConditionalGeneration.from_pretrained(name).to(self.device).eval()

    def run(self, audio_path: str, with_base: bool) -> dict:
        import torch

        from data.audio_preprocessing import load_audio

        wav = load_audio(audio_path)
        ids, probs = generate_with_scores(self.processor, self.model, wav, self.device)
        tokens = [] if ids is None else reconstruct_tag_confidences(self.processor.tokenizer, ids, probs)
        features = self.processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            hidden = self.model.get_encoder()(features.input_features.to(self.device)).last_hidden_state[0]
        nonverbal, emotion = classifier_probabilities(self.head, hidden, self.window)
        words = get_word_timestamps(self.processor, self.model, wav, self.device)
        out = {
            "l1": [[t.text, t.is_tag, t.probability] for t in tokens],
            "words": [[w.word, w.start, w.end] for w in words],
            "nonverbal": nonverbal,
            "emotion": emotion,
        }
        if with_base:
            x = self.base_processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                base_ids = self.base.generate(
                    x.input_features.to(self.device), max_new_tokens=256, language="en", task="transcribe"
                )
            out["base"] = self.base_processor.tokenizer.decode(base_ids[0], skip_special_tokens=True).strip()
        return out

def collect(models: Models, name: str, rows: list[dict], with_base: bool = False) -> list[dict]:
    path = os.path.join(CACHE_DIR, f"{name}.jsonl")
    done = []
    if os.path.isfile(path):
        with open(path) as f:
            done = [json.loads(line) for line in f]
    print(f"=== {name}: {len(rows)} clips ({len(done)} cached) ===", flush=True)
    start = time.time()
    with open(path, "a") as f:
        for i, row in enumerate(rows[len(done):], len(done) + 1):
            record = {"audio_path": row["audio_path"], "reference": row["tagged_text"]}
            record.update(models.run(row["audio_path"], with_base))
            f.write(json.dumps(record) + "\n")
            f.flush()
            done.append(record)
            if i % 50 == 0:
                import torch

                if torch.backends.mps.is_available():
                    held = torch.mps.driver_allocated_memory() / 1e9
                    torch.mps.empty_cache()
                    print(f"  {name} {i}/{len(rows)} ({time.time() - start:.0f}s, mps {held:.1f}GB)", flush=True)
    return done

def layer1_text(record: dict, threshold: float) -> str:
    return gate_tokens([TaggedToken(*t) for t in record["l1"]], threshold)

def layer2_text(record: dict, threshold: float, window: float) -> str:
    detections = detections_from_probabilities(record["nonverbal"], record["emotion"], window, threshold)
    return merge_detections_into_transcript([WordTimestamp(*w) for w in record["words"]], detections)

def tune(render, val: list[dict], dev_control: list[dict], min_support: int, max_rate: float):
    refs = [r["reference"] for r in val]
    sweep = []
    for threshold in THRESHOLDS:
        f1 = compute_tag_f1([render(r, threshold) for r in val], refs, CATEGORIES)
        eligible = [v["f1"] for v in f1.values() if v["support"] >= min_support]
        rate, _ = compute_hallucination_rate([render(r, threshold) for r in dev_control])
        sweep.append((threshold, sum(eligible) / len(eligible), rate))
    best = max(sweep, key=lambda s: s[1])
    passing = [s for s in sweep if s[2] < max_rate]
    constrained = max(passing, key=lambda s: s[1]) if passing else None
    return sweep, best, constrained

def main() -> None:
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    results = cfg["paths"]["results_dir"]
    processed = cfg["data"]["processed_dir"]
    window = cfg["tag_reliability"]["layer2_classifier_window_seconds"]
    max_rate = cfg["tag_reliability"]["hallucination_rate_max"]
    min_support = cfg["data"]["min_examples_per_category"]
    os.makedirs(CACHE_DIR, exist_ok=True)

    def split(name):
        with open(os.path.join(processed, f"{name}_subsample.jsonl")) as f:
            return [json.loads(line) for line in f]

    audio = os.path.join(processed, "audio_cache")
    dev_rows = librispeech_clips("validation", os.path.join(audio, "librispeech_devcontrol"), cfg["data"]["seed"])
    control_rows = librispeech_clips("test", os.path.join(audio, "librispeech_control"), None)

    models = Models(cfg)
    val = collect(models, "val", split("val"))
    dev_control = collect(models, "dev_control", dev_rows)
    test = collect(models, "test", split("test"), with_base=True)
    control = collect(models, "control", control_rows)

    renders = {"Layer 1": layer1_text, "Layer 1+2": lambda r, t: layer2_text(r, t, window)}
    pipelines = {}
    chosen = {}
    tuning = [
        "# Threshold Tuning",
        "",
        f"Tuned on the validation split ({len(val)} clips; score = mean F1 over categories with >= {min_support} "
        f"examples) and a dev control set ({len(dev_control)} LibriSpeech validation clips). "
        "Test data is not used here.",
        "",
    ]
    for layer, render in renders.items():
        sweep, best, constrained = tune(render, val, dev_control, min_support, max_rate)
        pipelines[f"{layer} best-F1 t={best[0]}"] = (render, best[0])
        if constrained:
            pipelines[f"{layer} low-halluc t={constrained[0]}"] = (render, constrained[0])
        chosen[layer] = (constrained or best)[0]
        tuning += [f"## {layer}", "", "| threshold | val score | dev control hallucination |", "|---:|---:|---:|"]
        tuning += [f"| {t} | {s:.3f} | {h:.1%} |" for t, s, h in sweep]
        tuning += ["", f"Best F1: t={best[0]}. Best F1 with dev hallucination < {max_rate:.0%}: "
                   f"{'t=' + str(constrained[0]) if constrained else 'no threshold qualifies'}.", ""]
    with open(os.path.join(results, "threshold_tuning.md"), "w") as f:
        f.write("\n".join(tuning))

    refs = [r["reference"] for r in test]
    f1 = {n: compute_tag_f1([render(r, t) for r in test], refs, CATEGORIES) for n, (render, t) in pipelines.items()}
    write_f1_report(f1, os.path.join(results, "tag_f1_by_category.md"))
    halluc = {n: compute_hallucination_rate([render(r, t) for r in control]) for n, (render, t) in pipelines.items()}
    write_hallucination_report(halluc, len(control), os.path.join(results, "hallucination_rate.md"), max_rate)

    base_wer = compute_wer([r["base"] for r in test], refs, tags_present=False)
    l1_wer = compute_wer([layer1_text(r, chosen["Layer 1"]) for r in test], refs)
    l2_wer = compute_wer([layer2_text(r, chosen["Layer 1+2"], window) for r in test], refs)
    wer_path = os.path.join(results, "wer_comparison.md")
    write_comparison(base_wer, l1_wer, wer_path)
    with open(wer_path, "a") as f:
        f.write(f"\n- Layer 1+2 transcript WER (word-timestamp path, tags stripped): {l2_wer:.4f}\n")

    for filename, records in (("test_predictions.jsonl", test), ("control_predictions.jsonl", control)):
        with open(os.path.join(results, filename), "w") as f:
            for r in records:
                f.write(json.dumps({
                    "audio_path": r["audio_path"], "reference": r["reference"], "base_model": r.get("base"),
                    "layer1": layer1_text(r, chosen["Layer 1"]),
                    "layer1plus2": layer2_text(r, chosen["Layer 1+2"], window),
                }) + "\n")

    print("CHOSEN thresholds:", chosen, flush=True)
    print(f"WER base={base_wer:.4f} layer1={l1_wer:.4f} layer1plus2={l2_wer:.4f}", flush=True)
    for n, (rate, _) in halluc.items():
        print(f"hallucination {n}: {rate:.2%}", flush=True)
    print("=== DONE ===", flush=True)

if __name__ == "__main__":
    main()
