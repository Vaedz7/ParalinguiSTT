"""
Runs the 20 hand-picked hard examples (sarcasm via flat delivery, hedged
agreement, mid-sentence hesitation) through both pipelines and both
textualize() modes, writing results/qualitative.md for the capstone demo.

HARD_EXAMPLES below was hand-selected from the actual held-out
test/val_subsample.jsonl split (NonverbalTTS + IEMOCAP), picked by pattern
(agreeable/positive wording paired with a non-HAPPY emotion tag for
sarcasm-via-flat-delivery proxies since NonverbalTTS+IEMOCAP never produced
a raw label mapping to schema FLAT; hedge words like "I guess"/"maybe"; and
mid-sentence [PAUSE]/[BREATH] tags) then eyeballed for genuine ambiguity —
not synthesized audio.
"""
from __future__ import annotations

import argparse
import json
import os

import yaml

# Each entry: (audio_path, short description of why it's hard)
HARD_EXAMPLES: list[tuple[str, str]] = [
    # --- sarcasm / deadpan delivery (schema has no FLAT examples in this
    # merged dataset, so these use agreeable/positive wording paired with a
    # non-HAPPY emotion tag as the closest real proxy) ---
    ("data/processed/audio_cache/iemocap/train_007917.wav",
     "sarcasm: polite thank-you phrasing delivered as ANGRY, not HAPPY"),
    ("data/processed/audio_cache/iemocap/train_005578.wav",
     "deadpan agreement stack (okay/sure/of course) tagged NEUTRAL, not enthusiastic"),
    ("data/processed/audio_cache/iemocap/train_006332.wav",
     "sarcastic 'fine, no honestly' tagged ANGRY"),
    ("data/processed/audio_cache/iemocap/train_006720.wav",
     "the word 'happy' embedded in an ANGRY-tagged complaint"),
    ("data/processed/audio_cache/iemocap/train_005064.wav",
     "exclamatory happy-sounding words tagged NEUTRAL, not HAPPY -- likely flat/sarcastic delivery"),
    ("data/processed/audio_cache/nonverbaltts/other_001779.wav",
     "hedged praise (great, kind of, sort of) trailing into NEUTRAL"),
    ("data/processed/audio_cache/iemocap/train_005592.wav",
     "negated happy ('I don't make you happy') tagged SAD"),
    # --- hedged agreement ---
    ("data/processed/audio_cache/iemocap/train_003879.wav",
     "hedged admission of loss (kind of, you know) tagged SAD"),
    ("data/processed/audio_cache/iemocap/train_003255.wav",
     "short hedged statement (I guess) tagged HAPPY -- ambiguous sincerity"),
    ("data/processed/audio_cache/iemocap/train_005997.wav",
     "hedged offer of help (maybe, I mean) tagged ANGRY, not conciliatory"),
    ("data/processed/audio_cache/iemocap/train_001636.wav",
     "hedged rhetorical question tagged SAD"),
    ("data/processed/audio_cache/iemocap/train_008799.wav",
     "hedged reconsideration (maybe) tagged HAPPY"),
    ("data/processed/audio_cache/iemocap/train_005741.wav",
     "double-hedged backhanded remark (perhaps maybe, might have) tagged ANGRY"),
    ("data/processed/audio_cache/iemocap/train_006998.wav",
     "hedged uncertainty (I don't know) tagged EXCITED -- tone/text mismatch"),
    # --- mid-sentence hesitation ---
    ("data/processed/audio_cache/nonverbaltts/test_000343.wav",
     "mid-sentence LAUGH+BREATH interrupting an unfinished thought"),
    ("data/processed/audio_cache/nonverbaltts/train_002720.wav",
     "mid-joke BREATH pause before the punchline, tagged SAD not the expected HAPPY/EXCITED"),
    ("data/processed/audio_cache/nonverbaltts/train_002957.wav",
     "heavy filler-word hesitation (uh) plus mid-sentence BREATH, trailing off unfinished"),
    ("data/processed/audio_cache/nonverbaltts/train_003350.wav",
     "multiple non-verbal events (LAUGH, BREATH, DISTRESS_SOUND, LAUGH) stacked in one short utterance"),
    ("data/processed/audio_cache/nonverbaltts/train_000321.wav",
     "hedged uncertainty (I don't know) plus trailing BREATH tagged ANXIOUS"),
    ("data/processed/audio_cache/nonverbaltts/dev_000008.wav",
     "mid-sentence BREATH cutting into an unfinished trailing clause, despite exhilarated/fell-in-love wording, tagged NEUTRAL"),
]


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_qualitative_set(args) -> None:
    import torch

    from data.audio_preprocessing import load_audio
    from merge.align_and_merge import (
        get_word_timestamps,
        merge_detections_into_transcript,
        run_classifier_detections,
    )
    from model.classifier_head import ParalinguisticClassifierHead
    from model.inference import infer
    from model.tokenizer_setup import setup_tokenizer_and_model
    from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS_NO_DURATION
    from postprocess.textualize import textualize

    if not HARD_EXAMPLES:
        raise SystemExit(
            "HARD_EXAMPLES is empty — populate it with 20 (audio_path, description) "
            "entries from the held-out test split before running this script."
        )

    cfg = load_config(args.config)
    device = torch.device(cfg["model"]["device"] if torch.backends.mps.is_available() else "cpu")

    base_processor, base_model = setup_tokenizer_and_model(cfg["model"]["base_model"])
    base_model.to(device).eval()

    processor, model = setup_tokenizer_and_model(cfg["model"]["base_model"])
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, cfg["paths"]["lora_adapter_dir"])
    model.to(device).eval()

    head = ParalinguisticClassifierHead(model.config.d_model, len(NONVERBAL_TAGS_NO_DURATION), len(EMOTION_TAGS))
    head_path = os.path.join(cfg["paths"]["classifier_head_dir"], "head.pt")
    if os.path.isfile(head_path):
        import torch as _t

        head.load_state_dict(_t.load(head_path, map_location=device))
    head.to(device)

    rows = []
    for audio_path, note in HARD_EXAMPLES:
        waveform = load_audio(audio_path)

        with torch.no_grad():
            base_features = base_processor.feature_extractor(
                waveform, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)
            base_ids = base_model.generate(
                base_features, max_new_tokens=256, language="en", task="transcribe"
            )
            base_text = base_processor.tokenizer.decode(base_ids[0], skip_special_tokens=True)

        layer1 = infer(processor, model, waveform, device, cfg["tag_reliability"]["layer1_confidence_threshold"])

        encoder = model.get_encoder() if hasattr(model, "get_encoder") else model.model.encoder
        with torch.no_grad():
            features = processor.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            enc_hidden = encoder(features).last_hidden_state[0]
        words = get_word_timestamps(processor, model, waveform, device)
        detections = run_classifier_detections(
            head, enc_hidden, cfg["tag_reliability"]["layer2_classifier_window_seconds"],
            cfg["tag_reliability"]["layer2_confidence_threshold"],
        )
        layer2_text = merge_detections_into_transcript(words, detections)

        rows.append({
            "audio_path": audio_path,
            "note": note,
            "base_model_output": base_text,
            "layer1_tagged": layer1.gated_text,
            "layer2_tagged": layer2_text,
            "layer1_natural": textualize(layer1.gated_text, mode="natural"),
            "layer1_descriptive": textualize(layer1.gated_text, mode="descriptive"),
            "layer2_natural": textualize(layer2_text, mode="natural"),
            "layer2_descriptive": textualize(layer2_text, mode="descriptive"),
        })

    write_report(rows, os.path.join(cfg["paths"]["results_dir"], "qualitative.md"))


def write_report(rows: list[dict], out_path: str) -> None:
    lines = ["# Qualitative Hard-Case Comparison", ""]
    for i, row in enumerate(rows, 1):
        lines += [
            f"## {i}. `{row['audio_path']}`",
            f"_{row['note']}_",
            "",
            f"- **Base model output:** {row['base_model_output']}",
            f"- **Layer 1 tagged:** {row['layer1_tagged']}",
            f"- **Layer 1+2 tagged:** {row['layer2_tagged']}",
            f"- **Layer 1 natural:** {row['layer1_natural']}",
            f"- **Layer 1 descriptive:** {row['layer1_descriptive']}",
            f"- **Layer 1+2 natural:** {row['layer2_natural']}",
            f"- **Layer 1+2 descriptive:** {row['layer2_descriptive']}",
            "",
        ]
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    run_qualitative_set(parser.parse_args())
