from __future__ import annotations

import argparse
import json
import os
import random

SOURCE_DIR = "data/processed"
OUT_DIR = "data/processed_v2"

def drop_neutral(text: str) -> str:
    return " ".join(text.replace("[EMOTION:NEUTRAL]", "").split())

def build_negatives(count: int, seed: int) -> list[dict]:
    import torch
    from datasets import load_dataset
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from data.audio_preprocessing import load_audio, materialize_hf_audio

    cache = os.path.join(OUT_DIR, "negatives.jsonl")
    rows = []
    if os.path.isfile(cache):
        with open(cache) as f:
            rows = [json.loads(line) for line in f]
    if len(rows) >= count:
        return rows[:count]

    ds = load_dataset("openslr/librispeech_asr", "clean", split="train.100")
    indices = random.Random(seed).sample(range(len(ds)), count)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small").to(device).eval()

    with open(cache, "a") as f:
        for n in range(len(rows), count):
            path = os.path.join(OUT_DIR, "audio", f"neg_{n:05d}.wav")
            materialize_hf_audio(ds[indices[n]]["audio"], path)
            x = processor.feature_extractor(load_audio(path), sampling_rate=16000, return_tensors="pt")
            with torch.no_grad():
                ids = model.generate(x.input_features.to(device), max_new_tokens=256, language="en", task="transcribe")
            text = processor.tokenizer.decode(ids[0], skip_special_tokens=True).strip()
            row = {"audio_path": path, "tagged_text": text, "source": "librispeech_negative"}
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if (n + 1) % 250 == 0:
                torch.mps.empty_cache()
                print(f"negatives {n + 1}/{count}", flush=True)
    return rows

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negatives", type=int, default=3000)
    args = parser.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    negatives = [r for r in build_negatives(args.negatives, seed=42) if r["tagged_text"]]
    for split in ("train", "val", "test"):
        with open(os.path.join(SOURCE_DIR, f"{split}_subsample.jsonl")) as f:
            rows = [json.loads(line) for line in f]
        for row in rows:
            row["tagged_text"] = drop_neutral(row["tagged_text"])
        if split == "train":
            rows += negatives
            random.Random(42).shuffle(rows)
        with open(os.path.join(OUT_DIR, f"{split}_subsample.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{split}: {len(rows)} rows", flush=True)

if __name__ == "__main__":
    main()
