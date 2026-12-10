from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import threading
from pathlib import Path

import numpy as np
import yaml

EXAMPLES_DIR = Path(__file__).parent / "examples"
DEFAULT_L1_THRESHOLD = 0.4
DEFAULT_L2_THRESHOLD = 0.7

def load_config(path: str | None = None) -> dict:
    with open(path or os.environ.get("DEMO_CONFIG", "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)

def to_mono_16k(audio) -> np.ndarray:
    sr, data = audio
    raw = np.asarray(data)
    if np.issubdtype(raw.dtype, np.integer):
        wav = raw.astype(np.float32) / (np.iinfo(raw.dtype).max + 1)
    else:
        wav = raw.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        import librosa

        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
    return wav

def build_infer_fn(cfg: dict):
    import torch

    from eval.run_full_eval import Models
    from model.tokenizer_setup import setup_tokenizer_and_model
    from merge.align_and_merge import (
        WordTimestamp,
        classifier_probabilities,
        detections_from_probabilities,
        merge_detections_into_transcript,
    )
    from model.inference import gate_tokens, generate_with_scores, reconstruct_tag_confidences, strip_tags
    from postprocess.textualize import textualize

    paths = cfg["paths"]
    layer1_dir = paths.get("demo_adapter_dir", paths["lora_adapter_dir"])
    models = Models({**cfg, "paths": {**paths, "lora_adapter_dir": layer1_dir}})
    head_encoder = models.model.get_encoder()
    if layer1_dir != paths["lora_adapter_dir"]:
        from peft import PeftModel

        _, plain = setup_tokenizer_and_model(cfg["model"]["base_model"])
        original = PeftModel.from_pretrained(plain, paths["lora_adapter_dir"])
        head_encoder = original.get_encoder().to(models.device).eval()
    lock = threading.Lock()

    def infer_fn(audio, l1_threshold, l2_threshold, neutral_is_no_tag):
        if audio is None:
            return ("",) * 9
        wav = to_mono_16k(audio)
        seconds = len(wav) / 16000

        with lock, torch.no_grad():
            base_in = models.base_processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
            base_ids = models.base.generate(
                base_in.input_features.to(models.device), max_new_tokens=256, language="en", task="transcribe"
            )
            base_text = models.base_processor.tokenizer.decode(base_ids[0], skip_special_tokens=True).strip()

            ids, probs = generate_with_scores(models.processor, models.model, wav, models.device)
            tokens = [] if ids is None else reconstruct_tag_confidences(models.processor.tokenizer, ids, probs)

            features = models.processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt")
            hidden = head_encoder(features.input_features.to(models.device)).last_hidden_state[0]
            nonverbal, emotion = classifier_probabilities(models.head, hidden, models.window)

        layer1 = gate_tokens(tokens, l1_threshold)
        words = strip_tags(layer1).split()
        step = seconds / max(len(words), 1)
        timed = [WordTimestamp(w, i * step, (i + 1) * step) for i, w in enumerate(words)]
        layer2 = merge_detections_into_transcript(
            timed, detections_from_probabilities(nonverbal, emotion, models.window, l2_threshold)
        )
        merged: list[str] = []
        for part in layer2.split():
            if not (part.startswith("[") and merged and merged[-1] == part):
                merged.append(part)
        layer2 = " ".join(merged)

        if neutral_is_no_tag:
            layer1 = " ".join(layer1.replace("[EMOTION:NEUTRAL]", "").split())
            layer2 = " ".join(layer2.replace("[EMOTION:NEUTRAL]", "").split())

        emotion_token = next((t for t in reversed(tokens) if t.text.startswith("[EMOTION:")), None)
        l1_emotion = f"{emotion_token.text[1:-1]} ({emotion_token.probability:.2f})" if emotion_token else "none"
        from data.tag_schema import EMOTION_TAGS

        best = int(np.argmax(emotion))
        l2_emotion = f"EMOTION:{EMOTION_TAGS[best]} ({emotion[best]:.2f})"

        return (
            base_text,
            layer1, textualize(layer1, "natural"), textualize(layer1, "descriptive"), l1_emotion,
            layer2, textualize(layer2, "natural"), textualize(layer2, "descriptive"), l2_emotion,
        )

    return infer_fn

def build_demo(cfg: dict):
    import gradio as gr

    infer_fn = build_infer_fn(cfg)
    with gr.Blocks(title="Paralinguistic-Aware STT") as demo:
        gr.Markdown(
            "# Paralinguistic-Aware STT\n"
            "The same audio through **base Whisper**, **Layer 1** (the fine-tuned decoder writes tags itself) "
            "and **Layer 1+2** (a separate classifier adds tags)."
        )
        audio_in = gr.Audio(sources=["upload", "microphone"], type="numpy", label="Input audio")
        with gr.Row():
            l1_slider = gr.Slider(0.0, 1.0, value=DEFAULT_L1_THRESHOLD, step=0.01, label="Layer 1 tag confidence threshold")
            l2_slider = gr.Slider(0.0, 1.0, value=DEFAULT_L2_THRESHOLD, step=0.01, label="Layer 2 tag confidence threshold")
            neutral = gr.Checkbox(value=True, label="Treat neutral as no tag")
        run_btn = gr.Button("Transcribe", variant="primary")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Base Whisper (no tags)")
                base = gr.Textbox(label="Transcription", lines=3)
            columns = []
            for title in ("Layer 1: decoder tags", "Layer 1+2: classifier tags"):
                with gr.Column():
                    gr.Markdown(f"### {title}")
                    columns += [
                        gr.Textbox(label="Tagged output", lines=3),
                        gr.Textbox(label="Readable text", lines=2),
                        gr.Textbox(label="Readable text with sounds described", lines=2),
                        gr.Textbox(label="Emotion (confidence, before threshold)"),
                    ]

        inputs = [audio_in, l1_slider, l2_slider, neutral]
        outputs = [base, *columns]
        run_btn.click(infer_fn, inputs=inputs, outputs=outputs)

        examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.wav"))
        if examples:
            gr.Markdown(
                "### Example clips\nPicked from the held-out test set among clips where Layer 1 matched the "
                "reference tags, so they show it at its best. Overall scores are in `results/`."
            )
            gr.Examples(examples=[[p] for p in examples], inputs=[audio_in])
    return demo

def main() -> None:
    build_demo(load_config()).launch(
        server_name=os.environ.get("DEMO_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("DEMO_PORT", "7860")),
        allowed_paths=[str(EXAMPLES_DIR)],
    )

if __name__ == "__main__":
    main()
