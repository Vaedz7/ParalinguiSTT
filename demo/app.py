"""
Gradio demo: audio in -> Layer 1 tagged output, Layer 1+2 classifier-merged
tagged output, and the textualized natural-language line for each, shown
side by side so the hallucination-mitigation comparison is visible live.

    python -m demo.app

Runs fully offline once the model checkpoints exist locally (no network
calls at inference time).
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import yaml


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline(cfg: dict):
    import torch
    from peft import PeftModel

    from model.classifier_head import ParalinguisticClassifierHead
    from model.tokenizer_setup import setup_tokenizer_and_model
    from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS_NO_DURATION

    device = torch.device(cfg["model"]["device"] if torch.backends.mps.is_available() else "cpu")

    processor, model = setup_tokenizer_and_model(cfg["model"]["base_model"])
    lora_dir = cfg["paths"]["lora_adapter_dir"]
    if os.path.isdir(lora_dir):
        model = PeftModel.from_pretrained(model, lora_dir)
    else:
        print(f"WARNING: no LoRA adapter found at {lora_dir}; using the un-fine-tuned base model.")
    model.to(device).eval()

    head = ParalinguisticClassifierHead(model.config.d_model, len(NONVERBAL_TAGS_NO_DURATION), len(EMOTION_TAGS))
    head_path = os.path.join(cfg["paths"]["classifier_head_dir"], "head.pt")
    if os.path.isfile(head_path):
        head.load_state_dict(torch.load(head_path, map_location=device))
    else:
        print(f"WARNING: no classifier head found at {head_path}; Layer 1+2 output will use an untrained head.")
    head.to(device)

    # Plain, un-fine-tuned Whisper -- a fresh WhisperForConditionalGeneration
    # load (not tokenizer_setup.setup_tokenizer_and_model, which adds the 17
    # tag special tokens and resizes embeddings), so this is exactly the
    # model as shipped by openai, for a fair "what did fine-tuning buy us"
    # comparison.
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base_processor = WhisperProcessor.from_pretrained(cfg["model"]["base_model"])
    base_model = WhisperForConditionalGeneration.from_pretrained(cfg["model"]["base_model"])
    base_model.to(device).eval()

    return processor, model, head, base_processor, base_model, device


def make_infer_fn(cfg: dict, processor, model, head, base_processor, base_model, device):
    def infer_fn(audio, l1_threshold, l2_threshold):
        import numpy as np

        from merge.align_and_merge import (
            get_top_emotion,
            get_word_timestamps,
            merge_detections_into_transcript,
            run_classifier_detections,
        )
        from model.inference import infer
        from postprocess.textualize import textualize

        if audio is None:
            return "", "", "", "", "", "", "", "", ""

        sr, waveform = audio
        raw = np.asarray(waveform)
        if np.issubdtype(raw.dtype, np.integer):
            # gr.Audio(type="numpy") hands back int16 PCM (range
            # roughly [-32768, 32767]), not normalized float. Casting that
            # straight to float32 without rescaling feeds Whisper's feature
            # extractor amplitudes ~30000x too large, which produces a
            # garbage log-mel spectrogram and near-instant EOS at
            # generation time -- symptom: transcription collapses to one
            # (often wrong) word, and no tag has a chance to be detected on
            # top of already-corrupted input.
            waveform = raw.astype(np.float32) / (np.iinfo(raw.dtype).max + 1)
        else:
            waveform = raw.astype(np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if sr != 16000:
            import librosa

            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)

        import torch

        with torch.no_grad():
            base_features = base_processor.feature_extractor(
                waveform, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)
            base_ids = base_model.generate(
                base_features, max_new_tokens=256, language="en", task="transcribe"
            )
            base_text = base_processor.tokenizer.decode(base_ids[0], skip_special_tokens=True).strip()

        layer1 = infer(processor, model, waveform, device, l1_threshold)

        encoder = model.get_encoder() if hasattr(model, "get_encoder") else model.model.encoder
        with torch.no_grad():
            features = processor.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt").input_features.to(device)
            enc_hidden = encoder(features).last_hidden_state[0]
        words = get_word_timestamps(processor, model, waveform, device)
        window_seconds = cfg["tag_reliability"]["layer2_classifier_window_seconds"]
        detections = run_classifier_detections(head, enc_hidden, window_seconds, l2_threshold)
        layer2_text = merge_detections_into_transcript(words, detections)

        # Raw top-emotion confidence, shown regardless of whether it cleared
        # its threshold and made it into the tagged text above -- this is
        # what lets you see "the classifier thinks HAPPY at 42%" even when
        # the slider is set high enough to suppress the tag itself.
        l1_emotion_str = (
            f"{layer1.emotion_tag} (confidence: {layer1.emotion_confidence:.2f})"
            if layer1.emotion_tag is not None
            else "(decoder did not emit an emotion tag at this threshold)"
        )
        l2_emotion_label, l2_emotion_conf = get_top_emotion(head, enc_hidden, window_seconds)
        l2_emotion_str = f"EMOTION:{l2_emotion_label} (confidence: {l2_emotion_conf:.2f})"

        return (
            base_text,
            layer1.gated_text,
            layer2_text,
            textualize(layer1.gated_text, mode="natural"),
            textualize(layer1.gated_text, mode="descriptive"),
            textualize(layer2_text, mode="natural"),
            textualize(layer2_text, mode="descriptive"),
            l1_emotion_str,
            l2_emotion_str,
        )

    return infer_fn


def main() -> None:
    import gradio as gr

    cfg = load_config()
    processor, model, head, base_processor, base_model, device = build_pipeline(cfg)
    infer_fn = make_infer_fn(cfg, processor, model, head, base_processor, base_model, device)

    with gr.Blocks(title="Paralinguistic-Aware STT") as demo:
        gr.Markdown(
            "# Paralinguistic-Aware STT\n"
            "Speak or upload audio. Compare plain **base Whisper** (no "
            "fine-tuning, no tags) against Layer 1 (decoder tags, "
            "confidence-gated) and Layer 1+2 (classifier-merged tags) — "
            "the tag-reliability comparison is the point of this demo, not "
            "just a single 'best' output."
        )
        audio_in = gr.Audio(sources=["microphone", "upload"], type="numpy", label="Input audio")

        with gr.Row():
            l1_threshold_slider = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.01,
                value=cfg["tag_reliability"]["layer1_confidence_threshold"],
                label="Layer 1 confidence threshold",
                info="Decoder tags below this emission probability are dropped from the gated output.",
            )
            l2_threshold_slider = gr.Slider(
                minimum=0.0, maximum=1.0, step=0.01,
                value=cfg["tag_reliability"]["layer2_confidence_threshold"],
                label="Layer 2 confidence threshold",
                info="Classifier detections below this confidence aren't merged into the transcript. "
                     "config.yaml currently ships 0.95 here (passes the <5% hallucination-rate bar, "
                     "at a steep recall cost) -- lower it to see the classifier fire more readily.",
            )
        run_btn = gr.Button("Transcribe", variant="primary")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Base Whisper — no fine-tuning, no tags")
                base_output = gr.Textbox(label="Transcription")
            with gr.Column():
                gr.Markdown("### Layer 1 — decoder tags (confidence-gated)")
                l1_tagged = gr.Textbox(label="Tagged output")
                l1_emotion = gr.Textbox(label="Detected emotion (raw confidence, pre-gate)")
                l1_natural = gr.Textbox(label="Textualized (natural)")
                l1_descriptive = gr.Textbox(label="Textualized (descriptive)")
            with gr.Column():
                gr.Markdown("### Layer 1+2 — classifier-merged tags")
                l2_tagged = gr.Textbox(label="Tagged output")
                l2_emotion = gr.Textbox(label="Detected emotion (raw confidence, pre-gate)")
                l2_natural = gr.Textbox(label="Textualized (natural)")
                l2_descriptive = gr.Textbox(label="Textualized (descriptive)")

        run_btn.click(
            infer_fn,
            inputs=[audio_in, l1_threshold_slider, l2_threshold_slider],
            outputs=[
                base_output, l1_tagged, l2_tagged, l1_natural, l1_descriptive, l2_natural, l2_descriptive,
                l1_emotion, l2_emotion,
            ],
        )

    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()
