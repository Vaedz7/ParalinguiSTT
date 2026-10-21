"""
Layer 2: a small classifier head on top of the frozen fine-tuned Whisper
encoder, trained to detect non-verbal events and utterance-level emotion
directly from audio — a supervised classification problem, not generation.
A tag from this path can never be a decoder hallucination, because the
decoder never produced it; the worst failure mode is an ordinary classifier
false positive (see the Tag Reliability comparison in the project spec).

    python -m model.classifier_head --train --subsample
"""
from __future__ import annotations

import argparse
import json
import os

import yaml

from data.tag_schema import EMOTION_TAGS, NONVERBAL_TAGS_NO_DURATION


class ParalinguisticClassifierHead:
    """2-layer MLP applied independently to each fixed-length encoder-hidden
    window, predicting the presence of each non-verbal category (multi-label,
    per window) plus a separate utterance-level emotion head (single-label,
    pooled over all windows).
    """

    def __init__(self, hidden_size: int, num_nonverbal: int, num_emotion: int):
        import torch.nn as nn

        self.nonverbal_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_nonverbal),
        )
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, num_emotion),
        )

    def to(self, device):
        self.nonverbal_head.to(device)
        self.emotion_head.to(device)
        return self

    def parameters(self):
        return list(self.nonverbal_head.parameters()) + list(self.emotion_head.parameters())

    def forward(self, windowed_hidden_states):
        """windowed_hidden_states: (batch, num_windows, hidden_size), mean-pooled
        per window from the encoder. Returns (nonverbal_logits, emotion_logits)
        where nonverbal_logits is (batch, num_windows, num_nonverbal) and
        emotion_logits is (batch, num_emotion), pooled over windows.
        """
        import torch

        nonverbal_logits = self.nonverbal_head(windowed_hidden_states)
        pooled = windowed_hidden_states.mean(dim=1)
        emotion_logits = self.emotion_head(pooled)
        return nonverbal_logits, emotion_logits

    def state_dict(self):
        return {
            "nonverbal_head": self.nonverbal_head.state_dict(),
            "emotion_head": self.emotion_head.state_dict(),
        }

    def load_state_dict(self, state):
        self.nonverbal_head.load_state_dict(state["nonverbal_head"])
        self.emotion_head.load_state_dict(state["emotion_head"])


def window_encoder_hidden_states(hidden_states, window_seconds: float, frames_per_second: float):
    """Mean-pools the encoder's per-frame hidden states into fixed-length
    windows. hidden_states: (num_frames, hidden_size).
    """
    import torch

    window_frames = max(1, int(round(window_seconds * frames_per_second)))
    num_frames = hidden_states.shape[0]
    num_windows = max(1, num_frames // window_frames)
    trimmed = hidden_states[: num_windows * window_frames]
    pooled = trimmed.view(num_windows, window_frames, -1).mean(dim=1)
    return pooled


def build_labels(row: dict, window_seconds: float, num_windows: int):
    """Derives per-window multi-label non-verbal targets and one
    utterance-level emotion target from a build_training_set.py row's
    tagged_text plus any event timing metadata the source provided.
    Rows without word-level timing default every detected non-verbal tag to
    window 0 (a documented simplification — precise per-window supervision
    needs source timing that not every dataset provides equally).
    """
    import torch

    from data.tag_schema import ANY_TAG_RE, BARE_TAG_RE, EMOTION_TAG_RE

    nonverbal_targets = torch.zeros(num_windows, len(NONVERBAL_TAGS_NO_DURATION))
    emotion_target = EMOTION_TAGS.index("NEUTRAL")

    for span in ANY_TAG_RE.finditer(row["tagged_text"]):
        tag = span.group(0)
        m = BARE_TAG_RE.match(tag)
        if m and m.group(1).upper() in NONVERBAL_TAGS_NO_DURATION:
            cat_idx = NONVERBAL_TAGS_NO_DURATION.index(m.group(1).upper())
            nonverbal_targets[0, cat_idx] = 1.0
        m = EMOTION_TAG_RE.match(tag)
        if m:
            emotion_target = EMOTION_TAGS.index(m.group(1).upper())

    return nonverbal_targets, emotion_target


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train_classifier_head(args) -> None:
    import torch
    import torch.nn.functional as F

    from model.tokenizer_setup import setup_tokenizer_and_model

    cfg = load_config(args.config)
    device = torch.device(cfg["model"]["device"] if torch.backends.mps.is_available() else "cpu")

    processor, whisper = setup_tokenizer_and_model(cfg["model"]["base_model"])
    lora_dir = cfg["paths"]["lora_adapter_dir"]
    if os.path.isdir(lora_dir):
        from peft import PeftModel

        whisper = PeftModel.from_pretrained(whisper, lora_dir)
    whisper.to(device)
    for p in whisper.parameters():
        p.requires_grad = False
    whisper.eval()

    encoder = whisper.get_encoder() if hasattr(whisper, "get_encoder") else whisper.model.encoder
    hidden_size = whisper.config.d_model

    head = ParalinguisticClassifierHead(hidden_size, len(NONVERBAL_TAGS_NO_DURATION), len(EMOTION_TAGS))
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)

    tag = "subsample" if args.subsample else "full"
    train_path = os.path.join(cfg["data"]["processed_dir"], f"train_{tag}.jsonl")
    rows = [json.loads(l) for l in open(train_path)]

    frames_per_second = 50.0  # Whisper encoder: 50 hidden-state frames/sec (10ms hop, 20ms after conv stride)
    window_seconds = cfg["tag_reliability"]["layer2_classifier_window_seconds"]

    for epoch in range(3):
        total_loss = 0.0
        for row in rows:
            from data.audio_preprocessing import extract_log_mel, load_audio, pad_or_reject

            waveform = pad_or_reject(load_audio(row["audio_path"]))
            features = extract_log_mel(waveform, processor.feature_extractor)
            input_features = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                enc_out = encoder(input_features).last_hidden_state[0]  # (frames, hidden)

            num_windows = max(1, enc_out.shape[0] // max(1, int(window_seconds * frames_per_second)))
            windowed = window_encoder_hidden_states(enc_out, window_seconds, frames_per_second).unsqueeze(0)
            nonverbal_targets, emotion_target = build_labels(row, window_seconds, windowed.shape[1])

            nonverbal_logits, emotion_logits = head.forward(windowed)
            loss_nonverbal = F.binary_cross_entropy_with_logits(
                nonverbal_logits, nonverbal_targets.unsqueeze(0).to(device)
            )
            loss_emotion = F.cross_entropy(
                emotion_logits, torch.tensor([emotion_target], device=device)
            )
            loss = loss_nonverbal + loss_emotion

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        print(f"Classifier head epoch {epoch}: loss {total_loss / max(1, len(rows)):.4f}")

    os.makedirs(cfg["paths"]["classifier_head_dir"], exist_ok=True)
    torch.save(head.state_dict(), os.path.join(cfg["paths"]["classifier_head_dir"], "head.pt"))
    print(f"Saved classifier head to {cfg['paths']['classifier_head_dir']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--train", action="store_true")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--subsample", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.train:
        train_classifier_head(args)


if __name__ == "__main__":
    main()
