"""
Layer 1 inference: the fine-tuned decoder generates tags inline as part of
its normal text output, with per-token confidence extracted so unreliable
tags can be dropped rather than trusted blindly (see Tag Reliability in the
project spec).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from data.audio_preprocessing import WHISPER_SAMPLE_RATE, extract_log_mel, pad_or_reject
from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE

TAG_TOKEN_RE = re.compile(r"^\[")


@dataclass
class TaggedToken:
    text: str          # the literal tag substring, e.g. "[SIGH]" or "[PAUSE:1.2s]"
    is_tag: bool
    probability: float  # 1.0 for plain word tokens; emission prob for tags


@dataclass
class InferenceResult:
    raw_text: str               # full decoder output, tags included, ungated
    gated_text: str              # raw_text with low-confidence tags dropped
    dropped_tags: list[tuple[str, float]]  # (tag_text, probability) that fell below threshold
    # Reported regardless of whether the emotion tag cleared the confidence
    # gate (None if the decoder never emitted an EMOTION tag at all) — lets
    # a caller (e.g. the demo) show "what the model thinks" even when it
    # wasn't confident enough to keep the tag in gated_text.
    emotion_tag: str | None = None
    emotion_confidence: float | None = None


def generate_with_scores(processor, model, waveform: np.ndarray, device):
    """Runs Whisper generation with output_scores=True and returns
    (token_ids, per_token_probability), so tag confidence can be assessed.
    """
    import torch

    padded = pad_or_reject(waveform)
    if padded is None:
        return None, None  # silence/empty input; caller emits [SILENCE]

    features = extract_log_mel(padded, processor.feature_extractor)
    input_features = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model.generate(
            input_features,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=256,
            # Without forcing these, Whisper's default auto language
            # detection runs per-utterance and can misfire (observed:
            # detecting Kannada on a plain "Yeah?" clip) — training targets
            # are always English/transcribe (data/audio_preprocessing.py,
            # config.yaml model.language/model.task), so decoding must match
            # or it silently drifts onto a different path than what training
            # conditioned the model on, which was masking whether tag tokens
            # had actually been learned at all.
            language="en",
            task="transcribe",
        )

    token_ids = out.sequences[0]
    # out.scores[i] are logits for the (i+1)-th generated token, over the
    # decoder's start token offset; softmax to get the emission probability
    # of the token actually chosen at each step.
    probs = []
    gen_ids = token_ids[-len(out.scores):] if out.scores else token_ids
    for step_logits, chosen_id in zip(out.scores, gen_ids):
        step_probs = torch.softmax(step_logits[0], dim=-1)
        probs.append(float(step_probs[chosen_id]))

    return token_ids, probs


def _reconstruct_tag_confidences(processor, token_ids, token_probs) -> list[TaggedToken]:
    """Decodes token-by-token, grouping consecutive non-tag tokens into words
    and tag tokens (which may span multiple subword pieces, e.g.
    "[PAUSE" + ":1.2s]") into single TaggedToken entries, whose confidence is
    the minimum per-token probability across the tag's pieces — a tag is
    only as trustworthy as its least-confident piece.
    """
    pieces = []
    offset = len(token_ids) - len(token_probs)
    for i, prob in enumerate(token_probs):
        tid = token_ids[offset + i]
        piece = processor.tokenizer.decode([tid], skip_special_tokens=False).strip()
        if piece:
            pieces.append((piece, prob))

    text = processor.tokenizer.decode(
        token_ids[offset:], skip_special_tokens=True
    )

    tokens: list[TaggedToken] = []

    # Simpler and more robust than re-deriving spans from subword pieces:
    # decode the full string, then for each bracketed tag substring, take the
    # minimum probability among any raw pieces whose text is a substring of
    # that tag span (covers "[PAUSE" + ":1.2s]" style splits).
    spans = list(ANY_TAG_RE.finditer(text))
    cursor = 0
    for span in spans:
        if span.start() > cursor:
            for word in text[cursor:span.start()].split():
                tokens.append(TaggedToken(word, is_tag=False, probability=1.0))
        tag_text = span.group(0)
        overlapping = [p for piece_text, p in pieces if piece_text and piece_text in tag_text]
        confidence = min(overlapping) if overlapping else 0.0
        tokens.append(TaggedToken(tag_text, is_tag=True, probability=confidence))
        cursor = span.end()
    if cursor < len(text):
        for word in text[cursor:].split():
            tokens.append(TaggedToken(word, is_tag=False, probability=1.0))

    return tokens


def infer(
    processor,
    model,
    waveform: np.ndarray,
    device,
    confidence_threshold: float = 0.6,
) -> InferenceResult:
    token_ids, token_probs = generate_with_scores(processor, model, waveform, device)
    if token_ids is None:
        return InferenceResult(raw_text="[SILENCE]", gated_text="[SILENCE]", dropped_tags=[])

    tokens = _reconstruct_tag_confidences(processor, token_ids, token_probs)

    raw_parts = [t.text for t in tokens]
    gated_parts = []
    dropped = []
    emotion_tag = None
    emotion_confidence = None
    for t in tokens:
        if t.is_tag and EMOTION_TAG_RE.match(t.text):
            emotion_tag = t.text
            emotion_confidence = t.probability
        if t.is_tag and t.probability < confidence_threshold:
            dropped.append((t.text, t.probability))
            continue
        gated_parts.append(t.text)

    return InferenceResult(
        raw_text=" ".join(raw_parts),
        gated_text=" ".join(gated_parts),
        dropped_tags=dropped,
        emotion_tag=emotion_tag,
        emotion_confidence=emotion_confidence,
    )


def strip_tags(tagged_text: str) -> str:
    """Removes every tag, leaving plain words — used for WER computation."""
    return " ".join(ANY_TAG_RE.sub(" ", tagged_text).split())
