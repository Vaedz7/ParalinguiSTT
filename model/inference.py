from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from data.audio_preprocessing import WHISPER_SAMPLE_RATE, extract_log_mel, pad_or_reject
from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE

TAG_TOKEN_RE = re.compile(r"^\[")


@dataclass
class TaggedToken:
    text: str
    is_tag: bool
    probability: float

@dataclass
class InferenceResult:
    raw_text: str
    gated_text: str
    dropped_tags: list[tuple[str, float]]
    emotion_tag: str | None = None
    emotion_confidence: float | None = None


def generate_with_scores(processor, model, waveform: np.ndarray, device):
    import torch

    padded = pad_or_reject(waveform)
    if padded is None:
        return None, None

    features = extract_log_mel(padded, processor.feature_extractor)
    input_features = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model.generate(
            input_features,
            output_scores=True,
            return_dict_in_generate=True,
            max_new_tokens=256,
            language="en",
            task="transcribe",
        )

    token_ids = out.sequences[0]

    probs = []
    gen_ids = token_ids[-len(out.scores):] if out.scores else token_ids
    for step_logits, chosen_id in zip(out.scores, gen_ids):
        step_probs = torch.softmax(step_logits[0], dim=-1)
        probs.append(float(step_probs[chosen_id]))

    return token_ids, probs


def _reconstruct_tag_confidences(processor, token_ids, token_probs) -> list[TaggedToken]:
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
    return " ".join(ANY_TAG_RE.sub(" ", tagged_text).split())
