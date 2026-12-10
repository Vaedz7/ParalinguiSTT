from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from data.audio_preprocessing import WHISPER_SAMPLE_RATE, extract_log_mel, pad_or_reject
from data.tag_schema import ANY_TAG_RE, EMOTION_TAG_RE, PAUSE_TAG_RE, all_special_tokens

CONTROL_TOKEN_RE = re.compile(r"<\|[^|<>]*\|>")
_TAG_TOKENS = frozenset(all_special_tokens())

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

def reconstruct_tag_confidences(tokenizer, token_ids, token_probs) -> list[TaggedToken]:
    ids = [int(t) for t in token_ids]
    ids = ids[len(ids) - len(token_probs):]
    tokens: list[TaggedToken] = []
    run: list[int] = []

    def add_words(text: str) -> None:
        for word in CONTROL_TOKEN_RE.sub(" ", text).split():
            tokens.append(TaggedToken(word, is_tag=False, probability=1.0))

    def flush() -> None:
        if run:
            add_words(tokenizer.decode(run, skip_special_tokens=False))
            run.clear()

    i = 0
    while i < len(ids):
        piece = tokenizer.convert_ids_to_tokens(ids[i])
        if piece not in _TAG_TOKENS:
            run.append(ids[i])
            i += 1
            continue
        flush()
        if piece.endswith("]"):
            tokens.append(TaggedToken(piece, is_tag=True, probability=token_probs[i]))
            i += 1
            continue
        for j in range(i + 1, len(ids)):
            tail = tokenizer.decode(ids[i + 1 : j + 1], skip_special_tokens=False)
            if "]" in tail:
                body, rest = tail.split("]", 1)
                tag = f"{piece}{body}]"
                if PAUSE_TAG_RE.match(tag):
                    tokens.append(TaggedToken(tag, is_tag=True, probability=min(token_probs[i : j + 1])))
                    add_words(rest)
                    i = j
                break
        i += 1
    flush()
    return tokens

def gate_tokens(tokens: list[TaggedToken], confidence_threshold: float) -> str:
    return " ".join(t.text for t in tokens if not (t.is_tag and t.probability < confidence_threshold))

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

    tokens = reconstruct_tag_confidences(processor.tokenizer, token_ids, token_probs)

    emotion = next((t for t in reversed(tokens) if t.is_tag and EMOTION_TAG_RE.match(t.text)), None)

    return InferenceResult(
        raw_text=" ".join(t.text for t in tokens),
        gated_text=gate_tokens(tokens, confidence_threshold),
        dropped_tags=[(t.text, t.probability) for t in tokens if t.is_tag and t.probability < confidence_threshold],
        emotion_tag=emotion.text if emotion else None,
        emotion_confidence=emotion.probability if emotion else None,
    )

def strip_tags(tagged_text: str) -> str:
    return " ".join(ANY_TAG_RE.sub(" ", tagged_text).split())
