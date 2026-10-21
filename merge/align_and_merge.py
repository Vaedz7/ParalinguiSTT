from __future__ import annotations

from dataclasses import dataclass

from data.tag_schema import (
    EMOTION_TAGS,
    NONVERBAL_TAGS_NO_DURATION,
    format_emotion_tag,
    format_nonverbal_tag,
)


@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float


@dataclass
class ClassifierDetection:
    category: str
    window_start: float
    window_end: float
    confidence: float


def get_word_timestamps(processor, model, waveform, device) -> list[WordTimestamp]:
    import torch

    from data.audio_preprocessing import extract_log_mel

    features = extract_log_mel(waveform, processor.feature_extractor)
    input_features = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model.generate(
            input_features,
            return_timestamps=True,
            return_token_timestamps=True,
            return_dict_in_generate=True,
            language="en",
            task="transcribe",
        )

    result = processor.tokenizer._decode_asr(
        [{
            "tokens": out["sequences"].cpu(),
            "token_timestamps": out["token_timestamps"].cpu(),
        }],
        return_timestamps="word",
        return_language=False,
        time_precision=0.02,
    )
    words = []
    for chunk in result[1].get("chunks", []):
        start, end = chunk["timestamp"]
        if start is None or end is None:
            continue
        words.append(WordTimestamp(word=chunk["text"].strip(), start=float(start), end=float(end)))
    return words


def get_top_emotion(head, encoder_hidden_states, window_seconds: float) -> tuple[str, float]:
    import torch

    from model.classifier_head import window_encoder_hidden_states

    frames_per_second = 50.0
    windowed = window_encoder_hidden_states(encoder_hidden_states, window_seconds, frames_per_second)
    with torch.no_grad():
        _, emotion_logits = head.forward(windowed.unsqueeze(0))
    emotion_probs = torch.softmax(emotion_logits[0], dim=-1)
    best_idx = int(torch.argmax(emotion_probs))
    return EMOTION_TAGS[best_idx], float(emotion_probs[best_idx])


def run_classifier_detections(
    head, encoder_hidden_states, window_seconds: float, confidence_threshold: float
) -> list[ClassifierDetection]:
    import torch

    from model.classifier_head import window_encoder_hidden_states

    frames_per_second = 50.0
    windowed = window_encoder_hidden_states(encoder_hidden_states, window_seconds, frames_per_second)
    with torch.no_grad():
        nonverbal_logits, emotion_logits = head.forward(windowed.unsqueeze(0))
    nonverbal_probs = torch.sigmoid(nonverbal_logits[0])  # (num_windows, num_nonverbal)
    emotion_probs = torch.softmax(emotion_logits[0], dim=-1)

    detections = []
    for w_idx in range(nonverbal_probs.shape[0]):
        window_start = w_idx * window_seconds
        window_end = window_start + window_seconds
        for cat_idx, cat in enumerate(NONVERBAL_TAGS_NO_DURATION):
            conf = float(nonverbal_probs[w_idx, cat_idx])
            if conf >= confidence_threshold:
                detections.append(ClassifierDetection(cat, window_start, window_end, conf))

    best_emotion_idx = int(torch.argmax(emotion_probs))
    best_emotion_conf = float(emotion_probs[best_emotion_idx])
    if best_emotion_conf >= confidence_threshold:
        detections.append(
            ClassifierDetection(
                category=f"EMOTION:{EMOTION_TAGS[best_emotion_idx]}",
                window_start=0.0,
                window_end=float("inf"),
                confidence=best_emotion_conf,
            )
        )
    return detections


def merge_detections_into_transcript(
    words: list[WordTimestamp], detections: list[ClassifierDetection]
) -> str:
    if not words:
        emotion = next((d for d in detections if d.category.startswith("EMOTION:")), None)
        return format_emotion_tag(emotion.category.split(":")[1]) if emotion else ""

    tokens: list[str] = [w.word for w in words]
    insertions: list[tuple[int, str]] = []

    for det in detections:
        if det.category.startswith("EMOTION:"):
            continue
        midpoint = (det.window_start + det.window_end) / 2
        closest_idx = min(
            range(len(words)),
            key=lambda i: abs((words[i].start + words[i].end) / 2 - midpoint),
        )
        insertions.append((closest_idx, format_nonverbal_tag(det.category)))

    for idx, tag_text in sorted(insertions, key=lambda x: -x[0]):
        tokens.insert(idx, tag_text)

    emotion = next((d for d in detections if d.category.startswith("EMOTION:")), None)
    if emotion:
        tokens.append(format_emotion_tag(emotion.category.split(":")[1]))

    return " ".join(tokens)
