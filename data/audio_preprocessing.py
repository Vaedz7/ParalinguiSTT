"""
Shared audio loading/normalization used by both the training pipeline
(build_training_set.py) and inference (model/inference.py), so features are
computed identically at train and test time.
"""
from __future__ import annotations

import numpy as np

WHISPER_SAMPLE_RATE = 16_000
MIN_UTTERANCE_SECONDS = 1.0  # shorter than this: pad (see pad_or_reject)


def materialize_hf_audio(audio_value, out_path: str, target_sr: int = WHISPER_SAMPLE_RATE) -> str:
    """Writes one HF `datasets` Audio-column value out to a real 16kHz mono
    wav file at out_path and returns out_path.

    Newer `datasets` releases (5.x, confirmed here on Sept 2026 installs)
    decode Audio columns as torchcodec AudioDecoder objects rather than a
    {"path", "array"} dict, and don't reliably expose a usable on-disk
    `path` for HF-hosted audio — so build_training_set.py materializes every
    clip once here instead of assuming a source file path exists.
    """
    import os

    import soundfile as sf

    if hasattr(audio_value, "get_all_samples"):
        samples = audio_value.get_all_samples()
        data = samples.data.numpy()
        sr = samples.sample_rate
    elif isinstance(audio_value, dict) and "array" in audio_value:
        arr = np.asarray(audio_value["array"], dtype=np.float32)
        data = arr[None, :] if arr.ndim == 1 else arr
        sr = audio_value["sampling_rate"]
    else:
        raise TypeError(f"unrecognized HF audio value type: {type(audio_value)}")

    mono = data.mean(axis=0) if data.ndim == 2 and data.shape[0] > 1 else data.reshape(-1)
    mono = mono.astype(np.float32)
    if sr != target_sr:
        import librosa

        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sf.write(out_path, mono, target_sr)
    return out_path


def load_audio(path: str, target_sr: int = WHISPER_SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as a mono float32 waveform resampled to target_sr."""
    import librosa

    waveform, _ = librosa.load(path, sr=target_sr, mono=True)
    return waveform.astype(np.float32)


def pad_or_reject(
    waveform: np.ndarray,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    min_seconds: float = MIN_UTTERANCE_SECONDS,
) -> np.ndarray | None:
    """Very short utterances (<1s, per the project's edge-case handling) are
    padded with trailing silence up to min_seconds rather than fed to the
    model as-is; returns None for zero-length audio, which callers should
    treat as an explicit reject.
    """
    if waveform.size == 0:
        return None
    min_samples = int(min_seconds * sample_rate)
    if waveform.shape[0] < min_samples:
        pad = np.zeros(min_samples - waveform.shape[0], dtype=waveform.dtype)
        waveform = np.concatenate([waveform, pad])
    return waveform


def extract_log_mel(waveform: np.ndarray, feature_extractor) -> np.ndarray:
    """feature_extractor is a transformers.WhisperFeatureExtractor. Kept as a
    thin wrapper (rather than calling the extractor inline everywhere) so
    train.py and model/inference.py share one code path.
    """
    features = feature_extractor(
        waveform, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="np"
    )
    return features.input_features[0]


def is_effectively_silent(waveform: np.ndarray, rms_threshold: float = 1e-4) -> bool:
    """Used by build_training_set.py to route silence-only clips to the
    [SILENCE] target instead of a normal transcript, and by
    compute_hallucination_rate.py to validate the control set is clean.
    """
    if waveform.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    return rms < rms_threshold
