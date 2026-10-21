from __future__ import annotations

import numpy as np

WHISPER_SAMPLE_RATE = 16_000
MIN_UTTERANCE_SECONDS = 1.0


def materialize_hf_audio(audio_value, out_path: str, target_sr: int = WHISPER_SAMPLE_RATE) -> str:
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
    if waveform.size == 0:
        return None
    min_samples = int(min_seconds * sample_rate)
    if waveform.shape[0] < min_samples:
        pad = np.zeros(min_samples - waveform.shape[0], dtype=waveform.dtype)
        waveform = np.concatenate([waveform, pad])
    return waveform


def extract_log_mel(waveform: np.ndarray, feature_extractor) -> np.ndarray:
    features = feature_extractor(
        waveform, sampling_rate=WHISPER_SAMPLE_RATE, return_tensors="np"
    )
    return features.input_features[0]


def is_effectively_silent(waveform: np.ndarray, rms_threshold: float = 1e-4) -> bool:
    if waveform.size == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(waveform))))
    return rms < rms_threshold
