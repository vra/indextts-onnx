"""Audio I/O, resampling, mel spectrogram, and fbank — pure numpy/librosa."""

import os
import numpy as np
import librosa


def load_and_cut(path: str, max_seconds: float = 15.0, sr: int | None = None) -> tuple[np.ndarray, int]:
    audio, orig_sr = librosa.load(path, sr=sr)
    max_samples = int(max_seconds * (sr or orig_sr))
    if audio.shape[0] > max_samples:
        audio = audio[:max_samples]
    return audio, sr or orig_sr


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def mel_spectrogram(
    audio: np.ndarray,
    sr: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    pad = (n_fft - hop_length) // 2
    audio = np.pad(audio, (pad, pad), mode="reflect")
    S = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        center=False,
        power=1.0,
    )
    S = np.log(np.clip(S, a_min=1e-5, a_max=None))
    return S


def fbank(audio: np.ndarray, sr: int = 16000, n_mels: int = 80) -> np.ndarray:
    S = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=n_mels,
        fmin=20,
        fmax=sr // 2,
        center=True,
        power=2.0,
    )
    log_S = np.log(np.clip(S, a_min=1e-10, a_max=None))
    feat = log_S.T  # (T, n_mels)
    feat = feat - feat.mean(axis=0, keepdims=True)
    return feat


_seamless_mel_filters = None


def _load_seamless_mel_filters(model_dir: str | None = None) -> np.ndarray:
    """Load the pre-computed Kaldi mel filter bank for SeamlessM4T."""
    global _seamless_mel_filters
    if _seamless_mel_filters is not None:
        return _seamless_mel_filters

    search_paths = []
    if model_dir:
        search_paths.append(os.path.join(model_dir, "seamless_mel_filters.npy"))
    search_paths.append(
        os.path.join(os.path.dirname(__file__), "seamless_mel_filters.npy")
    )

    for path in search_paths:
        if os.path.isfile(path):
            _seamless_mel_filters = np.load(path)
            return _seamless_mel_filters

    raise FileNotFoundError(
        "seamless_mel_filters.npy not found. "
        "Generate it from transformers: mel_filter_bank(257, 80, 20, 8000, 16000, "
        "norm=None, mel_scale='kaldi', triangularize_in_mel_space=True)"
    )


def seamless_m4t_features(
    audio: np.ndarray,
    sr: int = 16000,
    n_mels: int = 80,
    stride: int = 2,
    model_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract features matching SeamlessM4TFeatureExtractor (Kaldi fbank + stride).

    Returns (input_features, attention_mask) ready for wav2vec2-bert ONNX model.
    """
    mel_filters = _load_seamless_mel_filters(model_dir)

    waveform = audio.astype(np.float64) * (2**15)

    frame_length = 400
    hop_length = 160
    n_fft = 512

    n_frames = 1 + (len(waveform) - frame_length) // hop_length

    povey_window = np.power(
        0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame_length) / (frame_length - 1)),
        0.85,
    ).astype(np.float64)

    mel_floor = np.finfo(np.float32).eps
    fbank_feat = np.zeros((n_frames, n_mels), dtype=np.float64)

    buf = np.zeros(n_fft, dtype=np.float64)
    for i in range(n_frames):
        start = i * hop_length
        buf[:frame_length] = waveform[start:start + frame_length]
        buf[:frame_length] -= buf[:frame_length].mean()
        buf[1:frame_length] -= 0.97 * buf[:frame_length - 1]
        buf[0] *= 1 - 0.97
        buf[:frame_length] *= povey_window
        spectrum = np.fft.rfft(buf)
        power = np.abs(spectrum) ** 2
        mel_energy = np.maximum(mel_floor, mel_filters.T @ power)
        fbank_feat[i] = np.log(mel_energy)

    fbank_feat = fbank_feat.astype(np.float32)

    fbank_mean = fbank_feat.mean(axis=0, keepdims=True)
    fbank_var = fbank_feat.var(axis=0, ddof=1, keepdims=True)
    fbank_feat = (fbank_feat - fbank_mean) / np.sqrt(fbank_var + 1e-7)

    if stride > 1:
        T = fbank_feat.shape[0]
        pad = (stride - T % stride) % stride
        if pad > 0:
            fbank_feat = np.pad(fbank_feat, ((0, pad), (0, 0)))
            T += pad
        fbank_feat = fbank_feat.reshape(T // stride, n_mels * stride)

    input_features = fbank_feat[np.newaxis, ...].astype(np.float32)
    attention_mask = np.ones((1, fbank_feat.shape[0]), dtype=np.int64)
    return input_features, attention_mask


def save_wav(path: str, audio: np.ndarray, sr: int = 22050) -> None:
    import soundfile as sf
    audio_int16 = np.clip(audio * 32767, -32767, 32767).astype(np.int16)
    sf.write(path, audio_int16, sr)
