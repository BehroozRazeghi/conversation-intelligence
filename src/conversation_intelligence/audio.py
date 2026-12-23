# SPDX-License-Identifier: Apache-2.0
"""Audio loading and resampling. Everything downstream works on 16 kHz mono float32 in [-1, 1]."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

RATE = 16000


def resample(samples: np.ndarray, rate: int, target: int = RATE) -> np.ndarray:
    if rate == target or not len(samples):
        return samples.astype(np.float32, copy=False)
    try:
        import soxr
        return soxr.resample(samples, rate, target).astype(np.float32)
    except ImportError:                                   # linear interpolation: adequate fallback, not hi-fi
        n = int(round(len(samples) * target / rate))
        return np.interp(np.linspace(0, len(samples) - 1, n), np.arange(len(samples)), samples).astype(np.float32)


def _read(path: Path) -> tuple[np.ndarray, int]:
    """(frames x channels) float32 and the sample rate. Falls back to ffmpeg for formats libsndfile cannot read."""
    try:
        import soundfile as sf
    except ImportError as e:
        raise RuntimeError('Reading audio needs the speech extra: pip install "conversation-intelligence[speech]"') from e
    try:
        data, rate = sf.read(str(path), dtype='float32', always_2d=True)
        return data, rate
    except Exception:
        if not shutil.which('ffmpeg'):
            raise RuntimeError(f'Cannot read {path.name}: unsupported format and ffmpeg is not installed') from None
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar', str(RATE), '-'],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).reshape(-1, 1), RATE


def load_audio(path: str | Path) -> np.ndarray:
    """Mono 16 kHz samples."""
    data, rate = _read(Path(path))
    return resample(data.mean(axis=1), rate)


def load_channels(path: str | Path) -> list[np.ndarray]:
    """One 16 kHz array per channel, for recordings with one speaker per channel (typical of phone calls)."""
    data, rate = _read(Path(path))
    return [resample(np.ascontiguousarray(data[:, c]), rate) for c in range(data.shape[1])]


def save_wav(path: str | Path, samples: np.ndarray, rate: int = RATE) -> None:
    import soundfile as sf
    sf.write(str(path), samples, rate, subtype='PCM_16')


def pcm16(data: bytes) -> np.ndarray:
    """Little-endian 16-bit PCM bytes to float32, as sent by the browser over the WebSocket."""
    return np.frombuffer(data[:len(data) // 2 * 2], '<i2').astype(np.float32) / 32768.0


def to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
