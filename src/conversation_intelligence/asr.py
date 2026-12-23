# SPDX-License-Identifier: Apache-2.0
"""Speech recognition backends behind one interface: ``transcribe(samples) -> list[Word]``.

    LocalAsr          ONNX models on the CPU through sherpa-onnx (Parakeet, Whisper, Moonshine)
    DeepgramAsr       Deepgram's hosted API (Nova-3 by default); can also return speaker labels
    OpenAICompatAsr   any server with the OpenAI ``/audio/transcriptions`` endpoint (OpenAI, Groq, a local
                      faster-whisper or vLLM server)

Words carry start and end times in seconds. Models that do not emit word times (Whisper and Moonshine in
this runtime) get times interpolated inside each voice-activity segment, which is accurate to roughly a
second: enough to order turns, not enough to assign words to speakers inside overlapped speech.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.request
import uuid
from dataclasses import dataclass, field

import numpy as np

from . import registry
from .audio import RATE, to_pcm16
from .models import Word


@dataclass
class AsrOutput:
    words: list[Word]
    seconds: float = 0.0                      # processing time
    audio_seconds: float = 0.0
    model: str = ''
    speakers: bool = False                    # True when the backend already labelled words with speakers
    exact_times: bool = True                  # False when word times were interpolated
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return ' '.join(w.text for w in self.words)


def _split_at_pauses(samples: np.ndarray, start: float, end: float, max_seconds: float) -> list[tuple[float, float]]:
    """Split a region that is too long at its quietest 50 ms frame in the second half of the allowed length."""
    out = []
    while end - start > max_seconds:
        lo, hi = int((start + 0.5 * max_seconds) * RATE), int((start + max_seconds) * RATE)
        hop = RATE // 20
        frames = samples[lo:lo + (hi - lo) // hop * hop].reshape(-1, hop)
        cut = (lo + (int(np.argmin((frames ** 2).mean(axis=1))) + 0.5) * hop) / RATE
        out.append((start, cut))
        start = cut
    out.append((start, end))
    return out


def speech_chunks(samples: np.ndarray, max_seconds: float = 24.0, min_silence: float = 0.35, pad: float = 0.15,
                  vad_model: str = 'silero-vad') -> list[tuple[float, float]]:
    """Speech regions from a voice activity detector, cut and merged into chunks no longer than ``max_seconds``.
    Cutting at silences keeps words whole and keeps every chunk inside the 30 s window of Whisper-style models."""
    import sherpa_onnx
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = registry.resolve(vad_model)
    config.silero_vad.min_silence_duration = min_silence
    config.silero_vad.min_speech_duration = 0.2
    config.silero_vad.max_speech_duration = max_seconds
    config.sample_rate = RATE
    vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)
    window, regions = config.silero_vad.window_size, []

    def drain():
        while not vad.empty():
            regions.append((vad.front.start / RATE, (vad.front.start + len(vad.front.samples)) / RATE))
            vad.pop()

    for i in range(0, len(samples), window):
        vad.accept_waveform(samples[i:i + window])
        drain()
    vad.flush()
    drain()
    total = len(samples) / RATE
    chunks: list[tuple[float, float]] = []
    for start, end in regions:
        start, end = max(0.0, start - pad), min(total, end + pad)
        if chunks:
            start = max(start, chunks[-1][1])
        for a, b in _split_at_pauses(samples, start, end, max_seconds):
            if chunks and a - chunks[-1][1] < 0.6 and b - chunks[-1][0] <= max_seconds:
                chunks[-1] = (chunks[-1][0], b)
            elif b > a:
                chunks.append((a, b))
    return chunks


def _join_tokens(tokens: list[str], times: list[float], end: float) -> list[tuple[str, float, float]]:
    """Sentence-piece tokens (a leading space starts a word) to (word, start, end)."""
    words: list[list] = []
    for token, t in zip(tokens, times):
        if token.startswith((' ', '\u2581')) or not words:
            words.append([token.lstrip(' \u2581'), t, t])
        else:
            words[-1][0] += token
        words[-1][2] = t
    out = []
    for i, (text, start, last) in enumerate(words):
        stop = words[i + 1][1] if i + 1 < len(words) else min(end, last + 0.4)
        if text:
            out.append((text, start, max(stop, start + 0.02)))
    return out


def _spread(text: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """Interpolate word times across a chunk in proportion to word length."""
    words = text.split()
    total = sum(len(w) + 1 for w in words) or 1
    out, t = [], start
    for w in words:
        step = (end - start) * (len(w) + 1) / total
        out.append((w, t, t + step))
        t += step
    return out


class LocalAsr:
    """Offline (non-streaming) recognition on the CPU."""

    def __init__(self, model: str | None = None, threads: int | None = None):
        import sherpa_onnx
        self.model = model or os.environ.get('CONVO_ASR_MODEL') or registry.DEFAULTS['asr']
        entry = registry.CATALOG.get(self.model, {})
        if entry.get('kind') != 'asr':
            raise ValueError(f'{self.model!r} is not a batch ASR model; choose one of '
                             + ', '.join(n for n, e in registry.CATALOG.items() if e['kind'] == 'asr'))
        files, threads = registry.resolve(self.model), threads or min(4, os.cpu_count() or 1)
        self.family = entry['family']
        if self.family == 'transducer':
            self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=files['encoder'], decoder=files['decoder'], joiner=files['joiner'], tokens=files['tokens'],
                num_threads=threads, model_type='nemo_transducer')
        elif self.family == 'whisper':
            self._rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=files['encoder'], decoder=files['decoder'], tokens=files['tokens'], num_threads=threads)
        else:
            self._rec = sherpa_onnx.OfflineRecognizer.from_moonshine(
                preprocessor=files['preprocessor'], encoder=files['encoder'], uncached_decoder=files['uncached_decoder'],
                cached_decoder=files['cached_decoder'], tokens=files['tokens'], num_threads=threads)
        self.exact_times = self.family == 'transducer'
        self.max_chunk = 24.0 if self.family != 'moonshine' else 12.0

    def decode(self, samples: np.ndarray) -> tuple[str, list[tuple[str, float, float]]]:
        """One chunk (at most about 30 s): text and words with times relative to the chunk."""
        if len(samples) < RATE // 10:
            return '', []
        stream = self._rec.create_stream()
        if self.family == 'whisper' and hasattr(stream, 'set_option'):
            stream.set_option('max_tokens_per_second', '12')      # the default (6) truncates fast speech
        stream.accept_waveform(RATE, samples)
        self._rec.decode_stream(stream)
        result, length = stream.result, len(samples) / RATE
        text = result.text.strip()
        if self.exact_times and len(result.timestamps) == len(result.tokens) and result.tokens:
            return text, _join_tokens(list(result.tokens), list(result.timestamps), length)
        return text, _spread(text, 0.0, length)

    def transcribe(self, samples: np.ndarray, chunks: list[tuple[float, float]] | None = None) -> AsrOutput:
        began = time.perf_counter()
        if chunks is None:
            chunks = speech_chunks(samples, max_seconds=self.max_chunk)
        words: list[Word] = []
        for start, end in chunks:
            for piece in range(int(np.ceil((end - start) / 28.0))):        # hard split only if a caller passes long chunks
                a, b = start + 28.0 * piece, min(end, start + 28.0 * (piece + 1))
                _, decoded = self.decode(samples[int(a * RATE):int(b * RATE)])
                words.extend(Word(w, round(a + s, 3), round(a + e, 3)) for w, s, e in decoded)
        return AsrOutput(words, time.perf_counter() - began, len(samples) / RATE, self.model, exact_times=self.exact_times)


def _wav_bytes(samples: np.ndarray) -> bytes:
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(to_pcm16(samples))
    return buffer.getvalue()


def _post(url: str, body: bytes, headers: dict, timeout: float = 600.0) -> dict:
    request = urllib.request.Request(url, data=body, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'{url.split("?")[0]} returned HTTP {e.code}: {e.read()[:300].decode(errors="replace")}') from None


def parse_deepgram(payload: dict) -> tuple[list[Word], bool]:
    """Words from a Deepgram pre-recorded response; speaker labels when the request asked for diarization."""
    alternatives = payload.get('results', {}).get('channels', [{}])[0].get('alternatives', [{}])
    raw = alternatives[0].get('words', []) if alternatives else []
    labelled = any('speaker' in w for w in raw)
    words = [Word(w.get('punctuated_word') or w['word'], float(w['start']), float(w['end']),
                  f"S{int(w['speaker']) + 1}" if 'speaker' in w else None) for w in raw]
    return words, labelled


class DeepgramAsr:
    """Deepgram pre-recorded transcription. Needs ``DEEPGRAM_API_KEY``. Audio is uploaded to Deepgram."""

    def __init__(self, model: str | None = None, api_key: str | None = None, diarize: bool = False,
                 base_url: str = 'https://api.deepgram.com'):
        self.model = model or os.environ.get('CONVO_DEEPGRAM_MODEL', 'nova-3')
        self.api_key = api_key or os.environ.get('DEEPGRAM_API_KEY')
        if not self.api_key:
            raise RuntimeError('Set DEEPGRAM_API_KEY to use the Deepgram backend')
        self.diarize, self.base_url = diarize, base_url.rstrip('/')

    def transcribe(self, samples: np.ndarray, chunks=None) -> AsrOutput:
        began = time.perf_counter()
        url = f'{self.base_url}/v1/listen?model={self.model}&smart_format=true&punctuate=true' + ('&diarize=true' if self.diarize else '')
        payload = _post(url, _wav_bytes(samples), {'Authorization': f'Token {self.api_key}', 'Content-Type': 'audio/wav'})
        words, labelled = parse_deepgram(payload)
        return AsrOutput(words, time.perf_counter() - began, len(samples) / RATE, f'deepgram/{self.model}', speakers=labelled,
                         meta={'request_id': payload.get('metadata', {}).get('request_id')})


def parse_openai(payload: dict, duration: float) -> tuple[list[Word], bool]:
    """Words from an OpenAI-style ``verbose_json`` transcription; falls back to segments, then to plain text."""
    if payload.get('words'):
        return [Word(w['word'].strip(), float(w['start']), float(w['end'])) for w in payload['words'] if w['word'].strip()], True
    words: list[Word] = []
    for seg in payload.get('segments') or []:
        words.extend(Word(w, round(s, 3), round(e, 3)) for w, s, e in _spread(seg.get('text', ''), float(seg['start']), float(seg['end'])))
    if not words and payload.get('text'):
        words = [Word(w, round(s, 3), round(e, 3)) for w, s, e in _spread(payload['text'], 0.0, duration)]
    return words, False


class OpenAICompatAsr:
    """``POST {base_url}/audio/transcriptions`` with word timestamps. Works with OpenAI (``whisper-1``) and with
    self-hosted servers that implement the same endpoint. Long audio is sent in chunks cut at silences."""

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        self.model = model or os.environ.get('CONVO_OPENAI_ASR_MODEL', 'whisper-1')
        self.base_url = (base_url or os.environ.get('CONVO_ASR_BASE_URL') or 'https://api.openai.com/v1').rstrip('/')
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY', '')

    def _request(self, samples: np.ndarray) -> dict:
        boundary = uuid.uuid4().hex
        fields = [('model', self.model), ('response_format', 'verbose_json'), ('timestamp_granularities[]', 'word')]
        body = b''.join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields)
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                 'Content-Type: audio/wav\r\n\r\n').encode() + _wav_bytes(samples) + f'\r\n--{boundary}--\r\n'.encode()
        headers = {'Content-Type': f'multipart/form-data; boundary={boundary}'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        return _post(f'{self.base_url}/audio/transcriptions', body, headers)

    def transcribe(self, samples: np.ndarray, chunks: list[tuple[float, float]] | None = None) -> AsrOutput:
        began, words, exact = time.perf_counter(), [], True
        if chunks is None:                                # 10-minute pieces stay under the usual 25 MB upload limit
            step = 600 * RATE
            chunks = [(i / RATE, min(len(samples), i + step) / RATE) for i in range(0, len(samples), step)]
        for start, end in chunks:
            piece, timed = parse_openai(self._request(samples[int(start * RATE):int(end * RATE)]), end - start)
            exact &= timed
            words.extend(Word(w.text, round(w.start + start, 3), round(w.end + start, 3)) for w in piece)
        return AsrOutput(words, time.perf_counter() - began, len(samples) / RATE, f'openai/{self.model}', exact_times=exact)


def make_asr(backend: str = 'local', model: str | None = None, **options):
    backend = backend or os.environ.get('CONVO_ASR', 'local')
    if backend == 'local':
        return LocalAsr(model, threads=options.get('threads'))
    if backend == 'deepgram':
        return DeepgramAsr(model, diarize=options.get('diarize', False))
    if backend == 'openai':
        return OpenAICompatAsr(model, base_url=options.get('base_url'))
    raise ValueError("ASR backend must be 'local', 'deepgram' or 'openai'")
