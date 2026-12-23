# SPDX-License-Identifier: Apache-2.0
"""Real-time transcription: feed audio as it arrives, get text events back.

Two designs with opposite trade-offs, behind the same interface (``accept(samples) -> events``, ``finish()``):

    StreamingTranscriber   A streaming transducer that updates its hypothesis every chunk. Words appear a few
                           hundred milliseconds after they are spoken ("partial" events) and are finalized at
                           each pause. Lower accuracy: the model sees little future context.
    ChunkedTranscriber     Voice activity detection plus an offline model: nothing is shown until the speaker
                           pauses, then the whole phrase arrives at once with batch-model accuracy.

Events are dicts: ``{'type': 'partial' | 'final', 'text': ..., 'start': ..., 'end': ...}`` with times in
seconds of audio. ``simulate`` replays a recording through either design as if it were live and measures
latency without waiting in real time.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import registry
from .audio import RATE


class StreamingTranscriber:
    def __init__(self, model: str | None = None, threads: int | None = None, endpoint_silence: float = 0.8):
        import sherpa_onnx
        self.model = model or os.environ.get('CONVO_STREAMING_MODEL') or registry.DEFAULTS['streaming']
        files = registry.resolve(self.model)
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=files['tokens'], encoder=files['encoder'], decoder=files['decoder'], joiner=files['joiner'],
            num_threads=threads or min(2, os.cpu_count() or 1), sample_rate=RATE, feature_dim=80, decoding_method='greedy_search',
            enable_endpoint_detection=True, rule1_min_trailing_silence=2.4, rule2_min_trailing_silence=endpoint_silence,
            rule3_min_utterance_length=30.0)
        self._stream = self._rec.create_stream()
        self._fed, self._segment_start, self._last = 0, 0.0, ''
        self.name = f'streaming/{self.model}'

    def _text(self) -> str:
        return self._rec.get_result(self._stream).strip().lower()

    def accept(self, samples: np.ndarray) -> list[dict]:
        events = []
        self._stream.accept_waveform(RATE, samples)
        self._fed += len(samples)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text, now = self._text(), self._fed / RATE
        if text and text != self._last:
            events.append({'type': 'partial', 'text': text, 'start': self._segment_start, 'end': now})
            self._last = text
        if self._rec.is_endpoint(self._stream):
            if text:
                events.append({'type': 'final', 'text': text, 'start': self._segment_start, 'end': now})
            self._rec.reset(self._stream)
            self._segment_start, self._last = now, ''
        return events

    def finish(self) -> list[dict]:
        self._stream.accept_waveform(RATE, np.zeros(int(0.8 * RATE), np.float32))     # flush the model's look-ahead
        self._stream.input_finished()
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        text = self._text()
        events = [{'type': 'final', 'text': text, 'start': self._segment_start, 'end': self._fed / RATE}] if text else []
        self._stream = self._rec.create_stream()
        self._fed, self._segment_start, self._last = 0, 0.0, ''
        return events


class ChunkedTranscriber:
    def __init__(self, asr=None, model: str | None = None, min_silence: float = 0.5, max_seconds: float = 15.0, threads: int | None = None):
        import sherpa_onnx
        if asr is None:
            from .asr import LocalAsr
            asr = LocalAsr(model, threads=threads)
        self._asr = asr
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = registry.resolve('silero-vad')
        config.silero_vad.min_silence_duration = min_silence
        config.silero_vad.min_speech_duration = 0.2
        config.silero_vad.max_speech_duration = max_seconds
        config.sample_rate = RATE
        self._config = config
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=60)
        self._window = config.silero_vad.window_size
        self._pending = np.zeros(0, np.float32)
        self.name = f'vad+{asr.model}'

    def _drain(self) -> list[dict]:
        events = []
        while not self._vad.empty():
            segment = self._vad.front
            start, samples = segment.start / RATE, np.asarray(segment.samples, np.float32)
            self._vad.pop()
            text, _ = self._asr.decode(samples)
            if text:
                events.append({'type': 'final', 'text': text, 'start': start, 'end': start + len(samples) / RATE})
        return events

    def accept(self, samples: np.ndarray) -> list[dict]:
        self._pending = np.concatenate([self._pending, samples])
        whole = len(self._pending) // self._window * self._window
        for i in range(0, whole, self._window):
            self._vad.accept_waveform(self._pending[i:i + self._window])
        self._pending = self._pending[whole:]
        return self._drain()

    def finish(self) -> list[dict]:
        import sherpa_onnx
        self._vad.flush()
        events = self._drain()
        self._vad = sherpa_onnx.VoiceActivityDetector(self._config, buffer_size_in_seconds=60)
        self._pending = np.zeros(0, np.float32)
        return events


def simulate(transcriber, samples: np.ndarray, chunk_seconds: float = 0.1) -> dict:
    """Replay ``samples`` as a live stream and return the events with the time each would have been shown.

    Audio block k arrives at time (k+1) * chunk; processing it takes the measured compute time and cannot
    start before the previous block is done, so a slow model falls behind exactly as it would live.
    ``events[i]['shown']`` is that emission time in seconds on the audio clock."""
    step, clock, events, compute = int(chunk_seconds * RATE), 0.0, [], 0.0
    blocks = [samples[i:i + step] for i in range(0, len(samples), step)]
    for k, block in enumerate(blocks):
        arrival = (k + 1) * chunk_seconds
        began = time.perf_counter()
        out = transcriber.accept(block)
        spent = time.perf_counter() - began
        compute += spent
        clock = max(clock, arrival) + spent
        events.extend({**e, 'shown': clock} for e in out)
    began = time.perf_counter()
    out = transcriber.finish()
    spent = time.perf_counter() - began
    compute += spent
    clock += spent
    events.extend({**e, 'shown': clock} for e in out)
    return {'events': events, 'compute_seconds': compute, 'audio_seconds': len(samples) / RATE,
            'text': ' '.join(e['text'] for e in events if e['type'] == 'final')}


def latency(run: dict, speech_start: float, speech_end: float) -> dict:
    """Latency of one utterance replayed with ``simulate``: when the first word appeared after speech began,
    and when the final text appeared after speech ended."""
    shown = [e['shown'] for e in run['events'] if e['text']]
    finals = [e['shown'] for e in run['events'] if e['type'] == 'final']
    return {'first_word': (min(shown) - speech_start) if shown else None,
            'final': (max(finals) - speech_end) if finals else None,
            'rtf': run['compute_seconds'] / run['audio_seconds'] if run['audio_seconds'] else 0.0}
