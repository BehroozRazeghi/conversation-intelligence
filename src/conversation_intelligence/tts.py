# SPDX-License-Identifier: Apache-2.0
"""Text to speech, for reading a meeting record aloud ("spoken briefing").

    PiperTts        local neural voices on the CPU (the ``tts`` extra; the piper-tts runtime is GPL-3.0 licensed)
    ElevenLabsTts   ElevenLabs streaming API; needs ``ELEVENLABS_API_KEY``; text is sent to ElevenLabs

Both stream: ``stream(text)`` yields float32 audio blocks as they are produced, so playback can start after
the first sentence instead of after the whole text. ``speak`` collects the stream and reports
time-to-first-audio, the number that decides whether a voice interface feels responsive.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from . import registry
from .audio import pcm16
from .models import MeetingRecord
from .text import sentences


@dataclass
class Speech:
    samples: np.ndarray
    rate: int
    first_audio_seconds: float        # request to first audio block
    total_seconds: float              # request to last audio block

    @property
    def audio_seconds(self) -> float:
        return len(self.samples) / self.rate

    @property
    def rtf(self) -> float:
        return self.total_seconds / self.audio_seconds if len(self.samples) else 0.0


class PiperTts:
    def __init__(self, voice: str | None = None, speaker: int | None = None, speed: float = 1.0):
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError as e:
            raise RuntimeError('Local speech synthesis needs the tts extra: pip install "conversation-intelligence[tts]"') from e
        self.voice_name = voice or os.environ.get('CONVO_TTS_VOICE') or registry.DEFAULTS['tts']
        files = registry.resolve(self.voice_name)
        self._voice = PiperVoice.load(files['model'] if isinstance(files, dict) else files)
        self._config = SynthesisConfig(speaker_id=speaker, length_scale=1.0 / speed)
        self.rate = self._voice.config.sample_rate
        self.name = f'piper/{self.voice_name}'

    def stream(self, text: str) -> Iterator[np.ndarray]:
        for sentence in sentences(text) or [text]:           # one block per sentence: first audio after one sentence
            for chunk in self._voice.synthesize(sentence, syn_config=self._config):
                yield np.asarray(chunk.audio_float_array, np.float32)


class ElevenLabsTts:
    def __init__(self, voice: str | None = None, model: str | None = None, api_key: str | None = None):
        self.api_key = api_key or os.environ.get('ELEVENLABS_API_KEY')
        if not self.api_key:
            raise RuntimeError('Set ELEVENLABS_API_KEY to use the ElevenLabs backend')
        self.voice = voice or os.environ.get('ELEVENLABS_VOICE_ID', 'JBFqnCBsd6RMkjVDRZzb')
        self.model = model or os.environ.get('ELEVENLABS_MODEL', 'eleven_flash_v2_5')
        self.rate = 16000
        self.name = f'elevenlabs/{self.model}'

    def stream(self, text: str) -> Iterator[np.ndarray]:
        request = urllib.request.Request(
            f'https://api.elevenlabs.io/v1/text-to-speech/{self.voice}/stream?output_format=pcm_16000',
            data=json.dumps({'text': text, 'model_id': self.model}).encode(),
            headers={'xi-api-key': self.api_key, 'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=120) as response:
            carry = b''
            while block := response.read(8192):
                block = carry + block
                carry = block[len(block) // 2 * 2:]
                if len(block) >= 2:
                    yield pcm16(block)


def speak(tts, text: str) -> Speech:
    began, first, blocks = time.perf_counter(), None, []
    for block in tts.stream(text):
        if first is None and len(block):
            first = time.perf_counter() - began
        blocks.append(block)
    samples = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
    return Speech(samples, tts.rate, first or 0.0, time.perf_counter() - began)


def briefing(record: MeetingRecord, title: str = '') -> str:
    """The record as short spoken sentences."""
    parts = [f'{title}.' if title else '', record.summary]
    if record.decisions:
        parts.append(f'{len(record.decisions)} decision{"s" if len(record.decisions) != 1 else ""}. ' + ' '.join(_stop(d.text) for d in record.decisions))
    if record.action_items:
        lines = []
        for a in record.action_items:
            who = f'{a.owner}: ' if a.owner else ''
            due = f', due {a.due}' if a.due else ''
            lines.append(_stop(f'{who}{a.task.rstrip(".")}{due}'))
        parts.append(f'{len(record.action_items)} action item{"s" if len(record.action_items) != 1 else ""}. ' + ' '.join(lines))
    if record.open_questions:
        parts.append('Still open. ' + ' '.join(_stop(q.text) for q in record.open_questions))
    return ' '.join(p for p in parts if p)


def _stop(text: str) -> str:
    text = text.strip()
    return text if text.endswith(('.', '!', '?')) else text + '.'


def make_tts(backend: str = 'piper', voice: str | None = None, **options):
    if backend == 'piper':
        return PiperTts(voice, options.get('speaker'), options.get('speed', 1.0))
    if backend == 'elevenlabs':
        return ElevenLabsTts(voice, options.get('model'))
    raise ValueError("TTS backend must be 'piper' or 'elevenlabs'")
