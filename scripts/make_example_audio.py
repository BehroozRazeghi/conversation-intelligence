# SPDX-License-Identifier: Apache-2.0
"""Synthesize examples/product-sync.flac from examples/product-sync.txt with one Piper voice per speaker.

    pip install "conversation-intelligence[speech,tts]"
    convo models download piper-libritts-r
    python scripts/make_example_audio.py

The recording is synthetic speech of a scripted conversation, made so the quick start runs without any
download of meeting data. Real meetings are harder: see docs/evaluation.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from conversation_intelligence import registry
from conversation_intelligence.audio import RATE, resample
from conversation_intelligence.formats import load_transcript

ROOT = Path(__file__).resolve().parents[1]
VOICES = {'Maya': 54, 'Tom': 36, 'Priya': 26}          # speaker ids of the multi-speaker voice


def main() -> None:
    import soundfile as sf
    from piper_tts import PiperVoice, SynthesisConfig
    voice = PiperVoice.load(registry.resolve('piper-libritts-r')['model'])
    transcript = load_transcript(ROOT / 'examples' / 'product-sync.txt')
    rng = np.random.default_rng(7)
    pieces = [np.zeros(RATE // 2, np.float32)]
    for turn in transcript.turns:
        config = SynthesisConfig(speaker_id=VOICES[turn.speaker])
        audio = np.concatenate([c.audio_float_array for c in voice.synthesize(turn.text, syn_config=config)]).astype(np.float32)
        audio = resample(audio, voice.config.sample_rate)
        pieces += [0.8 * audio / np.abs(audio).max(), np.zeros(int(RATE * rng.uniform(0.5, 0.9)), np.float32)]
    samples = np.concatenate(pieces)
    samples += rng.normal(0, 0.002, len(samples)).astype(np.float32)          # a little room noise
    sf.write(ROOT / 'examples' / 'product-sync.flac', samples, RATE, subtype='PCM_16')
    print(f'wrote examples/product-sync.flac ({len(samples) / RATE:.0f} s)')


if __name__ == '__main__':
    main()
