# SPDX-License-Identifier: Apache-2.0
"""The batch pipeline: audio -> words -> speaker turns -> structured record, with per-stage timings."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from . import attribute
from .models import MeetingRecord, Transcript


@dataclass
class Options:
    asr: str = 'local'                    # local | deepgram | openai
    asr_model: str | None = None
    diarizer: str = 'local'               # local | pyannote | channels | asr (speaker labels from the ASR service) | none
    embedding: str | None = None
    speakers: int | None = None           # known number of speakers; None = estimate
    threshold: float = 0.9                # clustering threshold of the local diarizer; higher = fewer speakers
    mode: str = 'words'                   # words | turns (see attribute.py)
    extract: str = 'auto'                 # auto | rules | anthropic | openai | none
    llm_model: str | None = None
    llm_base_url: str | None = None
    redact: bool = False                  # mask e-mail addresses, phone and card numbers before extraction
    threads: int | None = None
    names: dict[str, str] = field(default_factory=dict)      # speaker label -> display name


@dataclass
class Result:
    transcript: Transcript
    record: MeetingRecord | None
    timings: dict


_CACHE: dict = {}


def _cached(key, factory):
    """Models are loaded once per process and reused across meetings."""
    if key not in _CACHE:
        _CACHE[key] = factory()
    return _CACHE[key]


def transcribe(path: str | Path, options: Options | None = None) -> Result:
    """Audio file to a speaker-attributed transcript (no extraction)."""
    from .asr import make_asr
    from .audio import RATE, load_audio, load_channels
    from .diarize import channel_diarize, make_diarizer
    o = options or Options()
    timings: dict = {}
    began = time.perf_counter()
    channels = load_channels(path) if o.diarizer == 'channels' else None
    samples = load_audio(path) if channels is None else sum(channels) / len(channels)
    duration = len(samples) / RATE
    timings['load'] = time.perf_counter() - began

    use_asr_speakers = o.diarizer == 'asr'
    asr = _cached(('asr', o.asr, o.asr_model, o.threads, use_asr_speakers),
                  lambda: make_asr(o.asr, o.asr_model, threads=o.threads, diarize=use_asr_speakers))
    segments = None
    began = time.perf_counter()
    if o.diarizer == 'channels':
        segments = channel_diarize(channels)
    elif o.diarizer in ('local', 'pyannote'):
        diarizer = _cached(('diar', o.diarizer, o.embedding, o.speakers, o.threshold, o.threads),
                           lambda: make_diarizer(o.diarizer, embedding=o.embedding, num_speakers=o.speakers, threshold=o.threshold, threads=o.threads))
        segments = diarizer.diarize(samples)
    elif o.diarizer not in ('asr', 'none'):
        raise ValueError("diarizer must be 'local', 'pyannote', 'channels', 'asr' or 'none'")
    timings['diarization'] = time.perf_counter() - began

    began = time.perf_counter()
    if o.mode == 'turns' and segments is not None and hasattr(asr, 'decode'):
        turns, model = attribute.by_turns(samples, segments, asr), asr.model
    else:
        out = asr.transcribe(samples)
        model = out.model
        if segments is not None:
            turns = attribute.by_words(out.words, segments)
        elif out.speakers:
            turns = attribute.words_to_turns(out.words)
        else:
            turns = attribute.single_speaker(out.words)
    timings['asr'] = time.perf_counter() - began
    transcript = attribute.to_transcript(turns, duration, asr=model, diarizer=o.diarizer, mode=o.mode, source=Path(path).name)
    if o.names:
        transcript.rename_speakers(o.names)
    timings['audio_seconds'] = duration
    return Result(transcript, None, timings)


def analyze(transcript: Transcript, options: Options | None = None) -> tuple[MeetingRecord | None, dict]:
    """Transcript to a structured record. Returns (record, info); info reports redaction counts and timing."""
    from .extract import extract
    o = options or Options()
    if o.extract == 'none':
        return None, {}
    info: dict = {}
    source = transcript
    if o.redact:
        from .privacy import redact
        source, info['redacted'] = redact(transcript)
    began = time.perf_counter()
    record = extract(source, o.extract, o.llm_model, o.llm_base_url)
    info['extraction'] = time.perf_counter() - began
    return record, info


def process(path: str | Path, options: Options | None = None) -> Result:
    """Audio file to transcript and record."""
    result = transcribe(path, options)
    result.record, info = analyze(result.transcript, options)
    result.timings.update(info)
    return result
