# SPDX-License-Identifier: Apache-2.0
"""Speaker attribution: combine "what was said" (ASR) with "who spoke when" (diarization) into speaker turns.

Two strategies with different failure modes:

    words   Transcribe the whole recording once, then give each timed word to the speaker who is active at
            that time. One ASR pass with full context; needs word times; in overlapped speech the recognizer
            hears a mixture and usually transcribes only the dominant speaker.
    turns   Cut the audio at the diarization boundaries and transcribe each speaker turn on its own. Works
            with any recognizer (no word times needed), but every boundary error cuts a word, very short
            turns lose context, and overlapped audio is transcribed once per speaker who is active in it.
"""
from __future__ import annotations

import bisect

import numpy as np

from .audio import RATE
from .diarize import merge
from .models import Segment, Transcript, Turn, Word


def assign_words(words: list[Word], segments: list[Segment], max_distance: float = 2.0) -> list[Word]:
    """Label each word with the speaker whose segments overlap it most; if nobody is active at that time,
    with the nearest speaker within ``max_distance`` seconds (else 'unknown')."""
    segments = sorted(segments, key=lambda s: s.start)
    starts = [s.start for s in segments]
    longest = max((s.duration for s in segments), default=0.0)
    out = []
    for w in words:
        lo = bisect.bisect_left(starts, w.start - longest)
        hi = bisect.bisect_right(starts, w.end)
        overlap: dict[str, float] = {}
        for seg in segments[lo:hi]:
            shared = min(seg.end, w.end) - max(seg.start, w.start)
            if shared > 0:
                overlap[seg.speaker] = overlap.get(seg.speaker, 0.0) + shared
        if overlap:
            speaker = max(overlap, key=overlap.get)
        else:
            mid = (w.start + w.end) / 2
            near = min(segments[max(0, lo - 1):hi + 1], default=None,
                       key=lambda s: min(abs(s.start - mid), abs(s.end - mid)))
            close = near is not None and min(abs(near.start - mid), abs(near.end - mid)) <= max_distance
            speaker = near.speaker if close else 'unknown'
        out.append(Word(w.text, w.start, w.end, speaker))
    return out


def words_to_turns(words: list[Word], max_gap: float = 1.2, max_seconds: float = 60.0) -> list[Turn]:
    """Group consecutive words of one speaker into turns; a long pause or a very long monologue starts a new turn."""
    turns: list[Turn] = []
    for w in sorted(words, key=lambda w: (w.start, w.end)):
        last = turns[-1] if turns else None
        if last and last.speaker == w.speaker and w.start - last.end <= max_gap and w.end - last.start <= max_seconds:
            last.words.append(w)
            last.end, last.text = max(last.end, w.end), f'{last.text} {w.text}'
        else:
            turns.append(Turn(w.speaker or 'unknown', w.start, w.end, w.text, [w]))
    return turns


def by_words(asr_words: list[Word], segments: list[Segment]) -> list[Turn]:
    return words_to_turns(assign_words(asr_words, segments))


def by_turns(samples: np.ndarray, segments: list[Segment], asr, gap: float = 0.4, pad: float = 0.1, min_seconds: float = 0.25) -> list[Turn]:
    """Transcribe each diarized turn separately. ``asr`` needs ``decode(samples) -> (text, words)``."""
    turns = []
    total = len(samples) / RATE
    for seg in merge(segments, gap):
        if seg.duration < min_seconds:
            continue
        pieces, words, step = [], [], getattr(asr, 'max_chunk', 24.0)
        a = max(0.0, seg.start - pad)
        end = min(total, seg.end + pad)
        while a < end:
            b = min(end, a + step)
            text, decoded = asr.decode(samples[int(a * RATE):int(b * RATE)])
            if text:
                pieces.append(text)
                words.extend(Word(w, round(a + s, 3), round(a + e, 3), seg.speaker) for w, s, e in decoded)
            a = b
        if pieces:
            turns.append(Turn(seg.speaker, seg.start, seg.end, ' '.join(pieces), words))
    return turns


def single_speaker(words: list[Word], speaker: str = 'S1') -> list[Turn]:
    return words_to_turns([Word(w.text, w.start, w.end, w.speaker or speaker) for w in words])


def to_transcript(turns: list[Turn], duration: float, **meta) -> Transcript:
    return Transcript(sorted(turns, key=lambda t: (t.start, t.end)), duration=duration, meta=meta)
