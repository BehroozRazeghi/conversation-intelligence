# SPDX-License-Identifier: Apache-2.0
"""Diarization error rate.

    DER = (missed speech + false alarm + speaker confusion) / total reference speech

All four quantities are speaker-time: an instant where two reference speakers talk counts twice in the
denominator, and a system that outputs one of them misses one speaker's worth of time. Hypothesis labels
are arbitrary, so they are first mapped one-to-one to reference speakers to maximise the time they agree.

Options follow common practice: ``collar`` removes that many seconds on each side of every reference
boundary from scoring (0 = strict, 0.25 = the forgiving NIST setting); ``skip_overlap`` leaves out every
region where two or more reference speakers are active.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..models import Segment
from .assignment import assign


def _activity(segments: Sequence[Segment], speakers: list[str], edges: np.ndarray) -> np.ndarray:
    """Boolean matrix speakers x elementary intervals: is the speaker active throughout the interval?"""
    active = np.zeros((len(speakers), len(edges) - 1), bool)
    index = {s: i for i, s in enumerate(speakers)}
    for seg in segments:
        a, b = np.searchsorted(edges, seg.start), np.searchsorted(edges, seg.end)
        active[index[seg.speaker], a:b] = True
    return active


def der(reference: Sequence[Segment], hypothesis: Sequence[Segment], *, collar: float = 0.0, skip_overlap: bool = False,
        uem: Sequence[tuple[float, float]] | None = None) -> dict:
    """Score one recording. ``uem`` lists the (start, end) regions to score; default is the whole recording."""
    reference = [s for s in reference if s.end > s.start]
    hypothesis = [s for s in hypothesis if s.end > s.start]
    points = {t for s in reference for t in (s.start, s.end)} | {t for s in hypothesis for t in (s.start, s.end)}
    for a, b in uem or ():
        points.update((a, b))
    if collar:
        for s in reference:
            for t in (s.start, s.end):
                points.update((t - collar, t + collar))
    edges = np.array(sorted(points))
    if len(edges) < 2:
        return {'der': 0.0, 'missed': 0.0, 'false_alarm': 0.0, 'confusion': 0.0, 'total': 0.0, 'mapping': {}}
    mid, dur = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    ref_names = sorted({s.speaker for s in reference})
    hyp_names = sorted({s.speaker for s in hypothesis})
    ref, hyp = _activity(reference, ref_names, edges), _activity(hypothesis, hyp_names, edges)

    scored = np.ones(len(mid), bool)
    if uem:
        scored = np.zeros(len(mid), bool)
        for a, b in uem:
            scored |= (mid > a) & (mid < b)
    if collar:
        for s in reference:
            for t in (s.start, s.end):
                scored &= ~((mid > t - collar) & (mid < t + collar))
    if skip_overlap:
        scored &= ref.sum(0) <= 1
    weight = dur * scored

    n_ref, n_hyp = ref.sum(0), hyp.sum(0)
    total = float((weight * n_ref).sum())
    missed = float((weight * np.maximum(n_ref - n_hyp, 0)).sum())
    false_alarm = float((weight * np.maximum(n_hyp - n_ref, 0)).sum())
    agree = (ref * weight) @ hyp.T.astype(float) if len(ref_names) and len(hyp_names) else np.zeros((len(ref_names), len(hyp_names)))
    pairs = assign((-agree).tolist()) if agree.size else []
    correct = float(sum(agree[i, j] for i, j in pairs))
    confusion = float((weight * np.minimum(n_ref, n_hyp)).sum()) - correct
    rate = (missed + false_alarm + confusion) / total if total else 0.0
    return {'der': rate, 'missed': missed, 'false_alarm': false_alarm, 'confusion': max(confusion, 0.0), 'total': total,
            'mapping': {hyp_names[j]: ref_names[i] for i, j in pairs if agree[i, j] > 0}}


def pooled(results: Sequence[dict]) -> dict:
    """Corpus-level DER: error time summed over recordings divided by reference speech time summed over recordings."""
    out = {k: sum(r[k] for r in results) for k in ('missed', 'false_alarm', 'confusion', 'total')}
    out['der'] = (out['missed'] + out['false_alarm'] + out['confusion']) / out['total'] if out['total'] else 0.0
    return out


def overlap_stats(segments: Sequence[Segment], uem: Sequence[tuple[float, float]] | None = None) -> dict:
    """How much of a recording has 0, 1, or 2+ speakers, and the DER floor of a system that can only ever
    output one speaker at a time (it must miss every extra speaker in overlapped regions)."""
    points = {t for s in segments for t in (s.start, s.end)}
    for a, b in uem or ():
        points.update((a, b))
    edges = np.array(sorted(points))
    if len(edges) < 2:
        return {'duration': 0.0, 'speech': 0.0, 'overlap': 0.0, 'speaker_time': 0.0, 'single_speaker_der_floor': 0.0}
    mid, dur = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    names = sorted({s.speaker for s in segments})
    count = _activity(segments, names, edges).sum(0)
    if uem:
        inside = np.zeros(len(mid), bool)
        for a, b in uem:
            inside |= (mid > a) & (mid < b)
        dur = dur * inside
    speech, overlap, speaker_time = float(dur[count >= 1].sum()), float(dur[count >= 2].sum()), float((dur * count).sum())
    return {'duration': float(dur.sum()), 'speech': speech, 'overlap': overlap, 'speaker_time': speaker_time,
            'overlap_share_of_speech': overlap / speech if speech else 0.0,
            'single_speaker_der_floor': float((dur * np.maximum(count - 1, 0)).sum()) / speaker_time if speaker_time else 0.0,
            'speakers': len(names)}
