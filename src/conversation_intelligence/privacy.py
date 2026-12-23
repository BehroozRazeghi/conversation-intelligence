# SPDX-License-Identifier: Apache-2.0
"""Two privacy tools for conversation data.

``redact`` masks direct identifiers (e-mail addresses, phone numbers, card-like and long ID numbers, URLs)
in a transcript before it is sent to a hosted language model or exported. It is pattern matching: it does
not find names, addresses, or anything said in words ("my number is five five five ...").

``private_topic_counts`` answers "in how many meetings did each topic come up?" over a set of meetings with
differential privacy, so the published counts do not reveal whether any single meeting is in the set. Each
meeting contributes at most one to each topic and to at most ``max_topics`` topics, which bounds the L1
sensitivity at ``max_topics``; integer noise from the discrete Laplace mechanism is added to every count.
"""
from __future__ import annotations

import re

from .dp import alpha_for, noisy_counts
from .models import Transcript, Turn

PATTERNS = [
    ('EMAIL', re.compile(r'\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b')),
    ('URL', re.compile(r'\bhttps?://\S+', re.I)),
    ('CARD', re.compile(r'\b(?:\d[ -]?){13,19}\b')),
    ('PHONE', re.compile(r'(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?!\w)')),
    ('NUMBER', re.compile(r'\b\d{7,}\b')),
]


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for label, pattern in PATTERNS:
        text, n = pattern.subn(f'[{label}]', text)
        if n:
            counts[label] = counts.get(label, 0) + n
    return text, counts


def redact(transcript: Transcript) -> tuple[Transcript, dict[str, int]]:
    """A copy of the transcript with identifiers masked, and how many of each kind were masked.
    Word-level timing is dropped from changed turns, because the words no longer match."""
    totals: dict[str, int] = {}
    turns = []
    for t in transcript.turns:
        text, counts = redact_text(t.text)
        for k, v in counts.items():
            totals[k] = totals.get(k, 0) + v
        turns.append(Turn(t.speaker, t.start, t.end, text, t.words if not counts else []))
    return Transcript(turns, transcript.duration, dict(transcript.meta, redacted=True)), totals


def private_topic_counts(meetings: list[Transcript], topics: dict[str, list[str]], epsilon: float = 1.0, max_topics: int = 3) -> dict:
    """Noisy number of meetings that mention each topic. ``topics`` maps a topic name to its keywords.

    The privacy unit is one meeting (add or remove one whole meeting). The release is epsilon-DP for the
    realised epsilon in the result, which never exceeds the requested one. Topics and keywords must be chosen
    without looking at the meetings; the guarantee covers this one release, not repeated queries."""
    if max_topics < 1:
        raise ValueError('max_topics must be at least 1')
    counts = {name: 0 for name in topics}
    compiled = {name: re.compile('|'.join(rf'\b{re.escape(k.lower())}\b' for k in keywords)) for name, keywords in topics.items() if keywords}
    for meeting in meetings:
        text = meeting.text().lower()
        hits = [name for name, pattern in compiled.items() if pattern.search(text)]
        for name in sorted(hits)[:max_topics]:               # fixed order, so the cap does not depend on the data of other meetings
            counts[name] += 1
    alpha = alpha_for(epsilon, max_topics)
    noisy, realised = noisy_counts(counts, max_topics, alpha.numerator, alpha.denominator)
    return {'counts': {k: max(0, v) for k, v in noisy.items()}, 'epsilon': realised, 'requested_epsilon': epsilon,
            'sensitivity': max_topics, 'meetings': 'not released', 'unit': 'one meeting'}
