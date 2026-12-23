# SPDX-License-Identifier: Apache-2.0
"""Transcript and diarization file formats: JSON, SRT, WebVTT, plain "Speaker: text", RTTM, Markdown."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .models import MeetingRecord, Segment, Transcript, Turn

_TIME = re.compile(r'(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})')
_CUE = re.compile(r'(\S+)\s+-->\s+(\S+)')
_SPEAKER = re.compile(r'^\s*(?:<v\s+([^>]+)>|\[([^\]]{1,40})\]\s*:?|([A-Za-z][\w .\'-]{0,39}):)\s*(.*)$', re.S)


def _seconds(stamp: str) -> float:
    m = _TIME.fullmatch(stamp.strip())
    if not m:
        raise ValueError(f'Bad timestamp: {stamp!r}')
    h, mnt, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mnt) * 60 + int(s) + int(ms.ljust(3, '0')) / 1000


def _stamp(seconds: float, sep: str = ',') -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    return f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}'


def _split_speaker(text: str, default: str) -> tuple[str, str]:
    m = _SPEAKER.match(text)
    if not m:
        return default, text.strip()
    return (m.group(1) or m.group(2) or m.group(3)).strip(), m.group(4).replace('</v>', '').strip()


def parse_subtitles(text: str) -> Transcript:
    """SRT or WebVTT. A leading "Name:", "[Name]" or ``<v Name>`` sets the speaker of a cue."""
    turns, speaker = [], 'Speaker 1'
    for block in re.split(r'\n\s*\n', text.replace('\r\n', '\n').strip()):
        lines = [l for l in block.split('\n') if l.strip()]
        cue = next((i for i, l in enumerate(lines) if _CUE.search(l)), None)
        if cue is None or cue + 1 >= len(lines):
            continue
        m = _CUE.search(lines[cue])
        speaker, body = _split_speaker(' '.join(lines[cue + 1:]), speaker)
        if body:
            turns.append(Turn(speaker, _seconds(m.group(1)), _seconds(m.group(2)), body))
    return Transcript(turns, max((t.end for t in turns), default=0.0), {'source': 'subtitles'})


def parse_plain(text: str, words_per_second: float = 2.5) -> Transcript:
    """Lines of "Speaker: text". Times are estimated from word counts and marked as such in ``meta``."""
    turns, clock, speaker = [], 0.0, 'Speaker 1'
    for line in text.splitlines():
        if not line.strip():
            continue
        speaker, body = _split_speaker(line, speaker)
        if not body:
            continue
        length = max(1.0, len(body.split()) / words_per_second)
        turns.append(Turn(speaker, round(clock, 2), round(clock + length, 2), body))
        clock += length + 0.3
    return Transcript(turns, clock, {'source': 'text', 'times_estimated': True})


def load_transcript(path: Path) -> Transcript:
    path = Path(path)
    text = path.read_text(encoding='utf-8-sig')
    suffix = path.suffix.lower()
    if suffix == '.json':
        data = json.loads(text)
        return Transcript.from_dict(data.get('transcript', data))
    if suffix in ('.srt', '.vtt') or '-->' in text[:2000]:
        return parse_subtitles(text)
    return parse_plain(text)


def to_srt(transcript: Transcript, vtt: bool = False) -> str:
    sep = '.' if vtt else ','
    blocks = [f'{i}\n{_stamp(t.start, sep)} --> {_stamp(t.end, sep)}\n{t.speaker}: {t.text}' for i, t in enumerate(transcript.turns, 1)]
    return ('WEBVTT\n\n' if vtt else '') + '\n\n'.join(blocks) + '\n'


def read_rttm(path: Path) -> list[Segment]:
    out = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0] == 'SPEAKER':
            out.append(Segment(float(parts[3]), float(parts[3]) + float(parts[4]), parts[7]))
    return sorted(out, key=lambda s: (s.start, s.end))


def to_rttm(segments: list[Segment], name: str = 'audio') -> str:
    return ''.join(f'SPEAKER {name} 1 {s.start:.3f} {s.end - s.start:.3f} <NA> <NA> {s.speaker} <NA> <NA>\n' for s in segments)


def read_uem(path: Path) -> list[tuple[float, float]]:
    return [(float(p[2]), float(p[3])) for p in (l.split() for l in Path(path).read_text().splitlines()) if len(p) >= 4]


def _clock(seconds: float) -> str:
    s = int(seconds)
    return f'{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}' if s >= 3600 else f'{s // 60}:{s % 60:02d}'


def to_markdown(transcript: Transcript, record: MeetingRecord | None = None, title: str = 'Meeting', turns: bool = True) -> str:
    """Minutes: summary, decisions and action items with time-stamped evidence, then the transcript."""
    lines = [f'# {title}', '']
    if record:
        lines += ['## Summary', '', record.summary or '(none)', '']
        for heading, items, label in (('Decisions', record.decisions, lambda d: d.text),
                                      ('Action items', record.action_items,
                                       lambda a: f"{a.task}" + (f" (owner: {a.owner})" if a.owner else '') + (f" (due: {a.due})" if a.due else '')),
                                      ('Open questions', record.open_questions, lambda d: d.text)):
            if items:
                lines += [f'## {heading}', '']
                for item in items:
                    lines.append(f'- {label(item)}')
                    for e in item.evidence:
                        lines.append(f'  - [{_clock(e.start)}] {e.speaker}: "{e.quote}"')
                lines.append('')
    if turns:
        lines += ['## Transcript', '']
        lines += [f'**[{_clock(t.start)}] {t.speaker}:** {t.text}' for t in transcript.turns]
    return '\n'.join(lines) + '\n'


def to_search_records(meeting_id: str, title: str, transcript: Transcript, record: MeetingRecord | None = None,
                      window_turns: int = 12) -> list[dict]:
    """JSON records for a search index (one per stretch of the conversation, plus one for the minutes).
    The format is the one ``esearch index`` of the Enterprise Search project reads."""
    out = []
    if record:
        body = [record.summary] + [f'Decision: {d.text}' for d in record.decisions] + \
               [f"Action: {a.task}" + (f" (owner {a.owner})" if a.owner else '') for a in record.action_items]
        out.append({'id': f'{meeting_id}#minutes', 'title': f'{title}: minutes', 'source': 'meetings', 'text': '\n'.join(b for b in body if b)})
    for i in range(0, len(transcript.turns), window_turns):
        turns = transcript.turns[i:i + window_turns]
        out.append({'id': f'{meeting_id}#t{i}', 'title': f'{title} [{_clock(turns[0].start)}]', 'source': 'meetings',
                    'text': '\n'.join(f'{t.speaker}: {t.text}' for t in turns)})
    return out
