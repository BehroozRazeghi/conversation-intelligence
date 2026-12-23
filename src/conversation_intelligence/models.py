# SPDX-License-Identifier: Apache-2.0
"""Data records passed between pipeline stages. Times are seconds from the start of the recording."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Segment:
    """A stretch of speech by one speaker (diarization output; no words)."""
    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None


@dataclass
class Turn:
    """Consecutive words of one speaker."""
    speaker: str
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    turns: list[Turn]
    duration: float = 0.0
    meta: dict = field(default_factory=dict)      # models used, timings, source file

    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for turn in self.turns:
            seen.setdefault(turn.speaker)
        return list(seen)

    def text(self) -> str:
        return '\n'.join(f'{t.speaker}: {t.text}' for t in self.turns)

    def segments(self) -> list[Segment]:
        return [Segment(t.start, t.end, t.speaker) for t in self.turns]

    def talk_time(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for t in self.turns:
            out[t.speaker] = out.get(t.speaker, 0.0) + (t.end - t.start)
        return out

    def rename_speakers(self, names: dict[str, str]) -> None:
        for t in self.turns:
            t.speaker = names.get(t.speaker, t.speaker)
            for w in t.words:
                if w.speaker is not None:
                    w.speaker = names.get(w.speaker, w.speaker)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'Transcript':
        turns = [Turn(t['speaker'], float(t['start']), float(t['end']), t['text'],
                      [Word(w['text'], float(w['start']), float(w['end']), w.get('speaker')) for w in t.get('words', [])])
                 for t in data['turns']]
        duration = float(data.get('duration') or (max((t.end for t in turns), default=0.0)))
        return cls(turns, duration, dict(data.get('meta', {})))


@dataclass
class Evidence:
    """A verbatim quote from one turn that supports an extracted item."""
    turn: int               # index into Transcript.turns
    quote: str
    speaker: str = ''
    start: float = 0.0


@dataclass
class Decision:
    text: str
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class ActionItem:
    task: str
    owner: str | None = None        # a speaker label from the transcript, or None when nobody was named
    due: str | None = None          # as said in the meeting ("Friday", "before the next meeting")
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class MeetingRecord:
    summary: str
    decisions: list[Decision] = field(default_factory=list)
    action_items: list[ActionItem] = field(default_factory=list)
    open_questions: list[Decision] = field(default_factory=list)   # raised but not resolved
    backend: str = 'rules'
    model: str = ''
    dropped: int = 0                # items the model returned whose evidence could not be verified
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'MeetingRecord':
        def ev(items):
            return [Evidence(e['turn'], e['quote'], e.get('speaker', ''), float(e.get('start', 0.0))) for e in items or []]
        return cls(summary=data.get('summary', ''),
                   decisions=[Decision(d['text'], ev(d.get('evidence'))) for d in data.get('decisions', [])],
                   action_items=[ActionItem(a['task'], a.get('owner'), a.get('due'), ev(a.get('evidence'))) for a in data.get('action_items', [])],
                   open_questions=[Decision(d['text'], ev(d.get('evidence'))) for d in data.get('open_questions', [])],
                   backend=data.get('backend', 'rules'), model=data.get('model', ''), dropped=int(data.get('dropped', 0)),
                   usage=dict(data.get('usage', {})))
