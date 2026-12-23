# SPDX-License-Identifier: Apache-2.0
"""Reader for the AMI Meeting Corpus manual annotations (NXT XML, release 1.6.2 / 1.7).

Expects the folder that contains ``words/``, ``segments/``, ``abstractive/``, ``extractive/``,
``dialogueActs/`` and ``corpusResources/meetings.xml``. Only the layers used here are read:

    words          per-speaker word timings                      -> reference transcript
    segments       transcriber segments                          -> reference utterances
    abstractive    human summary: abstract, actions, decisions, problems
    extractive     summlink: which dialogue acts support which summary sentence
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from .models import Transcript, Turn, Word

NITE = '{http://nite.sourceforge.net/}'
_RANGE = re.compile(r'#id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?')
SECTIONS = ('abstract', 'actions', 'decisions', 'problems')
# The 16 test meetings of the standard "full-corpus-ASR" partition (also used by pyannote's AMI setup).
TEST_MEETINGS = [f'{g}{s}' for g in ('ES2004', 'IS1009', 'TS3003', 'EN2002') for s in 'abcd']

@dataclass
class AmiMeeting:
    meeting: str
    speakers: dict[str, dict]                  # agent letter -> {'id': global name, 'role': ...}
    words: list[Word]                          # all speakers, sorted by start; speaker = global name
    utterances: list[Turn]                     # transcriber segments with their words
    summary: dict[str, list[str]] = field(default_factory=dict)      # section -> sentences
    linked: dict[str, set[int]] = field(default_factory=dict)        # section -> utterance indices that support it

    def transcript(self) -> Transcript:
        return Transcript([Turn(u.speaker, u.start, u.end, u.text, list(u.words)) for u in self.utterances],
                          duration=max((w.end for w in self.words), default=0.0), meta={'source': 'ami', 'meeting': self.meeting})


def _local(tag: str) -> str:
    return tag.rsplit('}', 1)[-1]


def meeting_speakers(corpus: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for m in ET.parse(Path(corpus) / 'corpusResources' / 'meetings.xml').getroot().iter('meeting'):
        out[m.get('observation')] = {s.get('nxt_agent'): {'id': s.get('global_name'), 'role': s.get('role') or ''} for s in m.iter('speaker')}
    return out


def list_meetings(corpus: Path) -> list[str]:
    return sorted({p.name.split('.')[0] for p in (Path(corpus) / 'words').glob('*.words.xml')})


def _detokenize(tokens: list[tuple[str, bool]]) -> str:
    text = ''
    for token, punct in tokens:
        text += token if (punct or not text or token.startswith("'")) else ' ' + token
    return text


def load_meeting(corpus: Path, meeting: str, speakers: dict[str, dict] | None = None) -> AmiMeeting:
    corpus = Path(corpus)
    speakers = speakers or meeting_speakers(corpus).get(meeting, {})
    by_id: dict[str, tuple] = {}                 # word id -> (agent, position, Word or None, text, is_punct)
    order: dict[str, list[str]] = {}
    for path in sorted((corpus / 'words').glob(f'{meeting}.*.words.xml')):
        agent = path.name.split('.')[1]
        name = speakers.get(agent, {}).get('id', agent)
        ids = order.setdefault(agent, [])
        for el in ET.parse(path).getroot():
            wid = el.get(NITE + 'id')
            word = None
            if _local(el.tag) == 'w' and el.text and el.get('starttime') and el.get('endtime'):
                punct = el.get('punc') == 'true'
                if not punct:
                    word = Word(el.text.strip(), float(el.get('starttime')), float(el.get('endtime')), name)
                by_id[wid] = (agent, len(ids), word, el.text.strip(), punct)
            else:
                by_id[wid] = (agent, len(ids), None, '', False)
            ids.append(wid)

    def span(href: str) -> list[str]:
        m = _RANGE.search(href)
        if not m or m.group(1) not in by_id:
            return []
        agent, first, *_ = by_id[m.group(1)]
        last = by_id[m.group(2)][1] if m.group(2) and m.group(2) in by_id else first
        return order[agent][first:last + 1]

    utterances: list[Turn] = []
    word_to_utt: dict[str, int] = {}
    raw = []
    for path in sorted((corpus / 'segments').glob(f'{meeting}.*.segments.xml')):
        agent = path.name.split('.')[1]
        for seg in ET.parse(path).getroot().iter('segment'):
            ids = [i for child in seg.iter(NITE + 'child') for i in span(child.get('href'))]
            words = [by_id[i][2] for i in ids if by_id[i][2] is not None]
            if words:
                raw.append((words[0].start, agent, ids, words))
    for _, agent, ids, words in sorted(raw, key=lambda r: (r[0], r[1])):
        text = _detokenize([(by_id[i][3], by_id[i][4]) for i in ids if by_id[i][3]])
        for i in ids:
            word_to_utt[i] = len(utterances)
        utterances.append(Turn(words[0].speaker, words[0].start, max(w.end for w in words), text, words))

    summary: dict[str, list[str]] = {}
    sentence_section: dict[str, str] = {}
    path = corpus / 'abstractive' / f'{meeting}.abssumm.xml'
    if path.exists():
        for section in ET.parse(path).getroot():
            name = _local(section.tag)
            for s in section.iter('sentence'):
                if s.text and s.text.strip() and s.text.strip().rstrip('.').upper() not in ('NA', 'N/A', 'NONE'):
                    summary.setdefault(name, []).append(' '.join(s.text.split()))
                    sentence_section[s.get(NITE + 'id')] = name

    linked: dict[str, set[int]] = {}
    path = corpus / 'extractive' / f'{meeting}.summlink.xml'
    if path.exists() and sentence_section:
        acts: dict[str, list[str]] = {}
        for da_path in (corpus / 'dialogueActs').glob(f'{meeting}.*.dialog-act.xml'):
            for dact in ET.parse(da_path).getroot().iter('dact'):
                acts[dact.get(NITE + 'id')] = [i for child in dact.iter(NITE + 'child') for i in span(child.get('href'))]
        for link in ET.parse(path).getroot().iter('summlink'):
            pointers = {p.get('role'): p.get('href') for p in link.iter(NITE + 'pointer')}
            section = sentence_section.get((_RANGE.search(pointers.get('abstractive', '')) or [None, None])[1])
            act = (_RANGE.search(pointers.get('extractive', '')) or [None, None])[1]
            if section and act in acts:
                linked.setdefault(section, set()).update(word_to_utt[i] for i in acts[act] if i in word_to_utt)

    words = sorted((w for u in utterances for w in u.words), key=lambda w: (w.start, w.end))
    return AmiMeeting(meeting, speakers, words, utterances, summary, linked)
