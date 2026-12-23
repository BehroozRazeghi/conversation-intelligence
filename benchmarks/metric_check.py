# SPDX-License-Identifier: Apache-2.0
"""Check this package's WER, cpWER, DER and ROUGE against reference implementations on AMI test references.

    pip install jiwer meeteval pyannote.metrics rouge-score
    python benchmarks/metric_check.py --annotations <ami_public_manual> --setup <AMI-diarization-setup> --out results/metric_check.json

Hypotheses are made by corrupting the reference with a fixed seed (dropped, replaced and inserted words;
shifted, dropped and relabelled speaker segments), so the comparison needs no audio and no model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from conversation_intelligence import ami
from conversation_intelligence.evals.der import der
from conversation_intelligence.evals.wer import cpwer, wer
from conversation_intelligence.formats import read_rttm, read_uem
from conversation_intelligence.models import Segment
from conversation_intelligence.text import normalize


def corrupt_words(words: list[str], rng: random.Random, rate: float = 0.25) -> list[str]:
    vocab, out = sorted(set(words)), []
    for w in words:
        x = rng.random()
        if x < rate / 3:
            continue
        out.append(rng.choice(vocab) if x < 2 * rate / 3 else w)
        if rng.random() < rate / 3:
            out.append(rng.choice(vocab))
    return out


def corrupt_segments(segments: list[Segment], rng: random.Random) -> list[Segment]:
    speakers = sorted({s.speaker for s in segments})
    out = []
    for s in segments:
        x = rng.random()
        if x < 0.08:
            continue
        speaker = rng.choice(speakers) if x < 0.18 else s.speaker
        start, end = s.start + rng.gauss(0, 0.2), s.end + rng.gauss(0, 0.2)
        if end > start:
            out.append(Segment(max(0.0, start), end, 'hyp_' + speaker))
    merged: list[Segment] = []                 # one speaker cannot overlap itself: merge such segments
    for seg in sorted(out, key=lambda x: (x.speaker, x.start)):
        if merged and merged[-1].speaker == seg.speaker and seg.start <= merged[-1].end:
            merged[-1] = Segment(merged[-1].start, max(merged[-1].end, seg.end), seg.speaker)
        else:
            merged.append(seg)
    return sorted(merged, key=lambda x: (x.start, x.end))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--setup', type=Path, required=True)
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    import jiwer
    from meeteval.wer.wer.cp import cp_word_error_rate
    from pyannote.core import Annotation, Segment as PSegment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    rng = random.Random(20261222)
    speakers = ami.meeting_speakers(args.annotations)
    from rouge_score import rouge_scorer
    from conversation_intelligence.evals.rouge import rouge
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    rows, worst = [], {'wer': 0.0, 'cpwer': 0.0, 'der': 0.0, 'rouge': 0.0}
    for meeting in ami.TEST_MEETINGS:
        m = ami.load_meeting(args.annotations, meeting, speakers.get(meeting))
        ref = {s: [] for s in sorted({u.speaker for u in m.utterances})}
        for u in m.utterances:
            ref[u.speaker].extend(normalize(u.text))
        hyp = {f'h{i}': corrupt_words(words, rng) for i, words in enumerate(ref.values())}
        # move a slice of one speaker's words to another speaker, as a diarization error would
        names = list(hyp)
        moved, hyp[names[0]] = hyp[names[0]][:150], hyp[names[0]][150:]
        hyp[names[1]] = moved + hyp[names[1]]
        flat_ref = [w for words in ref.values() for w in words]
        flat_hyp = [w for words in hyp.values() for w in words]
        mine = wer(flat_ref, flat_hyp)
        theirs = jiwer.process_words(' '.join(flat_ref), ' '.join(flat_hyp))
        mine_cp = cpwer(ref, hyp)
        theirs_cp = cp_word_error_rate({k: ' '.join(v) for k, v in ref.items()}, {k: ' '.join(v) for k, v in hyp.items()})

        abstract = ' '.join(m.summary.get('abstract', []))
        if abstract:                                # candidate: the opening of the meeting; any text works for an implementation check
            candidate = ' '.join(u.text for u in m.utterances[:40])
            ours, theirs_rouge = rouge(candidate, abstract), scorer.score(abstract, candidate)
            worst['rouge'] = max(worst['rouge'], *(abs(ours[k] - theirs_rouge[k].fmeasure) for k in ours))
        segments = read_rttm(args.setup / 'only_words' / 'rttms' / 'test' / f'{meeting}.rttm')
        uem = read_uem(args.setup / 'uems' / 'test' / f'{meeting}.uem')
        hyp_segments = corrupt_segments(segments, rng)
        ref_ann, hyp_ann = Annotation(uri=meeting), Annotation(uri=meeting)
        for i, s in enumerate(segments):
            ref_ann[PSegment(s.start, s.end), i] = s.speaker
        for i, s in enumerate(hyp_segments):
            hyp_ann[PSegment(s.start, s.end), i] = s.speaker
        timeline = Timeline([PSegment(a, b) for a, b in uem], uri=meeting)
        der_rows = {}
        for collar, skip in ((0.0, False), (0.25, False), (0.25, True)):
            a = der(segments, hyp_segments, collar=collar, skip_overlap=skip, uem=uem)
            b = DiarizationErrorRate(collar=2 * collar, skip_overlap=skip)(ref_ann, hyp_ann, uem=timeline, detailed=True)
            der_rows[f'collar={collar},skip_overlap={skip}'] = {
                'this': a['der'], 'pyannote': b['diarization error rate'],
                'components_this': [a['missed'], a['false_alarm'], a['confusion'], a['total']],
                'components_pyannote': [b['missed detection'], b['false alarm'], b['confusion'], b['total']]}
            worst['der'] = max(worst['der'], abs(a['der'] - b['diarization error rate']))
        worst['wer'] = max(worst['wer'], abs(mine['wer'] - theirs.wer))
        worst['cpwer'] = max(worst['cpwer'], abs(mine_cp['cpwer'] - float(theirs_cp.error_rate)))
        rows.append({'meeting': meeting, 'ref_words': mine['ref_words'],
                     'wer': {'this': mine['wer'], 'jiwer': theirs.wer, 'errors_this': mine['errors'],
                             'errors_jiwer': theirs.substitutions + theirs.deletions + theirs.insertions},
                     'cpwer': {'this': mine_cp['cpwer'], 'meeteval': float(theirs_cp.error_rate), 'errors_this': mine_cp['errors'],
                               'errors_meeteval': int(theirs_cp.errors)},
                     'der': der_rows})
        print(f"{meeting}  WER {mine['wer']:.6f}/{theirs.wer:.6f}  cpWER {mine_cp['cpwer']:.6f}/{float(theirs_cp.error_rate):.6f}  "
              f"DER {der_rows['collar=0.0,skip_overlap=False']['this']:.6f}/{der_rows['collar=0.0,skip_overlap=False']['pyannote']:.6f}", flush=True)
    import importlib.metadata as md
    out = {'meetings': len(rows), 'max_abs_difference': worst,
           'versions': {name: md.version(name) for name in ('jiwer', 'meeteval', 'pyannote.metrics', 'rouge-score')}, 'rows': rows}
    print('max |difference|:', worst)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1))
    return 0 if max(worst.values()) < 1e-9 else 1


if __name__ == '__main__':
    sys.exit(main())
