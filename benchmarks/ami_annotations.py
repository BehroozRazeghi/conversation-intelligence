# SPDX-License-Identifier: Apache-2.0
"""What the AMI reference annotations alone say about the task. No audio and no model is involved.

    python benchmarks/ami_annotations.py --annotations <ami_public_manual> --setup <AMI-diarization-setup> \
        --out results/ami_annotations.json

1. Overlap. How much of the speech in each meeting has two or more people talking, and the diarization error a
   perfect system that outputs one speaker at a time would still get, under three common scoring conventions.
2. Summary baselines. ROUGE against the human abstractive summary for summaries that need no model: the first
   150 words, 150 random words' worth of utterances, the extractive summarizer in this package, and an oracle
   built from the utterances that the human annotators linked to their summary.
3. Cue-phrase baselines. Precision and recall of the rule-based decision and action-item detectors against
   the utterances that annotators linked to the "decisions" and "actions" sections of the summary.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from conversation_intelligence import ami
from conversation_intelligence.evals import der as der_mod
from conversation_intelligence.evals.rouge import mean, rouge
from conversation_intelligence.evals.stats import bootstrap_ci
from conversation_intelligence.extract import extractive_summary, rule_flags
from conversation_intelligence.formats import read_rttm, read_uem
from conversation_intelligence.models import Segment

BUDGET = 150


def one_speaker_at_a_time(segments: list[Segment]) -> list[Segment]:
    """The best output of a system that never outputs overlap: at every instant with speech, the speaker who has
    held the floor longest. Exact boundaries, exact identities, only the second voice in overlaps is missing."""
    events = sorted({t for s in segments for t in (s.start, s.end)})
    ordered = sorted(segments, key=lambda s: s.start)
    out, active, k = [], [], 0
    for a, b in zip(events, events[1:]):
        while k < len(ordered) and ordered[k].start <= a:
            active.append(ordered[k])
            k += 1
        active = [s for s in active if s.end > a]
        if active:
            floor = min(active, key=lambda s: s.start)
            if out and out[-1].speaker == floor.speaker and out[-1].end == a:
                out[-1] = Segment(out[-1].start, b, floor.speaker)
            else:
                out.append(Segment(a, b, floor.speaker))
    return out


def truncate(text: str, words: int = BUDGET) -> str:
    return ' '.join(text.split()[:words])


def overlap_block(setup: Path) -> dict:
    out = {}
    for split in ('train', 'dev', 'test'):
        meetings = (setup / 'lists' / f'{split}.meetings.txt').read_text().split()
        rows = []
        for m in meetings:
            rttm = setup / 'only_words' / 'rttms' / split / f'{m}.rttm'
            if not rttm.exists():
                continue
            ref = read_rttm(rttm)
            uem_path = setup / 'uems' / split / f'{m}.uem'
            uem = read_uem(uem_path) if uem_path.exists() else None
            stats = der_mod.overlap_stats(ref, uem)
            hyp = one_speaker_at_a_time(ref)
            row = {'meeting': m, **stats}
            for label, collar, skip in (('strict', 0.0, False), ('collar_0.25', 0.25, False), ('collar_0.25_no_overlap', 0.25, True)):
                r = der_mod.der(ref, hyp, collar=collar, skip_overlap=skip, uem=uem)
                row[label] = {k: r[k] for k in ('missed', 'false_alarm', 'confusion', 'total')}
            rows.append(row)
        speech = sum(r['speech'] for r in rows)
        block = {'meetings': len(rows), 'hours': sum(r['duration'] for r in rows) / 3600, 'speech_hours': speech / 3600,
                 'overlap_share_of_speech': sum(r['overlap'] for r in rows) / speech,
                 'overlap_share_min': min(r['overlap_share_of_speech'] for r in rows),
                 'overlap_share_max': max(r['overlap_share_of_speech'] for r in rows),
                 'floor': {}, 'per_meeting': {r['meeting']: {'overlap_share_of_speech': r['overlap_share_of_speech'],
                                                             'single_speaker_der_floor': r['single_speaker_der_floor'],
                                                             'speakers': r['speakers']} for r in rows}}
        strict_total = sum(r['strict']['total'] for r in rows)
        for label in ('strict', 'collar_0.25', 'collar_0.25_no_overlap'):
            pooled = der_mod.pooled([r[label] for r in rows])
            lo, hi = bootstrap_ci([r[label] for r in rows], lambda xs: der_mod.pooled(xs)['der'])
            block['floor'][label] = {'der': pooled['der'], 'ci95': [lo, hi], 'scored_share_of_speaker_time': pooled['total'] / strict_total}
        out[split] = block
    return out


def summary_block(corpus: Path, meetings: list[str], seed: int = 0) -> dict:
    rng = random.Random(seed)
    rows: dict[str, list] = {'lead': [], 'random': [], 'extractive': [], 'oracle_linked': []}
    used, ref_words = [], []
    for name in meetings:
        m = ami.load_meeting(corpus, name)
        reference = ' '.join(m.summary.get('abstract', []))
        if not reference:
            continue
        used.append(name)
        ref_words.append(len(reference.split()))
        transcript = m.transcript()
        full = [u.text for u in m.utterances if len(u.text.split()) >= 8]
        rows['lead'].append(rouge(truncate(' '.join(u.text for u in m.utterances)), reference))
        picks = sorted(rng.sample(range(len(full)), min(len(full), 30)))
        rows['random'].append(rouge(truncate(' '.join(full[i] for i in picks)), reference))
        rows['extractive'].append(rouge(extractive_summary(transcript, max_words=BUDGET)[0], reference))
        linked = sorted(m.linked.get('abstract', ()))
        rows['oracle_linked'].append(rouge(truncate(' '.join(m.utterances[i].text for i in linked)), reference))
    out = {'meetings': len(used), 'budget_words': BUDGET, 'mean_reference_words': sum(ref_words) / max(1, len(ref_words)), 'systems': {}}
    for system, scores in rows.items():
        entry = mean(scores)
        for k in ('rouge1', 'rouge2', 'rougeL'):
            lo, hi = bootstrap_ci([s[k] for s in scores], lambda xs: sum(xs) / len(xs))
            entry[f'{k}_ci95'] = [lo, hi]
        out['systems'][system] = entry
    return out


def cue_block(corpus: Path, meetings: list[str]) -> dict:
    out = {}
    for kind, section in (('decision', 'decisions'), ('action', 'actions')):
        tp = fp = fn = total = used = 0
        for name in meetings:
            m = ami.load_meeting(corpus, name)
            gold = m.linked.get(section, set())
            if not gold:
                continue
            used += 1
            for i, u in enumerate(m.utterances):
                if len(u.text.split()) < 4:
                    continue
                total += 1
                predicted = rule_flags(u.text)[kind]
                tp += predicted and i in gold
                fp += predicted and i not in gold
                fn += (not predicted) and i in gold
        precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
        out[kind] = {'meetings': used, 'utterances': total, 'gold': tp + fn, 'predicted': tp + fp, 'base_rate': (tp + fn) / max(1, total),
                     'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / max(1e-9, precision + recall)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--setup', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('results/ami_annotations.json'))
    args = p.parse_args(argv)
    everything = ami.list_meetings(args.annotations)
    result = {'overlap': overlap_block(args.setup),
              'summaries': {'test': summary_block(args.annotations, ami.TEST_MEETINGS), 'all': summary_block(args.annotations, everything)},
              'cues': {'test': cue_block(args.annotations, ami.TEST_MEETINGS), 'all': cue_block(args.annotations, everything)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for split, b in result['overlap'].items():
        print(f"{split}: {b['meetings']} meetings, {b['speech_hours']:.1f} h speech, overlap {b['overlap_share_of_speech']:.1%} of speech "
              f"({b['overlap_share_min']:.1%}-{b['overlap_share_max']:.1%}); one-speaker floor: " +
              ', '.join(f"{k} {v['der']:.3f}" for k, v in b['floor'].items()))
    for scope, b in result['summaries'].items():
        print(f"summaries ({scope}, {b['meetings']} meetings): " + '; '.join(f"{k} R1 {v['rouge1']:.3f} R2 {v['rouge2']:.3f} RL {v['rougeL']:.3f}" for k, v in b['systems'].items()))
    for scope, b in result['cues'].items():
        print(f"cues ({scope}): " + '; '.join(f"{k}: P {v['precision']:.3f} R {v['recall']:.3f} F1 {v['f1']:.3f} (base rate {v['base_rate']:.3f}, {v['meetings']} meetings)" for k, v in b.items()))
    return 0


if __name__ == '__main__':
    sys.exit(main())
