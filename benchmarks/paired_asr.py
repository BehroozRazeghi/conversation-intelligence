# SPDX-License-Identifier: Apache-2.0
"""Paired comparison of recognizers on the same AMI recordings, from an audio_bench result file.

    python benchmarks/paired_asr.py --annotations <ami_public_manual> --result results/ami_audio.json \
        --baseline local:parakeet-tdt-0.6b-v2 --out results/ami_asr_paired.json

Pooled WER differences with 95% paired bootstrap intervals (recordings resampled together for both systems),
so a difference can be judged against the variation between meetings. Reference word counts are recomputed
from the annotations exactly as the benchmark does, and checked against the total in the result file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from conversation_intelligence import ami
from conversation_intelligence.evals.stats import paired_bootstrap
from conversation_intelligence.text import normalize


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--result', type=Path, default=Path('results/ami_audio.json'))
    p.add_argument('--variant', default='headset')
    p.add_argument('--baseline', default='local:parakeet-tdt-0.6b-v2')
    p.add_argument('--out', type=Path, default=Path('results/ami_asr_paired.json'))
    args = p.parse_args(argv)
    block = json.loads(args.result.read_text())['variants'][args.variant]
    speakers = ami.meeting_speakers(args.annotations)
    ref = {}
    for m in block['recordings']:
        turns = sorted(ami.load_meeting(args.annotations, m, speakers.get(m)).transcript().turns, key=lambda t: t.start)
        ref[m] = sum(len(normalize(t.text)) for t in turns)
    if sum(ref.values()) != block['reference']['words']:
        raise SystemExit(f'reference word count {sum(ref.values())} differs from the result file ({block["reference"]["words"]})')

    def rows(spec):
        return [(ref[m], block['asr'][spec]['per_recording'][m] * ref[m]) for m in block['recordings']]

    def pooled(xs):
        return sum(e for _, e in xs) / sum(r for r, _ in xs)

    out = {'baseline': args.baseline, 'recordings': len(ref), 'comparisons': {}}
    for spec in block['asr']:
        if spec == args.baseline:
            continue
        diff = paired_bootstrap(rows(spec), rows(args.baseline), pooled)
        better = sum(block['asr'][spec]['per_recording'][m] < block['asr'][args.baseline]['per_recording'][m] for m in ref)
        out['comparisons'][spec] = {**diff, 'recordings_better_than_baseline': better}
        print(f"{spec} minus {args.baseline}: {100 * diff['difference']:+.1f} points "
              f"[{100 * diff['ci95'][0]:+.1f}, {100 * diff['ci95'][1]:+.1f}], better on {better} of {len(ref)} recordings")
    groups = {'EN2002 (unscripted)': [m for m in ref if m.startswith('EN')], 'scenario meetings': [m for m in ref if not m.startswith('EN')]}
    out['by_group'] = {g: {spec: sum(block['asr'][spec]['per_recording'][m] * ref[m] for m in ms) / sum(ref[m] for m in ms)
                           for spec in block['asr']} for g, ms in groups.items()}
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
