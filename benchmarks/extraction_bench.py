# SPDX-License-Identifier: Apache-2.0
"""Record extraction on AMI manual transcripts, scored against the human abstractive summaries.

    python benchmarks/extraction_bench.py --annotations <ami_public_manual> --backend rules
    python benchmarks/extraction_bench.py --annotations <ami_public_manual> --backend anthropic --dry-run     # token and cost estimate
    python benchmarks/extraction_bench.py --annotations <ami_public_manual> --backend anthropic --judge --calibrate

For each test meeting that has a human summary (12 of 16) the script extracts a record from the manual
transcript and reports ROUGE of the summary against the human abstract. With --judge a language model also
scores faithfulness and coverage against the transcript and matches the extracted decisions and action items
to the ones the annotators wrote. With --calibrate the judge is first run on summaries of known quality.
Model outputs are cached per meeting under --runs (git-ignored); the result file holds aggregates only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from conversation_intelligence import ami
from conversation_intelligence.evals import judge as judge_mod
from conversation_intelligence.evals.rouge import mean, rouge
from conversation_intelligence.extract import extract, render
from conversation_intelligence.llm import PRICES, make_client
from conversation_intelligence.models import MeetingRecord


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--backend', choices=['rules', 'anthropic', 'openai'], default='rules')
    p.add_argument('--model')
    p.add_argument('--base-url')
    p.add_argument('--judge', action='store_true', help='score with an LLM judge (same backend and model unless --judge-model is given)')
    p.add_argument('--judge-model')
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--meetings', nargs='*', default=ami.TEST_MEETINGS)
    p.add_argument('--runs', type=Path, default=Path('runs/extraction'))
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)

    meetings = []
    for name in args.meetings:
        m = ami.load_meeting(args.annotations, name)
        if m.summary.get('abstract'):
            meetings.append(m)
    texts = {m.meeting: render(m.transcript()) for m in meetings}
    if args.dry_run:
        tokens = sum(len(t) for t in texts.values()) / 4
        calls = 1.3 + (2.0 if args.judge else 0) + (4.0 if args.calibrate else 0)        # extraction + repair share, judge, calibration variants
        price = PRICES.get(args.model or 'claude-haiku-5-5', (None, None))[0]
        print(f'{len(meetings)} meetings, about {tokens / 1000:.0f}k transcript tokens; about {tokens * calls / 1e6:.2f}M input tokens in total'
              + (f', roughly ${tokens * calls / 1e6 * price:.2f} of input at ${price}/MTok' if price else ''))
        return 0

    client = None if args.backend == 'rules' else make_client(args.backend, args.model, args.base_url)
    judge_client = make_client(args.backend if args.backend != 'rules' else 'auto', args.judge_model or args.model, args.base_url) if (args.judge or args.calibrate) else None
    label = args.backend if args.backend == 'rules' else f'{args.backend}-{getattr(client, "model", "")}'.replace('/', '_')
    rows, began = [], time.time()
    for m in meetings:
        cache = args.runs / label / f'{m.meeting}.json'
        transcript = m.transcript()
        if cache.exists():
            data = json.loads(cache.read_text())
        else:
            t0 = time.perf_counter()
            record = extract(transcript, args.backend, client=client)
            data = {'record': record.to_dict(), 'seconds': time.perf_counter() - t0}
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data))
        record = MeetingRecord.from_dict(data['record'])
        row = {'meeting': m.meeting, **rouge(record.summary, ' '.join(m.summary['abstract'])), 'seconds': data['seconds'],
               'decisions': len(record.decisions), 'action_items': len(record.action_items), 'open_questions': len(record.open_questions),
               'dropped': record.dropped, 'calls': record.usage.get('calls', 0), 'input_tokens': record.usage.get('input_tokens', 0),
               'output_tokens': record.usage.get('output_tokens', 0), 'summary_words': len(record.summary.split()),
               'owners_named': sum(a.owner is not None for a in record.action_items), 'due_named': sum(a.due is not None for a in record.action_items)}
        if args.judge and judge_client is not None:
            judge_name = getattr(judge_client, 'model', 'judge').replace('/', '_')
            jcache = args.runs / label / f'{m.meeting}.judge-{judge_name}.json'      # one cache per judge model
            if jcache.exists():
                verdict = json.loads(jcache.read_text())
            else:
                verdict = {'summary': judge_mod.judge_summary(judge_client, texts[m.meeting], record.summary),
                           'actions': judge_mod.match_items(judge_client, [a.task for a in record.action_items], m.summary.get('actions', [])),
                           'decisions': judge_mod.match_items(judge_client, [d.text for d in record.decisions], m.summary.get('decisions', []))}
                jcache.write_text(json.dumps(verdict))
            row.update(faithfulness=verdict['summary']['faithfulness'], coverage=verdict['summary']['coverage'],
                       unsupported_claims=len(verdict['summary']['unsupported_claims']), actions=verdict['actions'], decisions_match=verdict['decisions'])
        rows.append(row)
        print(f"{m.meeting}: R1 {row['rouge1']:.3f} RL {row['rougeL']:.3f}  items {row['decisions']}/{row['action_items']}/{row['open_questions']}  "
              f"dropped {row['dropped']}" + (f"  faithfulness {row['faithfulness']} coverage {row['coverage']}" if 'faithfulness' in row else ''), flush=True)

    def avg(key):
        return sum(r[key] for r in rows) / len(rows)

    def micro(key, part):
        matched = sum(r[key]['matched'] if part == 'precision' else round((r[key]['recall'] or 0) * r[key]['reference']) for r in rows)
        total = sum(r[key]['predicted' if part == 'precision' else 'reference'] for r in rows)
        return matched / total if total else None

    kept = sum(r['decisions'] + r['action_items'] + r['open_questions'] for r in rows)
    out = {'backend': args.backend, 'model': getattr(client, 'model', None), 'meetings': len(rows), **mean([{k: r[k] for k in ('rouge1', 'rouge2', 'rougeL')} for r in rows]),
           'summary_words': avg('summary_words'), 'items_per_meeting': {k: avg(k) for k in ('decisions', 'action_items', 'open_questions')},
           'items_kept': kept, 'items_dropped_unverifiable': sum(r['dropped'] for r in rows),
           'action_items_with_owner': sum(r['owners_named'] for r in rows) / max(1, sum(r['action_items'] for r in rows)),
           'action_items_with_due': sum(r['due_named'] for r in rows) / max(1, sum(r['action_items'] for r in rows)),
           'seconds_per_meeting': avg('seconds'), 'input_tokens': sum(r['input_tokens'] for r in rows), 'output_tokens': sum(r['output_tokens'] for r in rows),
           'per_meeting': {r['meeting']: {k: r[k] for k in ('rouge1', 'rouge2', 'rougeL') + (('faithfulness', 'coverage') if 'faithfulness' in r else ())} for r in rows}}
    if rows and 'faithfulness' in rows[0]:
        out['judge'] = {'model': getattr(judge_client, 'model', None), 'faithfulness': avg('faithfulness'), 'coverage': avg('coverage'),
                        'summaries_with_unsupported_claims': sum(r['unsupported_claims'] > 0 for r in rows) / len(rows),
                        'action_items': {'precision': micro('actions', 'precision'), 'recall': micro('actions', 'recall')},
                        'decisions': {'precision': micro('decisions_match', 'precision'), 'recall': micro('decisions_match', 'recall')}}
    if args.calibrate and judge_client is not None:
        cases = judge_mod.calibration_cases([{'id': m.meeting, 'transcript': texts[m.meeting], 'summary': m.summary['abstract']} for m in meetings])
        out['calibration'] = judge_mod.calibrate(judge_client, cases)
        for check, value in out['calibration']['checks'].items():
            print(f"calibration  {check:38s} correct {value['correct']:.0%}  ties {value['ties']:.0%}")
    path = args.out or Path('results') / f'extraction_{args.backend}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"\n{label}: {len(rows)} meetings  ROUGE-1 {out['rouge1']:.3f}  ROUGE-2 {out['rouge2']:.3f}  ROUGE-L {out['rougeL']:.3f}  "
          f"{out['items_kept']} items kept, {out['items_dropped_unverifiable']} dropped  ({time.time() - began:.0f} s)  -> {path}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
