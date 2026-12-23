# SPDX-License-Identifier: Apache-2.0
"""Audio benchmark: recognition, diarization and speaker attribution on a folder of recordings with references.

The data folder holds one sub-folder per recording with ``<variant>.wav``, ``<variant>.json`` (reference
transcript) and ``<variant>.rttm`` (reference speaker segments). ``benchmarks/revoice.py`` writes the controlled
re-voiced set in this layout (variants ``serial`` and ``overlap``); ``benchmarks/ami_prepare.py`` writes real AMI
audio (variant ``headset``).

Stages (each resumable; outputs are cached per recording under --runs):

    asr     --asr local:parakeet-tdt-0.6b-v2 local:whisper-base.en deepgram:nova-3
    diar    --diarizers local:titanet-small@0.5 local:wespeaker-resnet34@0.5 pyannote
    turns   transcribe each diarized turn on its own (the "turns" attribution strategy)
    score   compute WER, DER and cpWER from the cached outputs and write the result file

    python benchmarks/audio_bench.py asr diar turns score --data data/revoiced --runs runs/revoiced \
        --variants serial overlap --out results/audio_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from conversation_intelligence import attribute
from conversation_intelligence.evals import der as der_mod
from conversation_intelligence.evals import wer as wer_mod
from conversation_intelligence.evals.stats import bootstrap_ci, paired_bootstrap
from conversation_intelligence.formats import read_rttm, read_uem
from conversation_intelligence.models import Segment, Transcript, Turn, Word
from conversation_intelligence.text import normalize


def recordings(data: Path, variant: str) -> list[str]:
    return sorted(d.name for d in data.iterdir() if (d / f'{variant}.wav').exists())


def cached(path: Path, compute):
    if path.exists():
        return json.loads(path.read_text())
    value = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return value


def slug(spec: str) -> str:
    return spec.replace(':', '_').replace('/', '_').replace('@', '_t')


def make_asr(spec: str, threads: int):
    from conversation_intelligence.asr import make_asr as factory
    backend, _, model = spec.partition(':')
    return factory(backend, model or None, threads=threads)


def make_diarizer(spec: str, threads: int, speakers: int | None = None):
    from conversation_intelligence.diarize import make_diarizer as factory
    backend, _, rest = spec.partition(':')
    name, _, threshold = rest.partition('@')
    return factory(backend, embedding=name or None, model=name or None, threshold=float(threshold or 0.9), num_speakers=speakers, threads=threads)


def stage_asr(args) -> None:
    from conversation_intelligence.audio import load_audio
    for spec in args.asr:
        asr = None
        for variant in args.variants:
            for rec in recordings(args.data, variant):
                def run():
                    nonlocal asr
                    asr = asr or make_asr(spec, args.threads)
                    out = asr.transcribe(load_audio(args.data / rec / f'{variant}.wav'))
                    return {'words': [[w.text, w.start, w.end, w.speaker] for w in out.words], 'seconds': out.seconds,
                            'audio_seconds': out.audio_seconds, 'exact_times': out.exact_times}
                began = time.time()
                cached(args.runs / 'asr' / slug(spec) / variant / f'{rec}.json', run)
                if time.time() - began > 0.5:
                    print(f'asr {spec} {variant} {rec} {time.time() - began:.0f}s', flush=True)


def stage_diar(args) -> None:
    from conversation_intelligence.audio import load_audio
    for spec in args.diarizers:
        for oracle in ([False, True] if args.oracle_speakers else [False]):
            for variant in args.variants:
                diarizer = None
                for rec in recordings(args.data, variant):
                    n = len({s.speaker for s in read_rttm(args.data / rec / f'{variant}.rttm')}) if oracle else None

                    def run():
                        nonlocal diarizer
                        if diarizer is None or oracle:
                            diarizer = make_diarizer(spec, args.threads, n)
                        segments = diarizer.diarize(load_audio(args.data / rec / f'{variant}.wav'))
                        return {'segments': [[s.start, s.end, s.speaker] for s in segments], 'seconds': diarizer.seconds}
                    began = time.time()
                    cached(args.runs / 'diar' / (slug(spec) + ('_oracle-n' if oracle else '')) / variant / f'{rec}.json', run)
                    if time.time() - began > 0.5:
                        print(f'diar {spec} oracle_n={oracle} {variant} {rec} {time.time() - began:.0f}s', flush=True)


def load_segments(args, source: str, variant: str, rec: str) -> list[Segment]:
    if source == 'reference':
        return read_rttm(args.data / rec / f'{variant}.rttm')
    data = json.loads((args.runs / 'diar' / source / variant / f'{rec}.json').read_text())
    return [Segment(a, b, s) for a, b, s in data['segments']]


def stage_turns(args) -> None:
    from conversation_intelligence.audio import load_audio
    spec = args.asr[0]
    asr = None
    for source in ['reference'] + [slug(d) for d in args.diarizers[:1]]:
        for variant in args.variants:
            for rec in recordings(args.data, variant):
                def run():
                    nonlocal asr
                    asr = asr or make_asr(spec, args.threads)
                    began = time.perf_counter()
                    turns = attribute.by_turns(load_audio(args.data / rec / f'{variant}.wav'), load_segments(args, source, variant, rec), asr)
                    return {'turns': [[t.speaker, t.start, t.end, t.text] for t in turns], 'seconds': time.perf_counter() - began}
                began = time.time()
                cached(args.runs / 'turns' / slug(spec) / source / variant / f'{rec}.json', run)
                if time.time() - began > 0.5:
                    print(f'turns {spec} {source} {variant} {rec} {time.time() - began:.0f}s', flush=True)


def _pooled_wer(rows):
    return sum(r['errors'] for r in rows) / max(1, sum(r['ref_words'] for r in rows))


def _pooled_der(rows):
    return sum(r['missed'] + r['false_alarm'] + r['confusion'] for r in rows) / max(1e-9, sum(r['total'] for r in rows))


def _summary_wer(rows, key='wer'):
    lo, hi = bootstrap_ci(rows, _pooled_wer)
    out = {key: _pooled_wer(rows), 'ci95': [lo, hi], 'recordings': len(rows), 'ref_words': sum(r['ref_words'] for r in rows)}
    for k in ('substitutions', 'deletions', 'insertions'):
        if all(k in r for r in rows):
            out[k] = sum(r[k] for r in rows)
    return out


def by_speaker(turns: list[Turn]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for t in sorted(turns, key=lambda t: t.start):
        out.setdefault(t.speaker, []).extend(normalize(t.text))
    return {k: v for k, v in out.items() if v}


def stage_score(args) -> None:
    result = {'data': args.data.name, 'variants': {}, 'threads': args.threads}
    for variant in args.variants:
        recs = recordings(args.data, variant)
        refs = {r: Transcript.from_dict(json.loads((args.data / r / f'{variant}.json').read_text())) for r in recs}
        ref_segments = {r: read_rttm(args.data / r / f'{variant}.rttm') for r in recs}
        uems = {r: (read_uem(args.data / r / f'{variant}.uem') if (args.data / r / f'{variant}.uem').exists() else None) for r in recs}
        ref_words = {r: [w for t in sorted(refs[r].turns, key=lambda t: t.start) for w in normalize(t.text)] for r in recs}
        stats = [der_mod.overlap_stats(ref_segments[r], uems[r]) for r in recs]
        block = {'recordings': recs, 'audio_minutes': sum(refs[r].duration for r in recs) / 60,
                 'reference': {'words': sum(len(v) for v in ref_words.values()),
                               'speech_minutes': sum(s['speech'] for s in stats) / 60,
                               'overlap_share_of_speech': sum(s['overlap'] for s in stats) / max(1e-9, sum(s['speech'] for s in stats)),
                               'single_speaker_der_floor': sum(s['single_speaker_der_floor'] * s['speaker_time'] for s in stats)
                               / max(1e-9, sum(s['speaker_time'] for s in stats))},
                 'asr': {}, 'diarization': {}, 'attribution': {}}

        asr_words: dict[str, dict[str, list[Word]]] = {}
        for spec in args.asr:
            folder = args.runs / 'asr' / slug(spec) / variant
            if not all((folder / f'{r}.json').exists() for r in recs):
                continue
            rows, seconds, audio, hyp_words = [], 0.0, 0.0, 0
            asr_words[spec] = {}
            for r in recs:
                data = json.loads((folder / f'{r}.json').read_text())
                words = [Word(*w) for w in data['words']]
                asr_words[spec][r] = words
                hyp = [x for w in words for x in normalize(w.text)]
                rows.append(wer_mod.wer(ref_words[r], hyp))
                seconds, audio, hyp_words = seconds + data['seconds'], audio + data['audio_seconds'], hyp_words + len(hyp)
            block['asr'][spec] = {**_summary_wer(rows), 'rtf': seconds / audio, 'speed_x_realtime': audio / seconds,
                                  'words_per_second': hyp_words / seconds, 'per_recording': {r: row['wer'] for r, row in zip(recs, rows)}}

        diar_sources = sorted(p.name for p in (args.runs / 'diar').iterdir()) if (args.runs / 'diar').exists() else []
        for source in diar_sources:
            folder = args.runs / 'diar' / source / variant
            if not all((folder / f'{r}.json').exists() for r in recs):
                continue
            entry = {'seconds': 0.0}
            hyp = {}
            for r in recs:
                data = json.loads((folder / f'{r}.json').read_text())
                hyp[r] = [Segment(a, b, s) for a, b, s in data['segments']]
                entry['seconds'] += data['seconds']
            for label, collar, skip in (('strict', 0.0, False), ('collar_0.25', 0.25, False), ('collar_0.25_no_overlap', 0.25, True)):
                rows = [der_mod.der(ref_segments[r], hyp[r], collar=collar, skip_overlap=skip, uem=uems[r]) for r in recs]
                lo, hi = bootstrap_ci(rows, _pooled_der)
                total = sum(x['total'] for x in rows)
                entry[label] = {'der': _pooled_der(rows), 'ci95': [lo, hi], 'missed': sum(x['missed'] for x in rows) / total,
                                'false_alarm': sum(x['false_alarm'] for x in rows) / total, 'confusion': sum(x['confusion'] for x in rows) / total,
                                'per_recording': {r: x['der'] for r, x in zip(recs, rows)}}
            entry['rtf'] = entry.pop('seconds') / (block['audio_minutes'] * 60)
            entry['speakers_found_mean'] = sum(len({s.speaker for s in hyp[r]}) for r in recs) / len(recs)
            entry['speaker_count_error'] = sum(abs(len({s.speaker for s in hyp[r]}) - len({s.speaker for s in ref_segments[r]})) for r in recs) / len(recs)
            entry['speaker_count_exact'] = sum(len({s.speaker for s in hyp[r]}) == len({s.speaker for s in ref_segments[r]}) for r in recs) / len(recs)
            block['diarization'][source] = entry

        # speaker-attributed error for both strategies, with reference and with system diarization
        spec = args.asr[0]
        ref_by_speaker = {r: by_speaker(refs[r].turns) for r in recs}
        # every diarization run that covers all recordings (e.g. also the "_oracle-n" runs with the true speaker count)
        sources = ['reference'] + [d for d in diar_sources if all((args.runs / 'diar' / d / variant / f'{r}.json').exists() for r in recs)]
        attribution_rows: dict[str, list] = {}
        for source in sources:
            have_diar = source == 'reference' or all((args.runs / 'diar' / source / variant / f'{r}.json').exists() for r in recs)
            if spec in asr_words and have_diar:
                rows, plain = [], []
                for r in recs:
                    turns = attribute.by_words(asr_words[spec][r], load_segments(args, source, variant, r))
                    rows.append(wer_mod.cpwer(ref_by_speaker[r], by_speaker(turns)))
                    plain.append(wer_mod.wer(ref_words[r], [w for t in turns for w in normalize(t.text)], detail=False))
                attribution_rows[f'words|{source}'] = rows
                block['attribution'][f'words|{source}'] = {**_summary_wer(rows, 'cpwer'), 'wer': _pooled_wer(plain), 'asr': spec,
                                                            'per_recording': {r: row['cpwer'] for r, row in zip(recs, rows)}}
            folder = args.runs / 'turns' / slug(spec) / source / variant
            if all((folder / f'{r}.json').exists() for r in recs):
                rows, plain, seconds = [], [], 0.0
                for r in recs:
                    data = json.loads((folder / f'{r}.json').read_text())
                    turns = [Turn(s, a, b, text) for s, a, b, text in data['turns']]
                    seconds += data['seconds']
                    rows.append(wer_mod.cpwer(ref_by_speaker[r], by_speaker(turns)))
                    plain.append(wer_mod.wer(ref_words[r], [w for t in sorted(turns, key=lambda t: t.start) for w in normalize(t.text)], detail=False))
                attribution_rows[f'turns|{source}'] = rows
                block['attribution'][f'turns|{source}'] = {**_summary_wer(rows, 'cpwer'), 'wer': _pooled_wer(plain), 'asr': spec,
                                                            'rtf': seconds / (block['audio_minutes'] * 60),
                                                            'per_recording': {r: row['cpwer'] for r, row in zip(recs, rows)}}
        block['attribution_paired'] = {}                    # cpWER(turns) - cpWER(words), same recordings resampled together
        for source in sources:
            if f'words|{source}' in attribution_rows and f'turns|{source}' in attribution_rows:
                block['attribution_paired'][source] = paired_bootstrap(attribution_rows[f'turns|{source}'], attribution_rows[f'words|{source}'], _pooled_wer)
        result['variants'][variant] = block
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for variant, block in result['variants'].items():
        print(f"\n== {variant}: {len(block['recordings'])} recordings, {block['audio_minutes']:.0f} min, "
              f"overlap {block['reference']['overlap_share_of_speech']:.1%} of speech")
        for spec, e in block['asr'].items():
            print(f"  ASR  {spec:34s} WER {e['wer']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]  {e['speed_x_realtime']:.1f}x real time")
        for source, e in block['diarization'].items():
            print(f"  DIAR {source:34s} DER {e['strict']['der']:.3f} (collar 0.25: {e['collar_0.25']['der']:.3f})  rtf {e['rtf']:.3f}  exact speaker count {e['speaker_count_exact']:.0%}")
        for name, e in block['attribution'].items():
            print(f"  ATTR {name:34s} cpWER {e['cpwer']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]  WER {e['wer']:.3f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stages', nargs='+', choices=['asr', 'diar', 'turns', 'score'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--runs', type=Path, default=Path('runs/audio'))
    p.add_argument('--variants', nargs='+', default=['serial', 'overlap'])
    p.add_argument('--asr', nargs='+', default=['local:parakeet-tdt-0.6b-v2'], help='first one is used for speaker attribution')
    p.add_argument('--diarizers', nargs='+', default=['local:titanet-small@0.9'], help='the turns stage uses the first one')
    p.add_argument('--oracle-speakers', action='store_true', help='also run each diarizer with the true number of speakers')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('results/audio_benchmark.json'))
    args = p.parse_args(argv)
    for stage in args.stages:
        {'asr': stage_asr, 'diar': stage_diar, 'turns': stage_turns, 'score': stage_score}[stage](args)
    return 0


if __name__ == '__main__':
    sys.exit(main())
