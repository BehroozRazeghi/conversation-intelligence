# SPDX-License-Identifier: Apache-2.0
"""Batch versus real time: latency and accuracy of live transcription designs on single utterances.

Utterances are cut from the non-overlapping ("serial") recordings of the benchmark set, padded with silence,
and replayed block by block as a live stream (``conversation_intelligence.streaming.simulate``). For each
design the script reports when the first word would appear after speech starts, when the final text would
appear after speech ends, word error rate of the final text, and compute time relative to audio time.

    python benchmarks/streaming_bench.py --data data/revoiced --out results/streaming.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np

from conversation_intelligence.audio import RATE, load_audio
from conversation_intelligence.evals.stats import bootstrap_ci
from conversation_intelligence.evals.wer import wer
from conversation_intelligence.models import Transcript
from conversation_intelligence.streaming import ChunkedTranscriber, StreamingTranscriber, latency, simulate
from conversation_intelligence.text import normalize

LEAD, TAIL = 0.5, 2.0


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--variant', default='serial')
    p.add_argument('--per-recording', type=int, default=10)
    p.add_argument('--designs', nargs='+', default=['streaming:zipformer-en-streaming', 'chunked:parakeet-tdt-0.6b-v2', 'chunked:moonshine-base'])
    p.add_argument('--chunk-ms', type=int, default=100)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', type=Path, default=Path('results/streaming.json'))
    args = p.parse_args(argv)

    rng, clips = random.Random(0), []
    for folder in sorted(d for d in args.data.iterdir() if (d / f'{args.variant}.wav').exists()):
        ref = Transcript.from_dict(json.loads((folder / f'{args.variant}.json').read_text()))
        audio = load_audio(folder / f'{args.variant}.wav')
        turns = [t for t in ref.turns if 2.0 <= t.end - t.start <= 12.0 and len(normalize(t.text)) >= 4]
        for t in rng.sample(turns, min(args.per_recording, len(turns))):
            clip = audio[int(t.start * RATE):int(t.end * RATE)]
            padded = np.concatenate([np.zeros(int(LEAD * RATE), np.float32), clip, np.zeros(int(TAIL * RATE), np.float32)])
            clips.append((padded, LEAD, LEAD + len(clip) / RATE, normalize(t.text)))
    print(f'{len(clips)} utterances, {sum(len(c[0]) for c in clips) / RATE / 60:.1f} min including padding', flush=True)

    result = {'utterances': len(clips), 'chunk_ms': args.chunk_ms, 'lead_silence': LEAD, 'tail_silence': TAIL, 'threads': args.threads,
              'mean_utterance_seconds': statistics.mean(c[2] - c[1] for c in clips), 'designs': {}}
    for spec in args.designs:
        design, _, model = spec.partition(':')
        transcriber = (StreamingTranscriber(model, args.threads) if design == 'streaming'
                       else ChunkedTranscriber(model=model, threads=args.threads))
        rows, first, final, compute, audio_s, words, silent = [], [], [], 0.0, 0.0, 0, 0
        for samples, start, end, ref_words in clips:
            run = simulate(transcriber, samples, args.chunk_ms / 1000)
            lat = latency(run, start, end)
            hyp = normalize(run['text'])
            rows.append(wer(ref_words, hyp, detail=False))
            compute, audio_s, words = compute + run['compute_seconds'], audio_s + run['audio_seconds'], words + len(hyp)
            if lat['first_word'] is None:
                silent += 1
            else:
                first.append(lat['first_word'])
                final.append(lat['final'])
        pooled = lambda xs: sum(x['errors'] for x in xs) / max(1, sum(x['ref_words'] for x in xs))      # noqa: E731
        lo, hi = bootstrap_ci(rows, pooled)
        result['designs'][spec] = {
            'first_word_p50': statistics.median(first), 'first_word_p90': percentile(first, 0.9),
            'final_p50': statistics.median(final), 'final_p90': percentile(final, 0.9),
            'wer': pooled(rows), 'wer_ci95': [lo, hi], 'rtf': compute / audio_s, 'words_per_compute_second': words / compute,
            'no_output': silent}
        e = result['designs'][spec]
        print(f"{spec:36s} first word {e['first_word_p50']:.2f}s (p90 {e['first_word_p90']:.2f})  final {e['final_p50']:.2f}s after speech end "
              f"(p90 {e['final_p90']:.2f})  WER {e['wer']:.3f}  rtf {e['rtf']:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
