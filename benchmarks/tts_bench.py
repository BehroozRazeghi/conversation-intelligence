# SPDX-License-Identifier: Apache-2.0
"""Speech synthesis: time to first audio, speed, and a round-trip intelligibility check.

Each text is synthesized sentence by sentence; the script measures the delay before the first audio block
and the total synthesis time, then transcribes the audio with the local recognizer and scores it against
the input text (round-trip WER: a cheap automatic check that the speech is intelligible and complete).

    python benchmarks/tts_bench.py --annotations <ami_public_manual> --out results/tts.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from conversation_intelligence import ami
from conversation_intelligence.audio import resample
from conversation_intelligence.evals.wer import wer
from conversation_intelligence.text import normalize
from conversation_intelligence.tts import make_tts, speak


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True, help='texts are the human summaries of the AMI test meetings')
    p.add_argument('--voices', nargs='+', default=['piper:piper-amy', 'piper:piper-libritts-r'])
    p.add_argument('--asr-model', default='parakeet-tdt-0.6b-v2')
    p.add_argument('--out', type=Path, default=Path('results/tts.json'))
    args = p.parse_args(argv)
    from conversation_intelligence.asr import LocalAsr
    texts = [' '.join(s) for s in (ami.load_meeting(args.annotations, m).summary.get('abstract', []) for m in ami.TEST_MEETINGS) if s]
    asr = LocalAsr(args.asr_model, threads=2)
    result = {'texts': len(texts), 'mean_words': statistics.mean(len(t.split()) for t in texts), 'asr': args.asr_model, 'voices': {}}
    for spec in args.voices:
        backend, _, voice = spec.partition(':')
        tts = make_tts(backend, voice or None)
        speak(tts, 'Warm up.')                                          # first call loads the model
        first, rtf, rows, audio = [], [], [], 0.0
        for text in texts:
            speech = speak(tts, text)
            first.append(speech.first_audio_seconds)
            rtf.append(speech.rtf)
            audio += speech.audio_seconds
            heard = asr.transcribe(resample(speech.samples, speech.rate)).text
            rows.append(wer(normalize(text), normalize(heard), detail=False))
        result['voices'][spec] = {'first_audio_p50': statistics.median(first), 'first_audio_max': max(first), 'rtf': statistics.mean(rtf),
                                  'audio_minutes': audio / 60, 'sample_rate': tts.rate,
                                  'round_trip_wer': sum(r['errors'] for r in rows) / sum(r['ref_words'] for r in rows)}
        e = result['voices'][spec]
        print(f"{spec:28s} first audio {e['first_audio_p50'] * 1000:.0f} ms (max {e['first_audio_max'] * 1000:.0f})  "
              f"{1 / e['rtf']:.1f}x real time  round-trip WER {e['round_trip_wer']:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
