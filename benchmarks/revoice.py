# SPDX-License-Identifier: Apache-2.0
"""Build the controlled "AMI re-voiced" audio set.

The AMI corpus audio cannot be redistributed with this repository and is a multi-gigabyte download, so the
audio benchmarks that run in CI-sized environments use a controlled stand-in: the real words, speakers and
turn start times of AMI test meetings, spoken by a neural text-to-speech model with one distinct voice per
participant. It is synthetic read speech, clean and close-talking, and results on it are NOT results on AMI.
What it gives is exact ground truth and one variable at a time: each meeting is rendered twice from the same
clips, once with the original turn start times (so speakers overlap as they did in the meeting) and once
serialized so that nobody overlaps.

    pip install "conversation-intelligence[speech,tts]"
    python benchmarks/revoice.py --annotations <ami_public_manual> --voice <en_US-libritts_r-medium.onnx> \
        --out data/revoiced --start-minute 5 --minutes 5

Writes, per meeting, overlap.wav / serial.wav (16 kHz mono) with matching .json references (speaker, start,
end, text per turn) and .rttm files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from conversation_intelligence import ami
from conversation_intelligence.formats import to_rttm
from conversation_intelligence.models import Transcript, Turn

RATE = 16000


def voice_ids(speakers: list[str], n_voices: int) -> dict[str, int]:
    """A stable, distinct TTS voice per participant."""
    out, used = {}, set()
    for name in sorted(speakers):
        k = int(hashlib.sha256(name.encode()).hexdigest(), 16) % n_voices
        while k in used:
            k = (k + 1) % n_voices
        used.add(k)
        out[name] = k
    return out


def trim(audio: np.ndarray, threshold: float = 0.01, pad: int = 400) -> np.ndarray:
    """Cut leading and trailing silence so the reference boundaries are tight."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if not len(loud):
        return audio[:0]
    return audio[max(0, loud[0] - pad):loud[-1] + pad]


def mix(clips: list[tuple[float, np.ndarray]]) -> np.ndarray:
    length = max((int(start * RATE) + len(a) for start, a in clips), default=0)
    out = np.zeros(length + RATE // 2, np.float32)
    for start, a in clips:
        i = int(start * RATE)
        out[i:i + len(a)] += a
    return np.clip(out, -1.0, 1.0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--voice', type=Path, required=True, help='multi-speaker Piper voice (.onnx with .onnx.json next to it)')
    p.add_argument('--out', type=Path, default=Path('data/revoiced'))
    p.add_argument('--start-minute', type=float, default=5.0, help='skip the first N minutes (meeting openings are sparse)')
    p.add_argument('--minutes', type=float, default=5.0, help='length of the window taken from each meeting')
    p.add_argument('--meetings', nargs='*', default=ami.TEST_MEETINGS)
    args = p.parse_args(argv)
    import soundfile as sf
    import soxr
    from piper_tts import PiperVoice, SynthesisConfig

    voice = PiperVoice.load(str(args.voice))
    n_voices = json.loads(Path(str(args.voice) + '.json').read_text()).get('num_speakers', 1)
    speakers = ami.meeting_speakers(args.annotations)
    began = time.time()
    for meeting in args.meetings:
        folder = args.out / meeting
        if (folder / 'serial.json').exists():
            continue
        m = ami.load_meeting(args.annotations, meeting, speakers.get(meeting))
        lo = args.start_minute * 60
        turns = [Turn(u.speaker, u.start - lo, u.end - lo, u.text) for u in m.utterances
                 if lo <= u.start < lo + args.minutes * 60 and any(c.isalpha() for c in u.text)]
        ids = voice_ids(sorted({u.speaker for u in turns}), n_voices)
        gain = {s: 0.55 + 0.35 * (int(hashlib.sha256(('g' + s).encode()).hexdigest(), 16) % 100) / 99 for s in ids}
        clips = []
        for u in turns:
            chunks = [c.audio_float_array for c in voice.synthesize(u.text, syn_config=SynthesisConfig(speaker_id=ids[u.speaker]))]
            audio = trim(np.concatenate(chunks).astype(np.float32)) if chunks else np.zeros(0, np.float32)
            if len(audio) < 0.1 * voice.config.sample_rate:
                continue
            audio = soxr.resample(audio, voice.config.sample_rate, RATE).astype(np.float32)
            clips.append((u, audio / max(1e-6, np.abs(audio).max()) * gain[u.speaker]))
        folder.mkdir(parents=True, exist_ok=True)
        for variant in ('overlap', 'serial'):
            placed, free_at, cursor, previous = [], {}, 0.0, None
            for u, audio in clips:
                if variant == 'overlap':                 # original start time; a speaker never overlaps themself
                    start = max(u.start, free_at.get(u.speaker, 0.0))
                else:                                    # one after another, keeping pauses of up to a second
                    gap = 0.25 if previous is None else min(1.0, max(0.25, u.start - previous.end))
                    start = cursor + gap
                end = start + len(audio) / RATE
                free_at[u.speaker], cursor, previous = end + 0.05, max(cursor, end), u
                placed.append((start, audio, Turn(u.speaker, round(start, 3), round(end, 3), u.text)))
            audio = mix([(s, a) for s, a, _ in placed])
            sf.write(folder / f'{variant}.wav', audio, RATE, subtype='PCM_16')
            reference = Transcript([t for _, _, t in placed], duration=len(audio) / RATE,
                                   meta={'meeting': meeting, 'variant': variant, 'window_start': lo, 'window_seconds': args.minutes * 60, 'voices': ids, 'synthetic': True,
                                         'source': 'AMI Meeting Corpus manual transcripts (CC BY 4.0), re-voiced with Piper TTS'})
            (folder / f'{variant}.json').write_text(json.dumps(reference.to_dict()))
            (folder / f'{variant}.rttm').write_text(to_rttm(reference.segments(), meeting))
        print(f'{meeting}: {len(clips)} turns, {len(ids)} voices, {time.time() - began:.0f} s elapsed', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
