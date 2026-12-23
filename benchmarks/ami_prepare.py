# SPDX-License-Identifier: Apache-2.0
"""Download real AMI meeting audio and lay it out for ``benchmarks/audio_bench.py``.

Needs network access to the University of Edinburgh AMI mirror (about 30-60 MB per meeting, 16 kHz mono
headset mix), the AMI manual annotations, and the pyannote AMI diarization references:

    git clone --depth 1 https://github.com/pyannote/AMI-diarization-setup
    git clone --depth 1 https://github.com/ColingPaper2018/DialogueAct-Tagger      # mirrors the AMI manual annotations (NXT XML)

    python benchmarks/ami_prepare.py --annotations DialogueAct-Tagger/data/AMI/corpus --setup AMI-diarization-setup \
        --out data/ami --split test

Writes data/ami/<meeting>/headset.wav, headset.json (reference transcript), headset.rttm and headset.uem.
The AMI corpus is licensed CC BY 4.0; keep it out of the repository (data/ is git-ignored).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from conversation_intelligence import ami

URL = 'https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav'


def download(url: str, target: Path, attempts: int = 30, wait: float = 60.0) -> None:
    """The mirror often answers 503 when busy; retry with a pause instead of failing the whole run."""
    part = target.with_suffix('.part')
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response, open(part, 'wb') as out:
                shutil.copyfileobj(response, out)
            part.replace(target)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ConnectionError) as e:
            part.unlink(missing_ok=True)
            if attempt == attempts or (isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504)):
                raise
            print(f'  server not available ({e}); retry {attempt}/{attempts - 1} in {wait:.0f} s', flush=True)
            time.sleep(wait)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--setup', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('data/ami'))
    p.add_argument('--split', choices=['test', 'dev'], default='test')
    p.add_argument('--meetings', nargs='*', help='default: every meeting of the split')
    p.add_argument('--audio-dir', type=Path, help='use already downloaded <meeting>.Mix-Headset.wav files from this folder')
    args = p.parse_args(argv)
    meetings = args.meetings or (args.setup / 'lists' / f'{args.split}.meetings.txt').read_text().split()
    speakers = ami.meeting_speakers(args.annotations)
    for m in meetings:
        folder = args.out / m
        folder.mkdir(parents=True, exist_ok=True)
        wav = folder / 'headset.wav'
        if not wav.exists():
            local = args.audio_dir / f'{m}.Mix-Headset.wav' if args.audio_dir else None
            if local and local.exists():
                shutil.copyfile(local, wav)
            else:
                print(f'{m}: downloading audio ...', flush=True)
                download(URL.format(m=m), wav)
        meeting = ami.load_meeting(args.annotations, m, speakers.get(m))
        transcript = meeting.transcript()
        transcript.meta.update(meeting=m, source='AMI Meeting Corpus (CC BY 4.0), headset mix')
        (folder / 'headset.json').write_text(json.dumps(transcript.to_dict()))
        shutil.copyfile(args.setup / 'only_words' / 'rttms' / args.split / f'{m}.rttm', folder / 'headset.rttm')
        shutil.copyfile(args.setup / 'uems' / args.split / f'{m}.uem', folder / 'headset.uem')
        print(f'{m}: {len(transcript.turns)} reference turns, {len(transcript.speakers())} speakers', flush=True)
    print(f'\nNext: python benchmarks/audio_bench.py asr diar turns score --data {args.out} --runs runs/{args.out.name} --variants headset '
          f'--out results/{args.out.name}_audio.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
