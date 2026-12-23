# SPDX-License-Identifier: Apache-2.0
"""Command line interface: ``convo <command>``. Run ``convo <command> -h`` for the options of each command."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__, formats
from .models import MeetingRecord, Transcript

AUDIO = {'.wav', '.flac', '.ogg', '.mp3', '.m4a', '.mp4', '.webm', '.opus', '.aac'}


def _options(args):
    from .pipeline import Options
    return Options(asr=args.asr, asr_model=args.asr_model, diarizer=args.diarizer, embedding=getattr(args, 'embedding', None),
                   speakers=args.speakers, threshold=args.threshold, mode=args.mode, extract=getattr(args, 'extract', 'none'),
                   llm_model=getattr(args, 'llm_model', None), llm_base_url=getattr(args, 'llm_base_url', None),
                   redact=getattr(args, 'redact', False), threads=args.threads)


def _add_speech_options(p) -> None:
    p.add_argument('--asr', choices=['local', 'deepgram', 'openai'], default=os.environ.get('CONVO_ASR', 'local'))
    p.add_argument('--asr-model', help='model name (see `convo models`), or the provider model for hosted backends')
    p.add_argument('--diarizer', choices=['local', 'pyannote', 'channels', 'asr', 'none'], default=os.environ.get('CONVO_DIARIZER', 'local'),
                   help='channels = one speaker per audio channel; asr = speaker labels from the ASR service (Deepgram)')
    p.add_argument('--embedding', help='speaker-embedding model of the local diarizer')
    p.add_argument('--speakers', type=int, help='number of speakers if known (default: estimate)')
    p.add_argument('--threshold', type=float, default=0.9, help='clustering threshold when the speaker count is estimated (default: 0.9, chosen on AMI development meetings); higher = fewer speakers')
    p.add_argument('--mode', choices=['words', 'turns'], default='words', help='speaker attribution strategy')
    p.add_argument('--threads', type=int)


def _add_extract_options(p) -> None:
    p.add_argument('--extract', choices=['auto', 'rules', 'anthropic', 'openai', 'none'], default=os.environ.get('CONVO_EXTRACT', 'auto'),
                   help='auto = a language model if credentials are configured, otherwise rules')
    p.add_argument('--llm-model')
    p.add_argument('--llm-base-url', default=os.environ.get('CONVO_LLM_BASE_URL'), help='OpenAI-compatible server, e.g. http://localhost:11434/v1')
    p.add_argument('--redact', action='store_true', help='mask e-mail addresses, phone and card numbers before extraction')


def _render(transcript: Transcript, record: MeetingRecord | None, fmt: str, title: str) -> str:
    if fmt == 'json':
        return json.dumps({'transcript': transcript.to_dict(), 'record': record.to_dict() if record else None}, indent=1)
    if fmt in ('srt', 'vtt'):
        return formats.to_srt(transcript, vtt=fmt == 'vtt')
    if fmt == 'rttm':
        return formats.to_rttm(transcript.segments(), title)
    if fmt == 'txt':
        return '\n'.join(f'{t.speaker}: {t.text}' for t in transcript.turns) + '\n'
    if fmt == 'search':
        return '\n'.join(json.dumps(r) for r in formats.to_search_records(title, title, transcript, record)) + '\n'
    return formats.to_markdown(transcript, record, title)


def _emit(text: str, out: str | None) -> None:
    if out:
        Path(out).write_text(text, encoding='utf-8')
        print(f'wrote {out}', file=sys.stderr)
    else:
        sys.stdout.write(text if text.endswith('\n') else text + '\n')


def _timing_line(timings: dict) -> str:
    audio = timings.get('audio_seconds', 0.0)
    spent = sum(timings.get(k, 0.0) for k in ('load', 'diarization', 'asr', 'extraction'))
    parts = [f'{k} {timings[k]:.1f}s' for k in ('diarization', 'asr', 'extraction') if k in timings]
    speed = f', {audio / spent:.1f}x real time' if spent and audio else ''
    return f'{audio / 60:.1f} min of audio; ' + ', '.join(parts) + speed


def _speaker_note(args, transcript: Transcript) -> None:
    """The estimated speaker count is the least reliable number in the output; say it, and how to fix it."""
    if args.diarizer in ('local', 'pyannote') and not args.speakers:
        n = len(transcript.speakers())
        print(f'{n} speaker{"s" if n != 1 else ""} found (estimated; pass --speakers N if you know the number)', file=sys.stderr)


def cmd_transcribe(args) -> int:
    from . import pipeline
    result = pipeline.transcribe(args.audio, _options(args))
    print(_timing_line(result.timings), file=sys.stderr)
    _speaker_note(args, result.transcript)
    _emit(_render(result.transcript, None, args.format, Path(args.audio).stem), args.out)
    return 0


def cmd_process(args) -> int:
    from . import pipeline
    path, options = Path(args.input), _options(args)
    title = args.title or path.stem
    if path.suffix.lower() in AUDIO:
        result = pipeline.process(path, options)
        transcript, record = result.transcript, result.record
        print(_timing_line(result.timings), file=sys.stderr)
        _speaker_note(args, transcript)
    else:
        transcript = formats.load_transcript(path)
        record, _ = pipeline.analyze(transcript, options)
    if record is not None and record.dropped:
        print(f'{record.dropped} extracted item(s) dropped: no verifiable quote', file=sys.stderr)
    if args.out_dir:
        folder = Path(args.out_dir)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'transcript.json').write_text(json.dumps(transcript.to_dict()))
        (folder / 'transcript.srt').write_text(formats.to_srt(transcript))
        (folder / 'minutes.md').write_text(formats.to_markdown(transcript, record, title))
        if record is not None:
            (folder / 'record.json').write_text(json.dumps(record.to_dict(), indent=1))
        print(f'wrote {folder}/ (transcript.json, transcript.srt, minutes.md, record.json)', file=sys.stderr)
    else:
        _emit(_render(transcript, record, args.format, title), None)
    return 0


def cmd_extract(args) -> int:
    from . import pipeline
    transcript = formats.load_transcript(Path(args.transcript))
    record, info = pipeline.analyze(transcript, pipeline.Options(extract=args.extract, llm_model=args.llm_model,
                                                                 llm_base_url=args.llm_base_url, redact=args.redact))
    if info.get('redacted'):
        print('redacted: ' + ', '.join(f'{v} {k.lower()}' for k, v in info['redacted'].items()), file=sys.stderr)
    text = json.dumps(record.to_dict(), indent=1) if args.format == 'json' else formats.to_markdown(transcript, record, Path(args.transcript).stem, turns=False)
    _emit(text, args.out)
    return 0


def cmd_speak(args) -> int:
    from . import tts
    from .audio import save_wav
    if args.text:
        text = args.text
    else:
        data = json.loads(Path(args.record).read_text())
        text = tts.briefing(MeetingRecord.from_dict(data.get('record') or data))
    voice = tts.make_tts(args.backend, args.voice, speaker=args.speaker, speed=args.speed)
    speech = tts.speak(voice, text)
    save_wav(args.out, speech.samples, speech.rate)
    print(f'wrote {args.out}: {speech.audio_seconds:.1f} s of audio, first audio after {speech.first_audio_seconds * 1000:.0f} ms, '
          f'{1 / speech.rtf if speech.rtf else 0:.1f}x real time ({voice.name})')
    return 0


def cmd_stream(args) -> int:
    from .audio import load_audio
    from .streaming import ChunkedTranscriber, StreamingTranscriber, simulate
    samples = load_audio(args.audio)
    transcriber = ChunkedTranscriber(model=args.model, threads=args.threads) if args.design == 'chunked' else StreamingTranscriber(args.model, args.threads)
    run = simulate(transcriber, samples, args.chunk_ms / 1000)
    for e in run['events']:
        if e['type'] == 'final' or args.partials:
            print(f"{e['shown']:7.2f}s  {e['type']:7s} [{e['start']:.1f}-{e['end']:.1f}]  {e['text']}")
    first = min((e['shown'] for e in run['events']), default=0.0)
    print(f"\n{transcriber.name}: first text at {first:.2f} s, compute {run['compute_seconds']:.1f} s for {run['audio_seconds']:.1f} s of audio "
          f"({run['audio_seconds'] / max(run['compute_seconds'], 1e-9):.1f}x real time)", file=sys.stderr)
    return 0


def cmd_models(args) -> int:
    from . import registry
    if args.action == 'download':
        for name in args.names or list(registry.DEFAULTS.values()):
            if registry.is_installed(name):
                print(f'{name}: already installed')
                continue
            print(f'{name}: downloading ({registry.CATALOG[name]["size_mb"]} MB) ...', flush=True)
            registry.download(name)
            print(f'{name}: done')
        return 0
    print(f'model folder: {registry.models_dir()}\n')
    print(f'{"name":28s} {"kind":13s} {"MB":>5s}  {"installed":9s}  note')
    defaults = set(registry.DEFAULTS.values())
    for name, entry in registry.CATALOG.items():
        mark = 'yes' if registry.is_installed(name) else '-'
        print(f'{name:28s} {entry["kind"]:13s} {entry["size_mb"]:5d}  {mark:9s}  {entry["note"]}{" (default)" if name in defaults else ""}')
    return 0


def cmd_eval(args) -> int:
    from .evals import der as der_mod
    from .evals import wer as wer_mod
    from .text import normalize
    if args.metric == 'der':
        uem = formats.read_uem(Path(args.uem)) if args.uem else None
        r = der_mod.der(formats.read_rttm(Path(args.reference)), formats.read_rttm(Path(args.hypothesis)), collar=args.collar,
                        skip_overlap=args.skip_overlap, uem=uem)
        print(f"DER {r['der']:.4f}  (missed {r['missed'] / r['total']:.4f}, false alarm {r['false_alarm'] / r['total']:.4f}, "
              f"confusion {r['confusion'] / r['total']:.4f}; {r['total']:.1f} s of reference speech)")
        return 0
    ref, hyp = formats.load_transcript(Path(args.reference)), formats.load_transcript(Path(args.hypothesis))
    if args.metric == 'wer':
        r = wer_mod.wer(normalize(ref.text()), normalize(hyp.text()))
        print(f"WER {r['wer']:.4f}  ({r['substitutions']} substitutions, {r['deletions']} deletions, {r['insertions']} insertions; {r['ref_words']} reference words)")
    else:
        def per_speaker(t: Transcript) -> dict:
            out: dict = {}
            for turn in sorted(t.turns, key=lambda x: x.start):
                out.setdefault(turn.speaker, []).extend(normalize(turn.text))
            return out
        r = wer_mod.cpwer(per_speaker(ref), per_speaker(hyp))
        print(f"cpWER {r['cpwer']:.4f}  ({r['errors']} errors, {r['ref_words']} reference words; speakers {r['hyp_speakers']} found / {r['ref_speakers']} true)")
        print('speaker mapping: ' + ', '.join(f'{h} -> {t}' for h, t in r['mapping'].items()))
    return 0


def cmd_export(args) -> int:
    transcript = formats.load_transcript(Path(args.transcript))
    record = None
    if args.record:
        data = json.loads(Path(args.record).read_text())
        record = MeetingRecord.from_dict(data.get('record') or data)
    _emit(_render(transcript, record, args.format, args.title or Path(args.transcript).stem), args.out)
    return 0


def cmd_private_stats(args) -> int:
    from .privacy import private_topic_counts
    topics = json.loads(Path(args.topics).read_text())
    meetings = [formats.load_transcript(p) for p in sorted(Path(args.folder).rglob('transcript.json'))]
    print(json.dumps(private_topic_counts(meetings, topics, args.epsilon, args.max_topics), indent=1))
    return 0


def cmd_serve(args) -> int:
    try:
        import uvicorn
    except ImportError:
        print('The server needs the api extra: pip install "conversation-intelligence[api]"', file=sys.stderr)
        return 1
    os.environ.setdefault('CONVO_DATA', args.data)
    if args.host not in ('127.0.0.1', 'localhost', '::1') and not os.environ.get('CONVO_API_KEY'):
        print('warning: listening on a non-local address without CONVO_API_KEY; anyone who can reach this port can read and upload meetings',
              file=sys.stderr)
    uvicorn.run('conversation_intelligence.api:app_from_env', factory=True, host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='convo', description='Meeting and call audio to speaker-attributed transcripts and structured records.')
    parser.add_argument('--version', action='version', version=__version__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('process', help='audio or transcript -> transcript, summary, decisions, action items')
    p.add_argument('input', help='audio file, or a transcript (.json, .srt, .vtt, .txt with "Speaker: text" lines)')
    p.add_argument('-o', '--out-dir', help='write transcript.json, transcript.srt, minutes.md and record.json here')
    p.add_argument('--format', choices=['md', 'json', 'srt', 'vtt', 'txt'], default='md')
    p.add_argument('--title')
    _add_speech_options(p)
    _add_extract_options(p)
    p.set_defaults(func=cmd_process)

    p = sub.add_parser('transcribe', help='audio -> speaker-attributed transcript')
    p.add_argument('audio')
    p.add_argument('-o', '--out')
    p.add_argument('--format', choices=['json', 'srt', 'vtt', 'txt', 'md', 'rttm'], default='txt')
    _add_speech_options(p)
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser('extract', help='transcript -> structured record')
    p.add_argument('transcript')
    p.add_argument('-o', '--out')
    p.add_argument('--format', choices=['md', 'json'], default='md')
    _add_extract_options(p)
    p.set_defaults(func=cmd_extract)

    p = sub.add_parser('stream', help='replay a recording as a live stream and show when each piece of text would appear')
    p.add_argument('audio')
    p.add_argument('--design', choices=['streaming', 'chunked'], default='streaming')
    p.add_argument('--model')
    p.add_argument('--chunk-ms', type=int, default=100)
    p.add_argument('--partials', action='store_true', help='also print partial hypotheses')
    p.add_argument('--threads', type=int)
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser('speak', help='read a record (or any text) aloud into a WAV file')
    p.add_argument('record', nargs='?', help='record.json written by `convo process`')
    p.add_argument('--text')
    p.add_argument('-o', '--out', default='briefing.wav')
    p.add_argument('--backend', choices=['piper', 'elevenlabs'], default=os.environ.get('CONVO_TTS', 'piper'))
    p.add_argument('--voice')
    p.add_argument('--speaker', type=int, help='speaker id for multi-speaker Piper voices')
    p.add_argument('--speed', type=float, default=1.0)
    p.set_defaults(func=cmd_speak)

    p = sub.add_parser('export', help='convert a transcript (and record) to another format')
    p.add_argument('transcript')
    p.add_argument('--record')
    p.add_argument('--format', choices=['md', 'srt', 'vtt', 'txt', 'rttm', 'json', 'search'], default='md',
                   help='search = JSON lines for `esearch index` (enterprise-search)')
    p.add_argument('--title')
    p.add_argument('-o', '--out')
    p.set_defaults(func=cmd_export)

    p = sub.add_parser('eval', help='score a hypothesis against a reference')
    p.add_argument('metric', choices=['wer', 'cpwer', 'der'])
    p.add_argument('reference', help='transcript (wer, cpwer) or RTTM (der)')
    p.add_argument('hypothesis')
    p.add_argument('--collar', type=float, default=0.0)
    p.add_argument('--skip-overlap', action='store_true')
    p.add_argument('--uem')
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser('models', help='list or download local models')
    p.add_argument('action', nargs='?', choices=['list', 'download'], default='list')
    p.add_argument('names', nargs='*', help='models to download (default: the default model of each kind)')
    p.set_defaults(func=cmd_models)

    p = sub.add_parser('serve', help='web UI and HTTP API')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=int(os.environ.get('PORT', '8000')))
    p.add_argument('--data', default=os.environ.get('CONVO_DATA', 'meetings'), help='folder for stored meetings')
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser('private-stats', help='differentially private topic counts over a folder of processed meetings')
    p.add_argument('folder')
    p.add_argument('--topics', required=True, help='JSON file: {"topic": ["keyword", ...]}')
    p.add_argument('--epsilon', type=float, default=1.0)
    p.add_argument('--max-topics', type=int, default=3)
    p.set_defaults(func=cmd_private_stats)

    args = parser.parse_args(argv)
    if args.command == 'speak' and not (args.record or args.text):
        parser.error('speak needs a record file or --text')
    try:
        return args.func(args)
    except (RuntimeError, FileNotFoundError, KeyError, ValueError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
