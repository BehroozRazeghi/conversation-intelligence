# SPDX-License-Identifier: Apache-2.0
"""Catalog of local models and where to get them.

All local speech models are ONNX files published on GitHub by the sherpa-onnx project (ASR, VAD, speaker
segmentation, speaker embeddings, and repackaged Piper voices for speech synthesis). Nothing is downloaded on import;
``convo models download <name>`` (or the first use of a model) fetches it into the model folder:
``$CONVO_MODELS`` or ``~/.cache/conversation-intelligence``.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

_SHERPA = 'https://github.com/k2-fsa/sherpa-onnx/releases/download'

# name -> kind, download URL(s), files (relative to the model folder), licence and a one-line note.
CATALOG: dict[str, dict] = {
    'parakeet-tdt-0.6b-v2': {
        'kind': 'asr', 'family': 'transducer', 'url': f'{_SHERPA}/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2',
        'dir': 'sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8', 'size_mb': 630, 'license': 'CC BY 4.0',
        'files': {'encoder': 'encoder.int8.onnx', 'decoder': 'decoder.int8.onnx', 'joiner': 'joiner.int8.onnx', 'tokens': 'tokens.txt'},
        'note': 'NVIDIA Parakeet TDT 0.6B v2, English, word timestamps, punctuation'},
    'whisper-base.en': {
        'kind': 'asr', 'family': 'whisper', 'url': f'{_SHERPA}/asr-models/sherpa-onnx-whisper-base.en.tar.bz2',
        'dir': 'sherpa-onnx-whisper-base.en', 'size_mb': 200, 'license': 'MIT',
        'files': {'encoder': 'base.en-encoder.int8.onnx', 'decoder': 'base.en-decoder.int8.onnx', 'tokens': 'base.en-tokens.txt'},
        'note': 'OpenAI Whisper base.en, 30 s windows, no word timestamps'},
    'whisper-tiny.en': {
        'kind': 'asr', 'family': 'whisper', 'url': f'{_SHERPA}/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2',
        'dir': 'sherpa-onnx-whisper-tiny.en', 'size_mb': 110, 'license': 'MIT',
        'files': {'encoder': 'tiny.en-encoder.int8.onnx', 'decoder': 'tiny.en-decoder.int8.onnx', 'tokens': 'tiny.en-tokens.txt'},
        'note': 'OpenAI Whisper tiny.en, fastest, no word timestamps'},
    'moonshine-base': {
        'kind': 'asr', 'family': 'moonshine', 'url': f'{_SHERPA}/asr-models/sherpa-onnx-moonshine-base-en-int8.tar.bz2',
        'dir': 'sherpa-onnx-moonshine-base-en-int8', 'size_mb': 280, 'license': 'MIT',
        'files': {'preprocessor': 'preprocess.onnx', 'encoder': 'encode.int8.onnx', 'uncached_decoder': 'uncached_decode.int8.onnx',
                  'cached_decoder': 'cached_decode.int8.onnx', 'tokens': 'tokens.txt'},
        'note': 'Useful Sensors Moonshine base, built for short segments, no word timestamps'},
    'zipformer-en-streaming': {
        'kind': 'streaming', 'family': 'transducer', 'url': f'{_SHERPA}/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2',
        'dir': 'sherpa-onnx-streaming-zipformer-en-2023-06-26', 'size_mb': 300, 'license': 'Apache-2.0',
        'files': {'encoder': 'encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx', 'decoder': 'decoder-epoch-99-avg-1-chunk-16-left-128.onnx',
                  'joiner': 'joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx', 'tokens': 'tokens.txt'},
        'note': 'Streaming Zipformer transducer (320 ms chunks), lower-case output without punctuation'},
    'silero-vad': {
        'kind': 'vad', 'url': f'{_SHERPA}/asr-models/silero_vad.onnx', 'file': 'silero_vad.onnx', 'size_mb': 2, 'license': 'MIT',
        'note': 'Silero voice activity detector'},
    'pyannote-segmentation-3.0': {
        'kind': 'segmentation', 'url': f'{_SHERPA}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2',
        'dir': 'sherpa-onnx-pyannote-segmentation-3-0', 'size_mb': 7, 'license': 'MIT', 'files': {'model': 'model.onnx'},
        'note': 'pyannote speaker segmentation 3.0 (ONNX export), handles up to three overlapping speakers per window'},
    'titanet-small': {
        'kind': 'embedding', 'url': f'{_SHERPA}/speaker-recongition-models/nemo_en_titanet_small.onnx', 'file': 'nemo_en_titanet_small.onnx',
        'size_mb': 38, 'license': 'CC BY 4.0', 'note': 'NVIDIA TitaNet-S speaker embeddings (192-d)'},
    'wespeaker-resnet34': {
        'kind': 'embedding', 'url': f'{_SHERPA}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx',
        'file': 'wespeaker_en_voxceleb_resnet34.onnx', 'size_mb': 26, 'license': 'CC BY 4.0', 'note': 'WeSpeaker ResNet34 speaker embeddings (256-d)'},
    'eres2net': {
        'kind': 'embedding', 'url': f'{_SHERPA}/speaker-recongition-models/3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx',
        'file': '3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx', 'size_mb': 26, 'license': 'Apache-2.0',
        'note': '3D-Speaker ERes2Net speaker embeddings (192-d)'},
    'piper-amy': {
        'kind': 'tts', 'url': f'{_SHERPA}/tts-models/vits-piper-en_US-amy-low.tar.bz2', 'dir': 'vits-piper-en_US-amy-low',
        'files': {'model': 'en_US-amy-low.onnx', 'config': 'en_US-amy-low.onnx.json'}, 'size_mb': 64,
        'license': 'see the voice model card (Mimic 3 voices)', 'note': 'Piper voice "amy" (US English, 16 kHz, single speaker)'},
    'piper-libritts-r': {
        'kind': 'tts', 'url': f'{_SHERPA}/tts-models/vits-piper-en_US-libritts_r-medium.tar.bz2', 'dir': 'vits-piper-en_US-libritts_r-medium',
        'files': {'model': 'en_US-libritts_r-medium.onnx', 'config': 'en_US-libritts_r-medium.onnx.json'}, 'size_mb': 80,
        'license': 'CC BY 4.0 (LibriTTS-R training data)', 'note': 'Piper multi-speaker voice (904 US English speakers, 22 kHz)'},
}

DEFAULTS = {'asr': 'parakeet-tdt-0.6b-v2', 'streaming': 'zipformer-en-streaming', 'embedding': 'titanet-small',
            'segmentation': 'pyannote-segmentation-3.0', 'vad': 'silero-vad', 'tts': 'piper-libritts-r'}


def models_dir() -> Path:
    return Path(os.environ.get('CONVO_MODELS') or Path.home() / '.cache' / 'conversation-intelligence')


def _entry(name: str) -> dict:
    if name not in CATALOG:
        raise KeyError(f'Unknown model {name!r}. Known: {", ".join(sorted(CATALOG))}')
    return CATALOG[name]


def is_installed(name: str) -> bool:
    try:
        resolve(name, fetch=False)
        return True
    except (FileNotFoundError, KeyError):
        return False


def _download(url: str, target: Path, progress=None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    with urllib.request.urlopen(url, timeout=60) as response, open(part, 'wb') as out:
        total, done = int(response.headers.get('Content-Length') or 0), 0
        while block := response.read(1 << 20):
            out.write(block)
            done += len(block)
            if progress:
                progress(done, total)
    part.replace(target)


def download(name: str, progress=None) -> None:
    entry, root = _entry(name), models_dir()
    if entry.get('url', '').endswith('.tar.bz2'):
        archive = root / Path(entry['url']).name
        _download(entry['url'], archive, progress)
        with tarfile.open(archive) as tar:
            tar.extractall(root, filter='data')
        archive.unlink()
    else:
        _download(entry['url'], root / entry['file'], progress)


def resolve(name: str, fetch: bool | None = None) -> dict[str, str] | str:
    """Paths of a model's files (a dict for multi-file models, a string for single-file ones).

    A name that is an existing path is used as it is, so custom models work without a catalog entry.
    Missing catalog models are downloaded unless ``fetch`` is False or ``CONVO_OFFLINE=1`` is set."""
    if os.path.exists(name):
        return name
    entry, root = _entry(name), models_dir()
    if 'files' in entry:
        paths = {k: str(root / entry['dir'] / v) for k, v in entry['files'].items()}
        missing = [p for p in paths.values() if not os.path.exists(p)]
        result: dict[str, str] | str = paths
    else:
        result = str(root / entry['file'])
        missing = [] if os.path.exists(result) else [result]
    if missing:
        if fetch is None:
            fetch = os.environ.get('CONVO_OFFLINE') != '1'
        if not fetch:
            raise FileNotFoundError(f'Model {name!r} is not installed in {root}. Run: convo models download {name}')
        download(name)
        return resolve(name, fetch=False)
    return result


def remove(name: str) -> None:
    entry, root = _entry(name), models_dir()
    target = root / entry['dir'] if 'dir' in entry else root / entry['file']
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
