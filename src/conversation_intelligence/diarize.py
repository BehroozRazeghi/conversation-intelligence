# SPDX-License-Identifier: Apache-2.0
"""Speaker diarization ("who spoke when") backends: ``diarize(samples) -> list[Segment]``.

    LocalDiarizer      pyannote segmentation 3.0 + a speaker-embedding model + clustering, all ONNX on the CPU
    PyannoteDiarizer   the pyannote.audio pipeline (Community-1 by default); needs PyTorch and a Hugging Face token
    channel_diarize    no model at all: for recordings with one speaker per channel, speech activity per channel

The local pipeline is the classic three-stage design: a segmentation network finds speech and speaker changes
in short windows, an embedding network turns each speaker's audio in a window into a vector, and clustering
groups the vectors into speakers. The clustering threshold (or a known speaker count) is its main setting.

The default threshold, 0.9, was chosen on the 18 AMI development meetings (strict DER 24.9% against 32.0% at 0.8,
41.8% at 0.7). Lower values split one real speaker into many clusters on real recordings. When the number of
participants is known, pass it: that removes the dependence on the threshold altogether.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import registry
from .audio import RATE
from .models import Segment

DEFAULT_THRESHOLD = 0.9


def merge(segments: list[Segment], gap: float = 0.0) -> list[Segment]:
    """Join segments of the same speaker that touch or are separated by at most ``gap`` seconds."""
    out: list[Segment] = []
    last: dict[str, int] = {}
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        i = last.get(seg.speaker)
        if i is not None and seg.start - out[i].end <= gap:
            out[i] = Segment(out[i].start, max(out[i].end, seg.end), seg.speaker)
        else:
            last[seg.speaker] = len(out)
            out.append(seg)
    return sorted(out, key=lambda s: (s.start, s.end))


def relabel(segments: list[Segment]) -> list[Segment]:
    """Name speakers S1, S2, ... in order of first appearance."""
    names: dict[str, str] = {}
    for seg in sorted(segments, key=lambda s: s.start):
        names.setdefault(seg.speaker, f'S{len(names) + 1}')
    return [Segment(s.start, s.end, names[s.speaker]) for s in segments]


class LocalDiarizer:
    def __init__(self, embedding: str | None = None, num_speakers: int | None = None, threshold: float = DEFAULT_THRESHOLD,
                 segmentation: str | None = None, threads: int | None = None, min_on: float = 0.25, min_off: float = 0.3):
        import sherpa_onnx
        self.embedding = embedding or os.environ.get('CONVO_EMBEDDING') or registry.DEFAULTS['embedding']
        threads = threads or min(4, os.cpu_count() or 1)
        seg_files = registry.resolve(segmentation or registry.DEFAULTS['segmentation'])
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg_files['model']), num_threads=threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=registry.resolve(self.embedding), num_threads=threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=threshold),
            min_duration_on=min_on, min_duration_off=min_off)
        if not config.validate():
            raise RuntimeError('Invalid diarization configuration; check the model files')
        self._sd = sherpa_onnx.OfflineSpeakerDiarization(config)
        self.name = f'local/{self.embedding}'
        self.seconds = 0.0

    def diarize(self, samples: np.ndarray) -> list[Segment]:
        began = time.perf_counter()
        result = self._sd.process(samples).sort_by_start_time()
        self.seconds = time.perf_counter() - began
        return relabel([Segment(round(r.start, 3), round(r.end, 3), f'{r.speaker:02d}') for r in result])


class PyannoteDiarizer:
    """pyannote.audio pipeline. ``pip install pyannote.audio`` and accept the model's terms on Hugging Face,
    then set ``HF_TOKEN``. Runs on a GPU when one is available."""

    def __init__(self, model: str | None = None, num_speakers: int | None = None, token: str | None = None):
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as e:
            raise RuntimeError('The pyannote backend needs: pip install pyannote.audio') from e
        self.model = model or os.environ.get('CONVO_PYANNOTE_MODEL', 'pyannote/speaker-diarization-community-1')
        token = token or os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_TOKEN')
        try:
            self._pipeline = Pipeline.from_pretrained(self.model, token=token)
        except TypeError:                                  # pyannote.audio 3.x
            self._pipeline = Pipeline.from_pretrained(self.model, use_auth_token=token)
        if torch.cuda.is_available():
            self._pipeline.to(torch.device('cuda'))
        self.num_speakers, self.name, self.seconds, self._torch = num_speakers, self.model, 0.0, torch

    def diarize(self, samples: np.ndarray) -> list[Segment]:
        began = time.perf_counter()
        audio = {'waveform': self._torch.from_numpy(np.ascontiguousarray(samples))[None], 'sample_rate': RATE}
        output = self._pipeline(audio, **({'num_speakers': self.num_speakers} if self.num_speakers else {}))
        annotation = getattr(output, 'speaker_diarization', output)        # 4.x returns an object, 3.x the annotation
        segments = [Segment(round(turn.start, 3), round(turn.end, 3), str(speaker))
                    for turn, _, speaker in annotation.itertracks(yield_label=True)]
        self.seconds = time.perf_counter() - began
        return relabel(segments)


def channel_diarize(channels: list[np.ndarray], names: list[str] | None = None, frame: float = 0.03, hangover: float = 0.3,
                    min_on: float = 0.2) -> list[Segment]:
    """Segments from per-channel energy, for recordings where each speaker has a channel (agent / customer calls).
    A channel is active where its short-time energy is well above its own noise floor and it is not just
    cross-talk from a louder channel."""
    hop = int(frame * RATE)
    n = min(len(c) for c in channels) // hop
    if not n:
        return []
    energy = np.stack([np.sqrt((c[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12) for c in channels])
    floor = np.percentile(energy, 20, axis=1, keepdims=True)
    active = (energy > np.maximum(4.0 * floor, 0.01)) & (energy > 0.3 * energy.max(axis=0, keepdims=True))
    names = names or [f'S{i + 1}' for i in range(len(channels))]
    segments, keep = [], int(hangover / frame)
    for c, name in enumerate(names):
        start, quiet = None, 0
        for i in range(n + 1):
            on = i < n and active[c, i]
            if on:
                start, quiet = (i if start is None else start), 0
            elif start is not None:
                quiet += 1
                if quiet > keep or i == n:
                    end = i - quiet + 1
                    if (end - start) * frame >= min_on:
                        segments.append(Segment(round(start * frame, 3), round(end * frame, 3), name))
                    start, quiet = None, 0
    return sorted(segments, key=lambda s: (s.start, s.end))


def make_diarizer(backend: str = 'local', **options):
    backend = backend or os.environ.get('CONVO_DIARIZER', 'local')
    if backend == 'local':
        return LocalDiarizer(options.get('embedding'), options.get('num_speakers'), options.get('threshold', DEFAULT_THRESHOLD), threads=options.get('threads'))
    if backend == 'pyannote':
        return PyannoteDiarizer(options.get('model'), options.get('num_speakers'))
    raise ValueError("Diarization backend must be 'local' or 'pyannote' (or use channel mode for one speaker per channel)")
