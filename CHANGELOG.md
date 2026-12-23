# Changelog

## 1.1.0 (2026-12-23)

Results on real AMI recordings and with a language model, and the changes they led to.

### Changed
- The default clustering threshold of the local diarizer is now 0.9 (was 0.5). On real AMI meetings 0.5 found
  about 66 speakers per four-person meeting (strict DER 61.9%); 0.9 was best on the 18 development meetings and
  gives 22.7% on the test meetings. Pass `--speakers` when the number of participants is known.
- `benchmarks/ami_prepare.py` retries downloads when the AMI mirror is busy.
- `benchmarks/extraction_bench.py` caches judge results per judge model, so `--judge-model` re-judges without
  re-extracting.
- `benchmarks/audio_bench.py` reports speaker attribution for every diarization run (including the run with the
  number of speakers given) and the mean number of speakers found.

### Added
- Results on the 16 AMI test meetings: Parakeet, Whisper base.en and Deepgram Nova-3 recognition; diarization at
  thresholds 0.5 to 0.9 and with the speaker count given; speaker attribution for both strategies.
- Threshold selection on the 18 AMI development meetings.
- Record extraction with Claude on the 12 test meetings that have human summaries, item precision and recall
  against the annotators' lists, and the LLM judge's calibration results.
- `benchmarks/paired_asr.py` for paired comparisons of recognizers.
- Figures for the real-recording and extraction results; README, evaluation and case study rewritten around
  them.

## 1.0.0 (2026-12-22)

First public release. A rebuild of the 0.8 prototype around a pluggable audio pipeline and a measured evaluation.

### Added
- Batch pipeline from audio to a speaker-attributed transcript and a structured record (summary, decisions,
  action items with owner and due date, open questions), with per-stage timings.
- Local speech recognition on the CPU through sherpa-onnx (Parakeet TDT 0.6B v2, Whisper tiny/base, Moonshine),
  plus Deepgram and OpenAI-compatible back ends.
- Local speaker diarization (pyannote segmentation 3.0, speaker embeddings, clustering), an optional
  pyannote.audio back end, and channel-based diarization for one-speaker-per-channel recordings.
- Two speaker-attribution strategies: word-level assignment and per-turn transcription.
- Record extraction with a language model (Anthropic or any OpenAI-compatible server) whose items must quote the
  transcript; quotes are verified in code, with one repair round. Rule-based extraction as the offline baseline.
- Real-time transcription over a WebSocket with two designs (streaming transducer, pause-based chunks) and a
  simulator that measures latency.
- Spoken briefings with Piper (local) or ElevenLabs.
- Evaluation: WER, cpWER and DER implementations checked against jiwer, meeteval and pyannote.metrics; ROUGE checked
  against rouge-score; LLM judge with a calibration check; bootstrap confidence intervals.
- Benchmarks: analysis of the AMI reference annotations, a controlled re-voiced AMI test set, streaming and
  speech-synthesis latency, extraction against the AMI human summaries, and scripts to run the same audio benchmark
  on the real AMI recordings.
- Web UI, HTTP API, `convo` command line, Dockerfile, CI.
- Export of meetings as search records for [enterprise-search](https://github.com/BehroozRazeghi/enterprise-search).
- Redaction of direct identifiers and differentially private topic counts across meetings.

### Changed from 0.8
- The package is now `conversation_intelligence` with a `src/` layout and the Apache-2.0 licence.
- The "chronological WER" of the prototype is replaced by standard WER and cpWER.
- The k-means "signal diarization" experiment is removed in favour of the model-based pipeline.
