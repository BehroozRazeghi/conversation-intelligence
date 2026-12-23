# Changelog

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
