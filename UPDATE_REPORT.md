# Update report: conversation-intelligence 1.0.0

Date: 2026-12-22. Supersedes the 0.8.0 handover.

## What changed

The 0.8.0 prototype (about 400 lines: transcript readers, pattern-based action items, an experiment evaluated
on a 30-second clip) was rebuilt as an installable package with a full audio pipeline, a product surface and a
measured evaluation.

- Package `conversation_intelligence` 1.0.0, `src/` layout, Apache-2.0, CLI `convo`, FastAPI server, web UI,
  Dockerfile, CI.
- Speech recognition, speaker diarization, speaker attribution, record extraction with verified quotes,
  live transcription, speech synthesis: each with a local implementation and optional hosted back ends.
- Evaluation code (WER, cpWER, DER, ROUGE, LLM judge with calibration) checked against jiwer, meeteval,
  pyannote.metrics and rouge-score.
- Benchmarks on real AMI annotations and on a controlled re-voiced AMI test set; scripts for real AMI audio
  and for extraction with a language model.
- Export of meetings as search records for project 2 (enterprise-search), verified with its `esearch` CLI.

## Status of the outstanding item from the handover

"Real AMI audio, ASR, diarization and semantic extraction evaluation":

| Part | Status |
|---|---|
| ASR, diarization, attribution, streaming, speech synthesis | measured on re-voiced AMI test excerpts (synthetic speech) |
| Overlap statistics, DER floors, summary and cue-phrase baselines | measured on the real AMI annotations |
| The same audio benchmark on real AMI recordings | script ready (`benchmarks/ami_prepare.py`, `audio_bench.py`), not run: the audio host was not reachable from the build environment |
| Deepgram Nova-3, pyannote Community-1 | back ends implemented and unit-tested against recorded response shapes, not benchmarked |
| Extraction and judging with a language model | implemented and tested with a scripted model, not run with a real one (`benchmarks/extraction_bench.py`) |

## Verification

- 43 tests pass with the `api` and `test` extras; the same suite passes on a core-only install with the API
  tests skipped. No test needs a network, a model or a key.
- Clean install from the release archive into a fresh virtual environment, followed by the README quick
  start on the example recording with local models.
- Every figure was rendered from `results/` and inspected; every number in the README and in `docs/` was
  filled from the result files.
- `git add` simulation with planted secrets, recordings, model files and run folders: none were staged.
- Not verified here: the Docker image build (no Docker in the build environment; covered by CI) and the live
  hosted services.

## Headline results

See `README.md` and `docs/evaluation.md`. Aggregate numbers only are stored in `results/`; no corpus audio,
transcripts or annotations are in the repository.
