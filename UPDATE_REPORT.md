# Update report: conversation-intelligence 1.1.0

Date: 2026-12-23. Follows 1.0.0 (2026-12-22).

## What changed

1.0.0 measured the audio pipeline on synthetic speech only and listed real AMI audio, hosted services and the
language-model extractor as not yet measured. Those runs were made on an 8-thread Linux laptop, and 1.1.0
reports them and acts on them.

| Run | Result | Consequence |
|---|---|---|
| Recognition, 16 AMI test meetings (8.9 h) | Deepgram Nova-3 22.3%, Parakeet 23.4%, Whisper base.en 30.7% WER | Local default kept; Deepgram documented as 1.1 points better |
| Diarization at the 1.0 default (0.5) | 61.9% strict DER, about 66 speakers found per four-person meeting | Default changed |
| Threshold sweep on 18 AMI development meetings | 0.7: 41.8%, 0.8: 32.0%, 0.9: 24.9% | New default 0.9; 22.7% on test |
| Number of speakers given | 20.9% strict DER on test | `--speakers` recommended when known |
| Speaker attribution | cpWER 33.7% at the new default against 23.4% WER; per-turn better with accurate segments, worse with poor ones | Configuration guidance updated |
| Claude (claude-haiku-5-5) records, 12 meetings | ROUGE-1 0.361 against 0.272 rule-based; 100 items, none dropped; action items P/R 0.44/0.45 | Documented |
| LLM judge calibration | Catches another meeting's summary 100%, a planted false sentence 67%; prefers its own summaries | Judge scores reported as relative only |

One consequence runs the other way: on the synthetic voices of the controlled benchmark, 0.9 merges almost
everyone into one speaker (DER 44.0% against 15.0% at 0.5). A fixed threshold does not transfer between kinds
of audio; the number of speakers does. The quick start therefore passes `--speakers 3` for the synthetic example,
and the CLI now prints the estimated speaker count after every run.

Code changes: default threshold 0.9 (`diarize.py`, `pipeline.py`, `cli.py`), download retries in
`ami_prepare.py`, judge cache keyed by judge model in `extraction_bench.py`, attribution reported for every
diarization run in `audio_bench.py`, new `paired_asr.py`, four new figures.

## Still not measured

pyannote.audio Community-1; records from recognized (not manual) transcripts; a judge from another model
family; thresholds above 0.9.

## Verification

- Test suite passes; core-only install passes with the API tests skipped.
- Clean install from the release archive, then the README quick start with the new default.
- Every figure re-rendered from `results/` and inspected; every number in the README and `docs/` is filled from
  the result files by script.
- `git add` simulation with planted secrets, recordings, model files and run folders: none staged.

Aggregate results only are stored in `results/`; no corpus audio, transcripts, annotations or model outputs
are in the repository.
