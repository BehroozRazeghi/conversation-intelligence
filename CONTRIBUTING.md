# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[all,tts,figures,test]'
python -m pytest -q
```

The tests use the scripted meeting in `examples/` and fake speech and language-model back ends, so they need no
model download, no network and no API key.

## Guidelines

- Add a regression test with every behaviour change.
- Keep results reproducible: a change to a benchmark should state its inputs and the metric, and update the
  relevant file in `results/` together with `python scripts/make_figures.py` and `bash scripts/render_diagrams.sh`.
- Choose thresholds and prompts on development recordings (`results/diarization_dev.json` shows the split), not on
  the recordings you report.
- A metric implementation changes only together with `benchmarks/metric_check.py`, which compares it with the
  reference tools.
- Use public or scripted conversations only. Do not commit recordings, transcripts or records of real meetings,
  corpus audio or annotations, model weights, or per-recording model output. `results/` holds aggregate numbers only.
