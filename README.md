# Conversation Intelligence

Turns a recording of a meeting or call into a transcript that says who spoke, and a structured record of what
came out of it: a summary, decisions, action items with owner and due date, and open questions. Every item in
the record points to the turn and time it came from. The default configuration runs on a CPU with open models
and sends nothing off the machine; hosted speech and language models can be switched in per stage.

![Pipeline](docs/figures/pipeline.png)

## Features

- **Speech recognition** with local ONNX models (Parakeet TDT 0.6B v2, Whisper, Moonshine), Deepgram, or any
  OpenAI-compatible transcription endpoint.
- **Speaker diarization** with a local pipeline (pyannote segmentation 3.0, speaker embeddings, clustering),
  the pyannote.audio pipeline, or one speaker per audio channel for call recordings.
- **Speaker attribution** with two strategies: assign each timed word to the active speaker, or transcribe each
  speaker turn on its own.
- **Structured records** from a language model with a JSON schema (Anthropic, or any OpenAI-compatible server
  including self-hosted ones). Each item must quote the transcript; quotes are checked in code and items that
  cannot be located are dropped. A rule-based extractor works offline.
- **Real-time transcription** over a WebSocket, with a streaming model or a pause-based design, and a simulator
  that measures time to first word.
- **Spoken briefings** of a record with a local voice (Piper) or ElevenLabs.
- **Evaluation tools**: WER, speaker-attributed WER (cpWER), DER, ROUGE, an LLM judge with a calibration check,
  and bootstrap confidence intervals. The metric code agrees with jiwer, meeteval, pyannote.metrics and
  rouge-score on the AMI test references.
- **Web UI, HTTP API and CLI**: upload a recording, see the speaker timeline, click an action item to jump to
  where it was said, rename speakers, export minutes, subtitles or search records.
- **Privacy tools**: masking of e-mail addresses and phone numbers before extraction, and differentially
  private topic counts across meetings.

## Results

Measured on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/): real recordings of four-person
meetings with human transcripts, speaker labels and summaries. Full protocol, tables and caveats are in
[docs/evaluation.md](docs/evaluation.md).

**Real AMI meetings.** The 16 test meetings, 8.9 hours of headset-mix audio, 85,717 reference words.
Local models ran on an 8-thread laptop CPU.

| Question | Result |
|---|---|
| Which recognizer? | Deepgram Nova-3 22.3% WER, Parakeet (local) 23.4%, Whisper base.en (local) 30.7%. Deepgram is better than Parakeet by 1.1 points (95% paired interval 0.4 to 1.7) |
| What does overlap cost? | 14.6% of speech is overlapped; 71% of Parakeet's errors are deleted words |
| How good is local diarization? | DER 22.7% strict with the default threshold chosen on 18 development meetings; 20.9% when the number of speakers is given. The previous default gave 61.9%: 66 speakers found in four-person meetings |
| What limits "who said what"? | Speaker-attributed error (cpWER) is 33.7% against 23.4% plain WER: attribution adds about 10 points |
| How good are the records? | Claude (claude-haiku-5-5) on manual transcripts: ROUGE-1 0.361 against 0.272 for the rule-based extractor; 100 items, every one with a verified quote; action items match the annotators' list with precision 0.44 and recall 0.45 |
| Can the judge be trusted? | It always ranks another meeting's summary last, but catches a single planted false sentence only 67% of the time, and scores its own summaries above the human ones. Judge scores are reported as relative, not absolute |

![Real AMI diarization](docs/figures/ami_diarization.png)

**AMI annotations alone (no audio, no model).** 14.6% of speech in the test meetings is overlapped, so a
diarizer that outputs one speaker at a time cannot score below 14.6% strict DER. The same output scores
9.5% with a 0.25 s collar and 0% with overlap excluded: a DER number means little without its scoring rule. On 142
meetings, even the utterances that annotators linked to their own summary reach only ROUGE-1 0.241,
which is why summary quality also needs a judge.

**Controlled audio (synthetic speech).** The same meetings' words and turn timing re-spoken by a
text-to-speech model, once with the original overlaps and once without, to change one thing at a time:

| Question | Result |
|---|---|
| Overlap in isolation | Parakeet WER 7.6% without overlap, 19.0% with it; the increase is almost all deletions |
| Small local models | Moonshine base 13.7%, Whisper tiny.en 14.1%: about 1.5x faster than Parakeet at nearly twice the error |
| Batch or real time? | Streaming model: first word after 0.73 s, WER 17.8%. Wait for a pause, then Parakeet: first word after 5.2 s, WER 6.8% |
| Speech synthesis | First audio after 248 ms (median), 14x real time |

![Real AMI recognition](docs/figures/ami_asr.png)

**Not measured.** The pyannote.audio Community-1 diarizer, record extraction from recognized (rather than
manual) transcripts, and a judge from a different model family. The back ends and scripts exist; see
[docs/evaluation.md](docs/evaluation.md#5-not-measured-yet).

## Quick start

```bash
pip install "conversation-intelligence[speech]"
convo models download                      # default models, about 1 GB
convo process examples/product-sync.flac --speakers 3
```

`examples/product-sync.flac` is a 74-second scripted conversation between three synthetic voices. Output on a
2-thread CPU (rule-based extraction, no account needed):

```text
1.2 min of audio; diarization 6.8s, asr 7.1s, extraction 0.0s, 5.3x real time
# product-sync

## Summary

The checkout redesign, the pricing page test, and the outage review from last week. I'll fix the address form
bug by Wednesday so we can test it before the release. Nobody got the renewal alert because it went to an old
mailing list. Anyone has logs from that night, send them to tom dot burger at example dot com.

## Decisions

- Let's go with web only.
  - [0:18] S1: "Let's go with web only."

## Action items

- I'll fix the address form bug by Wednesday so we can test it before the release. (owner: S2) (due: Wednesday)
  - [0:24] S2: "I'll fix the address form bug by Wednesday so we can test it before the release."
- I'll send the interim numbers on Friday. (owner: S3) (due: Friday)
  - [0:28] S3: "I'll send the interim numbers on Friday."
- Can you move the alerts to the on hall channel and write up the review by next week? (due: next week)
  - [0:50] S1: "Can you move the alerts to the on hall channel and write up the review by next week?"
...
```

The output is real and shows real errors: the recognizer heard "on-call channel" as "on hall channel", and the
rule-based extractor copies sentences instead of rewriting them. `--speakers 3` matters here. The default
clustering threshold was chosen on real meetings, and synthetic voices are so uniform that without the count
the diarizer merges all three into one speaker; on real meetings the old default had the opposite problem.
When you know the number of participants, pass it. With a language model configured, the same command returns
rewritten items with owners resolved, each still tied to a quote:

```bash
pip install "conversation-intelligence[llm]"
ant auth login                             # or set ANTHROPIC_API_KEY
convo process examples/product-sync.flac --speakers 3 --extract anthropic
convo process examples/product-sync.flac --speakers 3 --extract openai --llm-base-url http://localhost:11434/v1   # self-hosted
```

Other entry points:

```bash
convo process examples/product-sync.txt             # start from an existing transcript (.txt, .srt, .vtt, .json)
convo process call.wav --diarizer channels          # stereo call recording, one speaker per channel
convo process meeting.m4a --speakers 4 -o out/      # known speaker count; writes transcript, subtitles, minutes, record
convo stream examples/product-sync.flac --partials  # replay as a live stream and print what appears when
convo speak out/record.json -o briefing.wav         # needs the tts extra
pip install "conversation-intelligence[api]" && convo serve     # web UI and API on http://127.0.0.1:8000
```

In the web UI, upload a recording, click a decision or action item to jump to the turn and the audio position
it came from, and click a speaker label to give it a name.

## Optional components

| Extra | Adds | Notes |
|---|---|---|
| `speech` | local recognition, diarization, VAD, live transcription | sherpa-onnx on ONNX Runtime, no PyTorch |
| `api` | `convo serve`, HTTP API, web UI | FastAPI |
| `llm` | Anthropic and OpenAI-compatible extraction and judging | `--llm-base-url` for vLLM, Ollama, LM Studio |
| `tts` | local speech synthesis | piper-tts, which is GPL-3.0; not part of `all` |
| `figures`, `test` | charts, test suite | |

Hosted back ends need only a key: `DEEPGRAM_API_KEY` for `--asr deepgram` (add `--diarizer asr` to use its
speaker labels), `ELEVENLABS_API_KEY` for `--backend elevenlabs`. The pyannote.audio diarizer
(`--diarizer pyannote`) needs `pip install pyannote.audio` and a Hugging Face token.

## Choosing a configuration

- **Recognizer.** Locally, Parakeet TDT 0.6B v2 (the default): it was the most accurate local model on real
  and synthetic audio, and the only one that returns word times in this runtime, which word-level speaker
  attribution relies on. Deepgram Nova-3 (`--asr deepgram`) was 1.1 points better on real meetings and much
  faster, at the cost of sending audio to a third party.
- **Number of speakers.** If you know how many people are in the recording, pass `--speakers N`. On real
  meetings that gave the lowest diarization error and makes the result independent of the clustering
  threshold. Without it, the default threshold (0.9) was chosen on AMI development meetings; for very
  different audio, check the speaker count in the result and adjust `--threshold` (higher merges more).
- **Call recordings.** With one party per channel, use `--diarizer channels`, which needs no model, and
  `--mode turns`: with accurate speaker segments, transcribing each turn separately was the most accurate
  attribution strategy on real audio.
- **Attribution strategy.** With model-based diarization keep the default (`--mode words`); per-turn
  transcription was worse there, because every boundary error cuts words.
- **Extraction.** Use a language model (`--extract anthropic`, or a self-hosted model through
  `--llm-base-url`). The rule-based extractor is an offline fallback; on real meetings it over-extracts
  action items and copies sentences. `--redact` masks direct identifiers before the transcript is sent.
- **Live.** Use the streaming model when someone is watching the text appear, and the pause-based design when
  the text feeds something that needs accuracy more than immediacy.

## How it works

1. Audio is decoded to 16 kHz mono. A voice activity detector cuts it into chunks at pauses.
2. The recognizer returns words with times. In parallel, the diarizer returns speaker segments.
3. Words are assigned to speakers and grouped into turns.
4. The extractor returns a record whose items cite turns and quote them. Quotes are verified in code; items
   that fail get one repair request and are dropped if they fail again.
5. The meeting is stored as plain files and exported as Markdown minutes, SRT/VTT, RTTM, JSON, or search
   records for [enterprise-search](https://github.com/BehroozRazeghi/enterprise-search).

Details are in [docs/architecture.md](docs/architecture.md). The engineering trade-offs are discussed in
[docs/case-study.md](docs/case-study.md).

## Reproducing the results

```bash
pip install -e ".[all,tts,figures,test]" jiwer meeteval pyannote.metrics rouge-score
git clone --depth 1 https://github.com/pyannote/AMI-diarization-setup
git clone --depth 1 https://github.com/ColingPaper2018/DialogueAct-Tagger       # mirrors the AMI manual annotations
A=DialogueAct-Tagger/data/AMI/corpus

python benchmarks/metric_check.py --annotations $A --setup AMI-diarization-setup         # metrics vs reference tools
python benchmarks/ami_annotations.py --annotations $A --setup AMI-diarization-setup      # overlap, baselines (1 min)
python benchmarks/extraction_bench.py --annotations $A --backend rules

convo models download parakeet-tdt-0.6b-v2 whisper-base.en whisper-tiny.en moonshine-base zipformer-en-streaming \
    silero-vad pyannote-segmentation-3.0 titanet-small wespeaker-resnet34 piper-libritts-r piper-amy
python benchmarks/revoice.py --annotations $A --voice ~/.cache/conversation-intelligence/vits-piper-en_US-libritts_r-medium/en_US-libritts_r-medium.onnx
python benchmarks/audio_bench.py asr diar turns score --data data/revoiced --runs runs/revoiced \
    --asr local:parakeet-tdt-0.6b-v2 local:whisper-base.en local:moonshine-base local:whisper-tiny.en
python benchmarks/streaming_bench.py --data data/revoiced
python benchmarks/tts_bench.py --annotations $A
python scripts/make_figures.py
```

The audio benchmark took about three hours on 2 CPU threads. Timings depend on the machine; error rates
should reproduce closely given the same model files.

Real AMI audio, Deepgram and Claude (these ran on a separate machine with network access):

```bash
# Real AMI audio: about 1 GB per split from the University of Edinburgh (the mirror is often busy; downloads retry)
python benchmarks/ami_prepare.py --annotations $A --setup AMI-diarization-setup --out data/ami
python benchmarks/ami_prepare.py --annotations $A --setup AMI-diarization-setup --split dev --out data/ami-dev
python benchmarks/audio_bench.py diar score --data data/ami-dev --runs runs/ami-dev --variants headset \
    --diarizers local:titanet-small@0.7 local:titanet-small@0.8 local:titanet-small@0.9 --threads 8 --out results/ami_dev_diarization.json
python benchmarks/audio_bench.py asr diar turns --data data/ami --runs runs/ami --variants headset --threads 8 \
    --asr local:parakeet-tdt-0.6b-v2 local:whisper-base.en deepgram:nova-3 --diarizers local:titanet-small@0.5 --oracle-speakers
python benchmarks/audio_bench.py diar --data data/ami --runs runs/ami --variants headset --threads 8 \
    --diarizers local:titanet-small@0.7 local:titanet-small@0.8 local:titanet-small@0.9
python benchmarks/audio_bench.py score --data data/ami --runs runs/ami --variants headset \
    --asr local:parakeet-tdt-0.6b-v2 local:whisper-base.en deepgram:nova-3 --out results/ami_audio.json
python benchmarks/paired_asr.py --annotations $A --result results/ami_audio.json

# Records with Claude and the judge check (sign in with `ant auth login` or set ANTHROPIC_API_KEY; --dry-run estimates tokens)
python benchmarks/extraction_bench.py --annotations $A --backend anthropic --judge --calibrate
```

The real-audio runs took about 12 hours on an 8-thread laptop CPU, most of it diarization at several
thresholds. Deepgram needs `DEEPGRAM_API_KEY`; the 16 meetings used about 9 hours of audio from the free
credit.

## Project layout

```text
src/conversation_intelligence/
  audio.py registry.py          decoding, model catalog and downloads
  asr.py diarize.py attribute.py  recognition, diarization, speaker attribution
  extract.py llm.py             record extraction, structured-output clients
  streaming.py tts.py           live transcription, speech synthesis
  pipeline.py store.py          batch path, meeting folders
  api.py cli.py web/            HTTP API, command line, web UI
  evals/                        WER, cpWER, DER, ROUGE, judge, bootstrap
  privacy.py dp.py              redaction, differentially private counts
  ami.py formats.py text.py     AMI reader, transcript formats, normalisation
benchmarks/                     scripts behind every number in results/
results/                        aggregate results (JSON)
docs/                           architecture, evaluation, case study, API, deployment, privacy
examples/                       scripted meeting: transcript and synthetic recording
tests/                          45 tests, no network, model or key needed
```

## Limitations

- English only with the default models.
- Overlapping speech is transcribed poorly: the recognizer hears a mixture and mostly keeps one voice. There is
  no speech separation stage. Most recognition errors on real meetings are deleted words.
- Speaker attribution is the weakest stage: even with a well-set diarizer, about a third of the words on real
  meetings are wrong or credited to the wrong person (cpWER). Speaker labels are editable in the UI for this
  reason.
- The diarization threshold was chosen on AMI headset audio. Far-field, phone or noisy recordings may need a
  different value; giving the number of speakers avoids the question.
- Speaker labels are per meeting. There is no speaker identification across meetings, by design.
- The quote check shows where an item came from, not that the item is a correct reading of it. Summaries are
  not quote-checked.
- Record quality was measured on manual transcripts. On recognized transcripts it will be lower; that
  end-to-end run has not been done.
- The rule-based extractor copies sentences and has low precision on real meetings.
- The server is single-tenant and processes one meeting at a time.
- The OpenAI-compatible, ElevenLabs and pyannote.audio back ends are tested against recorded response shapes
  and fakes, not against the live services. Deepgram and Anthropic were exercised on real data.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Models and optional dependencies have their own
licences, listed in [docs/dependency-licenses.md](docs/dependency-licenses.md); note that `piper-tts` is
GPL-3.0. The AMI Meeting Corpus is CC BY 4.0 and is not redistributed here.
