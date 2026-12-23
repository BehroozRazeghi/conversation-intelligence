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

The evaluation uses the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) and keeps three kinds
of evidence apart. Full protocol, tables and caveats are in [docs/evaluation.md](docs/evaluation.md).

**1. Real AMI annotations (no audio, no model).** What the reference data says about the task.

| Finding | Value |
|---|---|
| Speech time with two or more people talking, 16 test meetings | 14.6% (from 4% to 30% per meeting) |
| DER of a perfect diarizer that outputs one speaker at a time, strict scoring | 14.6% |
| The same output scored with a 0.25 s collar / with overlap excluded | 9.5% / 0.0% |
| ROUGE-1 of an extractive summary against the human abstract, 142 meetings | 0.252 (first 150 words: 0.214; annotator-linked utterances: 0.241) |
| Cue phrases for decisions / action items, utterance-level precision | 0.11 / 0.04 |

![Overlap in AMI](docs/figures/overlap.png)

**2. Controlled audio benchmark ("AMI re-voiced").** The words, speakers and turn timing of five-minute
excerpts from the 16 AMI test meetings, spoken by a text-to-speech model with one voice per participant, once
with the original timing (speakers overlap, 9.9% of speech) and once
with turns placed one after another. This is synthetic, clean audio. It gives exact references and changes one
thing at a time; the numbers are for comparing systems and conditions, not for comparison with published AMI
results.

| Question | Result |
|---|---|
| Which local recognizer? | Parakeet TDT 0.6B v2: WER 7.6% without overlap, 8.8x real time on 2 CPU threads. Whisper base.en 11.0%, Moonshine base 13.7%, Whisper tiny.en 14.1% |
| What does overlapping speech cost? | Parakeet WER goes from 7.6% to 19.0%; deletions rise from 261 to 1606 of 12,638 words |
| How good is local diarization? | DER 15.0% strict, 8.8% with a 0.25 s collar; speaker confusion accounts for 8.2 points |
| What limits "who said what"? | cpWER is 20.1% with reference speaker segments and 28.2% with the diarizer; without overlap 7.6% and 22.7% |
| Batch or real time? | Streaming model: first word after 0.73 s, WER 17.8%. Pause-based with Parakeet: first word after 5.2 s, WER 6.8% |
| Speech synthesis | First audio after 248 ms (median), 14x real time |

![Recognizers](docs/figures/asr_models.png)

**3. Not measured in this release.** Real AMI audio, Deepgram, pyannote Community-1, and extraction and
judging with a language model need downloads or accounts that were not available where the benchmarks ran.
The scripts are included and resumable; see [Reproducing the results](#reproducing-the-results). Until those
runs exist, treat the hosted back ends and the LLM extractor as implemented and tested, not benchmarked.

## Quick start

```bash
pip install "conversation-intelligence[speech]"
convo models download                      # default models, about 1 GB
convo process examples/product-sync.flac
```

`examples/product-sync.flac` is a 74-second scripted conversation between three synthetic voices. Output on a
2-thread CPU (rule-based extraction, no account needed):

```text
1.2 min of audio; diarization 6.3s, asr 6.4s, extraction 0.0s, 5.8x real time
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

The output is real and shows real errors: the recognizer heard "on-call channel" as "on hall channel", the
rule-based extractor copies sentences instead of rewriting them, and one short question was attributed to
the wrong speaker in the transcript. With a language model configured, the same command returns rewritten
items with owners resolved, each still tied to a quote:

```bash
pip install "conversation-intelligence[llm]"
ant auth login                             # or set ANTHROPIC_API_KEY
convo process examples/product-sync.flac --extract anthropic
convo process examples/product-sync.flac --extract openai --llm-base-url http://localhost:11434/v1   # self-hosted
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

- **Recognizer.** Parakeet TDT 0.6B v2 was the most accurate of the four local models in both conditions and
  is the default. Moonshine base and Whisper tiny.en are about 1.5 times faster at nearly twice the word
  error. Parakeet is also the only one of the four that returns word times in this runtime, which word-level
  speaker attribution relies on.
- **Speaker count.** If you know how many people are in the recording, pass `--speakers N`. With the estimated
  count the diarizer got the number of speakers right in 9 of 16 test recordings. Call recordings
  with one party per channel should use `--diarizer channels`, which needs no model.
- **Attribution strategy.** The default (`--mode words`) makes one recognition pass and assigns words by time.
  `--mode turns` was not significantly different in the benchmark and works with recognizers that give no
  word times.
- **Extraction.** Cue phrases and extractive summaries are weak on real meetings (see the table above); use
  them offline or as a baseline. A language model is the intended extractor; `--redact` masks direct
  identifiers before the transcript is sent.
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

The runs that were not possible for this release:

```bash
# Real AMI audio (about 1 GB for the 16 test meetings, from the University of Edinburgh)
python benchmarks/ami_prepare.py --annotations $A --setup AMI-diarization-setup --out data/ami
python benchmarks/audio_bench.py asr diar turns score --data data/ami --runs runs/ami --variants headset \
    --asr local:parakeet-tdt-0.6b-v2 deepgram:nova-3 --diarizers local:titanet-small@0.5 pyannote --out results/ami_audio.json

# Extraction and judging with a language model (about 0.7M input tokens with the default model; --dry-run prints an estimate)
python benchmarks/extraction_bench.py --annotations $A --backend anthropic --judge --calibrate
```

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
tests/                          43 tests, no network, model or key needed
```

## Limitations

- English only with the default models.
- The audio results are on synthetic speech. Real meeting audio has reverberation, distant microphones,
  laughter and accents that this benchmark does not contain; expect higher error rates.
- Overlapping speech is transcribed poorly: the recognizer hears a mixture and mostly keeps one voice. There is
  no speech separation stage.
- Speaker labels are per meeting. There is no speaker identification across meetings, by design.
- The quote check shows where an item came from, not that the item is a correct reading of it. Summaries are
  not quote-checked.
- The rule-based extractor copies sentences and has low precision on real meetings.
- The server is single-tenant and processes one meeting at a time.
- The Deepgram, OpenAI-compatible, ElevenLabs and pyannote.audio back ends are tested against recorded
  response shapes and fakes, not against the live services.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Models and optional dependencies have their own
licences, listed in [docs/dependency-licenses.md](docs/dependency-licenses.md); note that `piper-tts` is
GPL-3.0. The AMI Meeting Corpus is CC BY 4.0 and is not redistributed here.
