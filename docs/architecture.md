# Architecture

![Pipeline](figures/pipeline.png)

The package is a set of small modules with one job each. Every stage has more than one implementation behind
the same interface, so a deployment can trade accuracy, cost, speed and privacy without touching the rest.

| Module | Role | Implementations |
|---|---|---|
| `audio.py` | decode, resample to 16 kHz mono, PCM helpers | libsndfile, ffmpeg fallback |
| `registry.py` | catalog of local models, download on first use | sherpa-onnx release files |
| `asr.py` | audio to timed words | local ONNX models, Deepgram, OpenAI-compatible |
| `diarize.py` | audio to speaker segments | local pipeline, pyannote.audio, per-channel energy |
| `attribute.py` | words + segments to speaker turns | word-level, per-turn |
| `extract.py` | transcript to record | language model with quote check, rules |
| `streaming.py` | live audio to text events, latency simulator | streaming transducer, pauses + batch model |
| `tts.py` | record to speech | Piper, ElevenLabs |
| `pipeline.py` | the batch path with per-stage timings | |
| `store.py`, `api.py`, `cli.py`, `web/` | meeting folders, HTTP API, command line, web UI | |
| `evals/` | WER, cpWER, DER, ROUGE, LLM judge, bootstrap intervals | |
| `privacy.py`, `dp.py` | redaction, differentially private counts | |

## Batch path

1. **Decode.** Any format libsndfile or ffmpeg can read becomes 16 kHz mono float32. Recordings with one
   speaker per channel can keep their channels for diarization.
2. **Recognize.** A voice activity detector finds speech; regions are merged into chunks of at most 24 seconds
   and long regions are cut at their quietest point, so no chunk exceeds the window of Whisper-style models and
   no word is cut in half. Each chunk is decoded independently, which bounds memory for long recordings.
   Parakeet emits a time for every token; for models that do not, word times are interpolated within the chunk.
3. **Diarize.** The local pipeline is the standard three stages: a segmentation network labels up to three
   simultaneous speakers in sliding windows, an embedding network turns each local speaker into a vector, and
   agglomerative clustering groups the vectors into meeting-level speakers. The number of speakers is estimated
   from a distance threshold unless it is given. The default threshold (0.9) was chosen on the AMI development
   meetings; see [evaluation.md](evaluation.md#diarization-with-the-threshold-chosen-on-development-meetings).
4. **Attribute.** Two strategies, selectable per request:
   - *words*: one recognition pass over the whole recording; each timed word goes to the speaker whose segments
     overlap it most. Words in a gap go to the nearest speaker within two seconds.
   - *turns*: the audio is cut at the diarization boundaries and each speaker turn is recognized on its own.
     This needs no word times and attributes by construction, but every boundary error cuts context.
   [evaluation.md](evaluation.md) measures both.
5. **Extract.** With a language model, the transcript is rendered as numbered turns and the model returns a
   JSON object that follows a schema: summary, decisions, action items with owner and due date, open questions.
   Each item must cite a turn number and quote it. The quote is checked in code against that turn (ignoring
   case and punctuation; a quote found within two turns has its turn number corrected). Items that fail are
   sent back once for repair and dropped if they fail again. Owners must be speaker labels that exist in the
   transcript, otherwise the owner is left empty. Transcripts longer than about 48,000 characters are processed
   in consecutive parts and merged by a final call that removes duplicates and superseded items.
   Without a language model, cue phrases find candidate decisions and action items and a frequency-based
   extractive summarizer picks sentences; this is the baseline and the offline mode.

The record is small and typed (`models.py`): every decision, action item and open question carries
`evidence` with the turn index, the quote, the speaker and the start time. The web UI and the Markdown minutes
use it to link each item to its place in the recording.

## Live path

A WebSocket receives 16 kHz PCM. Two designs share one interface (`accept(samples) -> events`):

- **Streaming transducer.** The model consumes audio in 320 ms steps and its hypothesis is re-read after every
  block, so partial text appears while the person is still speaking; a phrase is finalized after 0.8 s of
  silence.
- **Pauses + batch model.** A voice activity detector closes a segment after 0.5 s of silence, and the batch
  recognizer transcribes the whole segment. Nothing is shown before the pause.

`streaming.simulate` replays a recording through either design with a virtual clock: each block "arrives" at
its audio time, processing takes the measured compute time, and a block cannot start before the previous one
finished. This gives the latency a live user would see without waiting in real time, and it is what the
latency benchmark uses.

## Storage and serving

One folder per meeting, plain JSON files, no database. The API accepts an upload, returns immediately, and
processes meetings one at a time on a worker thread; clients poll the meeting status. Models are loaded once
per process and reused.

## Connection to the other projects

`convo export --format search` (API: `export?format=search`) writes one JSON record for the meeting summary
and one per window of the transcript. These are the record format that
[enterprise-search](https://github.com/BehroozRazeghi/enterprise-search) indexes, so meetings become
searchable next to documents:

```bash
convo export meetings/<id>/transcript.json --record meetings/<id>/record.json --format search -o meeting.jsonl
esearch index meeting.jsonl
esearch ask "what did we decide about the checkout release?"
```

The structured-output client with schema validation, the quote check and the repair round follow the same
design as the extraction and citation checks in
[document-intelligence](https://github.com/BehroozRazeghi/document-intelligence) and enterprise-search.

## Design choices

- **Local first.** The default configuration needs no account and sends nothing off the machine. Hosted back
  ends are opt-in per stage.
- **One runtime for all local speech models.** sherpa-onnx runs recognition, VAD, segmentation and embeddings
  on ONNX Runtime, so there is no PyTorch dependency and the install is small.
- **Metrics implemented here, checked elsewhere.** WER, cpWER, DER and ROUGE are short NumPy or pure-Python
  implementations so the scoring rules are readable; `benchmarks/metric_check.py` compares them with jiwer,
  meeteval, pyannote.metrics and rouge-score on the AMI test references.
- **Evidence over trust.** An extracted item is kept only if its source can be located. The check does not
  prove the item is right; it makes every item cheap to verify by a person.
