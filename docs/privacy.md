# Privacy

Recordings of conversations are personal data in most jurisdictions: voices identify people, and what is said
can include anything. This page describes what the software does with that data. It is not legal advice.

## Where data goes

| Configuration | Audio | Transcript text |
|---|---|---|
| Default (local models, rule-based or self-hosted extraction) | stays on the machine | stays on the machine |
| `--extract anthropic` or `openai` | stays on the machine | sent to the model provider |
| `--asr deepgram` or `openai` | uploaded to the speech provider | returned by the provider |
| `convo speak --backend elevenlabs` | not sent | the text being read is sent |

The server stores each meeting as plain files in one folder (`meta.json`, `transcript.json`, `record.json`
and the audio unless `keep_audio=false`). Deleting the meeting deletes the folder. Live transcription over the
WebSocket is not stored. Nothing is logged beyond the web server's access log.

## Redaction

`--redact` (API: `redact=true`) masks e-mail addresses, URLs, phone numbers, card-like numbers and long digit
strings in the transcript before it is given to the extractor, so those identifiers do not reach a hosted model
and do not appear in the record. It is pattern matching. It does not find names, addresses, account details
said in words, or anything a speech recognizer wrote out as words ("tom dot berger at example dot com").
The stored transcript is not changed.

## Differentially private topic counts

`convo private-stats` answers one aggregate question over a folder of meetings: in how many meetings did each
topic on a fixed list come up? It adds discrete Laplace noise so that the published counts are
epsilon-differentially private with respect to adding or removing one whole meeting.

```bash
echo '{"pricing": ["pricing", "price"], "outage": ["outage", "incident"], "hiring": ["hire", "hiring"]}' > topics.json
convo private-stats meetings --topics topics.json --epsilon 1.0
```

What the guarantee covers:

- The unit is one meeting. A person who speaks in many meetings is protected only up to the sum over those
  meetings (group privacy).
- Each meeting counts at most once per topic and towards at most `--max-topics` topics, which bounds the
  sensitivity. The realised epsilon is reported and never exceeds the requested one.
- The topic list must be fixed without looking at the meetings.
- The guarantee is for one release. Asking again spends more privacy budget; the tool does not track a budget.
- The number of meetings is not released. Timing and logs are outside the guarantee.

The mechanism (`dp.py`) samples with integer arithmetic from the operating system's random source, so the
noise distribution is exact rather than a floating-point approximation.

## Voice data

Speaker labels are per meeting (`S1`, `S2`, ...). The software does not build voice profiles and does not
recognise speakers across meetings. Speaker embeddings are computed in memory during diarization and are not
stored.

## Benchmark data

The AMI Meeting Corpus is published under CC BY 4.0 by the AMI consortium, whose participants consented to
research use. The repository contains no corpus audio, transcripts or annotations: only aggregate results. The
example recording in `examples/` is synthetic speech of a scripted conversation with fictional names.
