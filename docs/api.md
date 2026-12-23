# HTTP API

Start the server with `convo serve` (or the Docker image) and open `http://127.0.0.1:8000/` for the web UI.
Interactive API documentation is served at `/docs`. All routes below except `/` and `/health` require
`Authorization: Bearer <key>` when `CONVO_API_KEY` is set.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Version, installed models, whether a language model is configured |
| POST | `/v1/meetings` | Upload audio or a transcript; returns `202` and a meeting id |
| GET | `/v1/meetings` | List meetings, newest first |
| GET | `/v1/meetings/{id}` | Status, transcript and record |
| PATCH | `/v1/meetings/{id}` | Rename the meeting or its speakers |
| DELETE | `/v1/meetings/{id}` | Delete the meeting folder, including audio |
| POST | `/v1/meetings/{id}/extract` | Re-run record extraction with another back end |
| GET | `/v1/meetings/{id}/export?format=` | `md`, `srt`, `vtt`, `rttm`, `json`, `search` |
| GET | `/v1/meetings/{id}/audio` | The stored audio |
| GET | `/v1/meetings/{id}/briefing` | The record read aloud (WAV) |
| WS | `/ws/transcribe?mode=` | Live transcription, `streaming` or `chunked` |

## Upload and poll

```bash
curl -s -F file=@examples/product-sync.flac -F speakers=3 http://127.0.0.1:8000/v1/meetings
# {"id": "20261222-1a2b3c4d", "status": "processing"}

curl -s http://127.0.0.1:8000/v1/meetings/20261222-1a2b3c4d | python -m json.tool | head
```

Form fields: `file` (required; audio, or `.json`, `.srt`, `.vtt`, `.txt` transcript), `title`, `speakers`
(number of speakers if known), `diarizer` (`local`, `pyannote`, `channels`, `asr`, `none`), `mode` (`words`,
`turns`), `extract` (`auto`, `rules`, `anthropic`, `openai`, `none`), `redact` (`true` masks e-mail addresses,
phone and card numbers before extraction), `keep_audio` (default `true`).

Processing runs in the background, one meeting at a time. `status` moves through `processing`, `extracting`
and `done`; on error it is `failed` and `error` holds the reason.

## Meeting object

```json
{
  "id": "20261222-1a2b3c4d", "title": "product-sync", "status": "done", "duration": 74.3,
  "speakers": ["S1", "S2", "S3"], "backend": "rules", "has_audio": true,
  "timings": {"diarization": 6.3, "asr": 6.4, "extraction": 0.01, "audio_seconds": 74.3, "total": 12.8},
  "transcript": {"duration": 74.3, "turns": [{"speaker": "S1", "start": 0.6, "end": 7.9, "text": "...", "words": []}]},
  "record": {
    "summary": "...",
    "decisions": [{"text": "...", "evidence": [{"turn": 3, "quote": "...", "speaker": "S1", "start": 21.4}]}],
    "action_items": [{"task": "...", "owner": "S2", "due": "Wednesday", "evidence": []}],
    "open_questions": [], "backend": "rules", "model": "", "dropped": 0, "usage": {}
  }
}
```

`evidence.turn` is an index into `transcript.turns`; `start` is the time of that turn in seconds, so a client
can jump to the place in the audio. `dropped` counts items a language model returned whose quotes could not be
found in the transcript.

## Rename speakers

```bash
curl -s -X PATCH http://127.0.0.1:8000/v1/meetings/$ID -H 'Content-Type: application/json' \
  -d '{"speakers": {"S1": "Maya", "S2": "Tom", "S3": "Priya"}}'
```

Names are replaced in the transcript, in action-item owners and in the evidence.

## Live transcription

Connect to `ws://host/ws/transcribe?mode=streaming` (add `&key=` when a key is set). Send binary frames of
16 kHz mono 16-bit little-endian PCM, any frame length; send the text message `end` to flush. The server sends
JSON messages:

```json
{"type": "ready", "mode": "streaming", "model": "streaming/zipformer-en-streaming", "sample_rate": 16000}
{"type": "partial", "text": "let's go with web", "start": 0.0, "end": 1.7}
{"type": "final", "text": "let's go with web only on thursday", "start": 0.0, "end": 3.9}
{"type": "end"}
```

`partial` replaces the previous partial; `final` closes a phrase. `mode=chunked` sends only `final` messages,
one per phrase after each pause. Live audio is not stored.
