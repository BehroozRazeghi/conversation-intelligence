# Deployment

## Local

```bash
pip install "conversation-intelligence[all]"
convo models download          # default models, about 1 GB
convo serve                    # http://127.0.0.1:8000, meetings in ./meetings
```

The server binds to localhost. To reach it from other machines put it behind a reverse proxy with TLS and set
`CONVO_API_KEY`.

## Docker

```bash
docker build -t conversation-intelligence .
docker run --rm -v convo-models:/models conversation-intelligence convo models download
docker run --rm -p 127.0.0.1:8000:8000 -v convo-models:/models -v "$PWD/meetings:/data" \
  -e CONVO_API_KEY=change-me conversation-intelligence
```

The image runs as an unprivileged user, includes ffmpeg for compressed audio, and keeps models and meetings in
two volumes so the container itself is stateless. The image is built and smoke-tested in CI; it was not built in
the environment where the benchmarks ran.

## Sizing

Recognition and diarization are CPU-bound and use the threads they are given (`--threads`, default up to 4).
On the 2-thread machine used for the benchmarks the default models transcribe and diarize several times faster
than real time (see [evaluation.md](evaluation.md) for measured speeds); the server processes one meeting at a
time and queues the rest. Memory: about 1.5 GB peak with the default models loaded. For more throughput run several
replicas on a shared meetings volume, or move recognition to a hosted back end (`CONVO_ASR=deepgram`).

A GPU is not required. The optional pyannote.audio diarizer uses one when present.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `CONVO_DATA` | `meetings` | Folder for stored meetings |
| `CONVO_MODELS` | `~/.cache/conversation-intelligence` | Folder for local models |
| `CONVO_OFFLINE` | unset | `1` forbids model downloads at run time |
| `CONVO_API_KEY` | unset | Require this bearer token |
| `CONVO_MAX_UPLOAD_MB` | `500` | Upload size limit |
| `CONVO_ASR` | `local` | `local`, `deepgram`, `openai` |
| `CONVO_ASR_MODEL` | `parakeet-tdt-0.6b-v2` | Local model name, or the provider's model |
| `CONVO_ASR_BASE_URL` | OpenAI | Base URL for the `openai` speech back end |
| `CONVO_DIARIZER` | `local` | `local`, `pyannote`, `channels`, `asr`, `none` |
| `CONVO_EXTRACT` | `auto` | `auto`, `rules`, `anthropic`, `openai`, `none` |
| `CONVO_LLM_BASE_URL` | unset | OpenAI-compatible server for extraction (vLLM, Ollama, LM Studio) |
| `CONVO_ANTHROPIC_MODEL` | `claude-haiku-5-5` | Anthropic model for extraction |
| `CONVO_OPENAI_MODEL` | unset | Model name on the OpenAI-compatible server |
| `CONVO_TTS` | `piper` | `piper` or `elevenlabs` |
| `DEEPGRAM_API_KEY`, `ELEVENLABS_API_KEY`, `HF_TOKEN` | unset | Credentials for the optional hosted back ends |

Anthropic credentials are read by the SDK: either `ANTHROPIC_API_KEY`, or a profile created with
`ant auth login`. Keep keys in the environment or a secret manager, never in the repository.

## Cloud Run and similar platforms

The container listens on `$PORT`. Mount persistent storage at `/data` and `/models` (or bake the models into a
derived image), give the service at least 2 vCPU and 4 GB, raise the request timeout to cover your longest
upload, and keep the platform's authentication in front of it. WebSockets need session affinity only for the
lifetime of one connection.

## Scope

LiveKit is not integrated. The live path is a plain WebSocket that accepts PCM audio, which is what a LiveKit
agent, a telephony media stream or a browser can all send; room management, turn detection for voice agents
and WebRTC transport are out of scope for this project.
