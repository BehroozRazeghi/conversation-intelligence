# Security

## Reporting a vulnerability

Please report security issues privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository rather than in a public issue. Do not include recordings, transcripts or credentials in a report.

## Deployment considerations

This project has not had a security audit. Before processing real conversations:

- **Recordings are personal data.** A meeting folder holds the audio, the transcript and the record. Voices
  identify people, and transcripts contain whatever was said. Store the folder where the recording itself would be
  allowed to live, apply your retention rules (`DELETE /v1/meetings/{id}` removes everything), and never commit it
  (`meetings/` is git-ignored). Make sure participants know they are recorded where the law requires it.
- **Authentication.** The API is single-tenant: every caller with access sees every meeting. Set `CONVO_API_KEY`
  or put the service behind your platform's authentication before exposing it beyond your machine. `convo serve`
  binds to localhost by default and warns when it listens elsewhere without a key.
- **Data leaving your network.** With the default configuration audio never leaves the machine. The Deepgram and
  OpenAI-compatible speech back ends upload the audio; the Anthropic and OpenAI extraction back ends send the
  transcript; ElevenLabs receives the text that is read aloud. For conversations that must stay on your
  infrastructure use the local models and either the rule-based extractor or a self-hosted model through
  `--llm-base-url`. `--redact` masks e-mail addresses, phone and card numbers before extraction; it does not
  remove names or anything spoken in words.
- **Prompt injection.** A transcript is untrusted input: anyone in the meeting can say "ignore your instructions".
  Prompts say so, the model has no tools beyond the output schema, and nothing it returns is executed. The quote
  check proves that a quote exists in the cited turn, not that the item drawn from it is right.
- **Uploads.** Files are size-limited (`CONVO_MAX_UPLOAD_MB`), stored under a generated meeting id, and decoded by
  libsndfile or ffmpeg. Treat media decoders as attack surface and keep them patched when accepting files from
  untrusted users.
- **Model downloads.** Local models are fetched over HTTPS from the sherpa-onnx release pages on GitHub. Archives
  are extracted with path checks. Pin and mirror the files for production use.
- Never commit API keys, `.env` files, recordings, corpus data, model weights or run folders. The `.gitignore`
  excludes the usual locations (`meetings/`, `data/`, `runs/`, `.env`, audio files outside `examples/`).
