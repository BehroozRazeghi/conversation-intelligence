# SPDX-License-Identifier: Apache-2.0
"""HTTP API and web UI.

    GET    /                              web UI
    GET    /health                        liveness, version, which backends are available
    POST   /v1/meetings                   upload audio or a transcript (multipart); processing runs in the background
    GET    /v1/meetings                   list meetings
    GET    /v1/meetings/{id}              status, transcript and record
    PATCH  /v1/meetings/{id}              rename the meeting or its speakers
    DELETE /v1/meetings/{id}              delete the meeting and its audio
    POST   /v1/meetings/{id}/extract      re-run record extraction (for example with another backend)
    GET    /v1/meetings/{id}/export       ?format=md|srt|vtt|rttm|json|search
    GET    /v1/meetings/{id}/audio        the stored audio
    GET    /v1/meetings/{id}/briefing     the record read aloud (WAV)
    WS     /ws/transcribe                 live transcription: send 16 kHz mono 16-bit PCM frames, receive JSON events

Security model: set ``CONVO_API_KEY`` to require ``Authorization: Bearer <key>`` on every route except the
UI page and /health (WebSocket: ``?key=``). Without it the server trusts its network, so bind it to
localhost or put it behind an authenticating proxy. Uploads are limited to ``CONVO_MAX_UPLOAD_MB`` (500).
"""
from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, formats, pipeline
from .store import MeetingStore

WEB = Path(__file__).parent / 'web' / 'index.html'
AUDIO_SUFFIXES = {'.wav', '.flac', '.ogg', '.mp3', '.m4a', '.mp4', '.webm', '.opus', '.aac'}
TEXT_SUFFIXES = {'.json', '.srt', '.vtt', '.txt'}


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Patch(_Strict):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    speakers: dict[str, str] | None = Field(default=None, max_length=50)


class ExtractRequest(_Strict):
    backend: Literal['auto', 'rules', 'anthropic', 'openai'] = 'auto'
    redact: bool = False


def create_app(store: MeetingStore | None = None, defaults: pipeline.Options | None = None) -> FastAPI:
    app = FastAPI(title='Conversation Intelligence', version=__version__)
    store = store or MeetingStore(os.environ.get('CONVO_DATA', 'meetings'))
    defaults = defaults or pipeline.Options()
    workers = ThreadPoolExecutor(max_workers=1, thread_name_prefix='convo')      # one meeting at a time: the models use every core
    live_lock = threading.Lock()
    max_bytes = int(float(os.environ.get('CONVO_MAX_UPLOAD_MB', '500')) * 1024 * 1024)

    def authorized(key: str | None) -> bool:
        expected = os.environ.get('CONVO_API_KEY')
        return not expected or (key is not None and hmac.compare_digest(key.encode(), expected.encode()))

    def auth(authorization: str | None = Header(default=None)) -> None:
        if not authorized(authorization[7:] if authorization and authorization.lower().startswith('bearer ') else None):
            raise HTTPException(401, 'Missing or invalid API key')

    def meta_or_404(meeting_id: str) -> dict:
        try:
            return store.meta(meeting_id)
        except KeyError:
            raise HTTPException(404, 'No such meeting') from None

    def run(meeting_id: str, path: Path, is_audio: bool, options: pipeline.Options, keep_audio: bool) -> None:
        try:
            began = time.perf_counter()
            if is_audio:
                result = pipeline.transcribe(path, options)
                transcript, timings = result.transcript, result.timings
            else:
                transcript, timings = formats.load_transcript(path), {}
            store.save(meeting_id, transcript=transcript)
            store.update(meeting_id, status='extracting', duration=transcript.duration, speakers=transcript.speakers())
            record, info = pipeline.analyze(transcript, options)
            timings.update(info, total=time.perf_counter() - began)
            store.save(meeting_id, record=record)
            store.update(meeting_id, status='done', timings=timings, backend=record.backend if record else None)
        except Exception as e:                                  # surfaced to the client through the meeting status
            store.update(meeting_id, status='failed', error=f'{type(e).__name__}: {e}'[:500])
        finally:
            if not (is_audio and keep_audio):
                path.unlink(missing_ok=True)

    @app.get('/', response_class=HTMLResponse)
    def ui() -> str:
        return WEB.read_text(encoding='utf-8')

    @app.get('/health')
    def health() -> dict:
        from . import registry
        from .llm import anthropic_credentials_available
        return {'status': 'ok', 'version': __version__, 'auth_required': bool(os.environ.get('CONVO_API_KEY')),
                'models': {name: registry.is_installed(name) for name in registry.CATALOG},
                'llm': bool(anthropic_credentials_available() or os.environ.get('OPENAI_API_KEY') or defaults.llm_base_url),
                'defaults': {'asr': defaults.asr, 'diarizer': defaults.diarizer, 'mode': defaults.mode, 'extract': defaults.extract}}

    @app.post('/v1/meetings', status_code=202, dependencies=[Depends(auth)])
    async def create(file: UploadFile = File(...), title: str = Form(default='', max_length=200),
                     speakers: int | None = Form(default=None, ge=1, le=20),
                     diarizer: Literal['local', 'pyannote', 'channels', 'asr', 'none'] | None = Form(default=None),
                     mode: Literal['words', 'turns'] | None = Form(default=None),
                     extract: Literal['auto', 'rules', 'anthropic', 'openai', 'none'] | None = Form(default=None),
                     redact: bool = Form(default=False), keep_audio: bool = Form(default=True)) -> dict:
        suffix = Path(file.filename or '').suffix.lower()
        if suffix not in AUDIO_SUFFIXES | TEXT_SUFFIXES:
            raise HTTPException(415, f'Unsupported file type {suffix or "(none)"}; send audio or a .json/.srt/.vtt/.txt transcript')
        is_audio = suffix in AUDIO_SUFFIXES
        meeting_id = store.create(title or Path(file.filename or 'meeting').stem, source=file.filename, kind='audio' if is_audio else 'transcript')
        path = store.audio_path(meeting_id, suffix) if is_audio else store.root / meeting_id / f'upload{suffix}'
        size = 0
        with open(path, 'wb') as out:
            while block := await file.read(1 << 20):
                size += len(block)
                if size > max_bytes:
                    out.close()
                    store.delete(meeting_id)
                    raise HTTPException(413, 'Upload too large')
                out.write(block)
        options = pipeline.Options(**{**defaults.__dict__, 'speakers': speakers, 'redact': redact,
                                      **{k: v for k, v in (('diarizer', diarizer), ('mode', mode), ('extract', extract)) if v}})
        workers.submit(run, meeting_id, path, is_audio, options, keep_audio)
        return {'id': meeting_id, 'status': 'processing'}

    @app.get('/v1/meetings', dependencies=[Depends(auth)])
    def list_meetings() -> dict:
        return {'meetings': store.list()}

    @app.get('/v1/meetings/{meeting_id}', dependencies=[Depends(auth)])
    def get(meeting_id: str) -> dict:
        meta = meta_or_404(meeting_id)
        transcript, record = store.transcript(meeting_id), store.record(meeting_id)
        return {**meta, 'has_audio': store.audio_path(meeting_id) is not None,
                'transcript': transcript.to_dict() if transcript else None, 'record': record.to_dict() if record else None}

    @app.patch('/v1/meetings/{meeting_id}', dependencies=[Depends(auth)])
    def patch(meeting_id: str, body: Patch) -> dict:
        meta_or_404(meeting_id)
        if body.speakers:
            transcript, record = store.transcript(meeting_id), store.record(meeting_id)
            if transcript:
                transcript.rename_speakers(body.speakers)
                if record:
                    for item in record.action_items:
                        item.owner = body.speakers.get(item.owner, item.owner)
                    for group in (record.decisions, record.action_items, record.open_questions):
                        for item in group:
                            for e in item.evidence:
                                e.speaker = body.speakers.get(e.speaker, e.speaker)
                store.save(meeting_id, transcript=transcript, record=record)
                store.update(meeting_id, speakers=transcript.speakers())
        if body.title:
            store.update(meeting_id, title=body.title)
        return get(meeting_id)

    @app.delete('/v1/meetings/{meeting_id}', status_code=204, dependencies=[Depends(auth)])
    def delete(meeting_id: str) -> Response:
        meta_or_404(meeting_id)
        store.delete(meeting_id)
        return Response(status_code=204)

    @app.post('/v1/meetings/{meeting_id}/extract', dependencies=[Depends(auth)])
    def re_extract(meeting_id: str, body: ExtractRequest) -> dict:
        meta_or_404(meeting_id)
        transcript = store.transcript(meeting_id)
        if transcript is None:
            raise HTTPException(409, 'The meeting has no transcript yet')
        options = pipeline.Options(**{**defaults.__dict__, 'extract': body.backend, 'redact': body.redact})
        try:
            record, _ = pipeline.analyze(transcript, options)
        except RuntimeError as e:
            raise HTTPException(503, str(e)) from None
        store.save(meeting_id, record=record)
        store.update(meeting_id, backend=record.backend)
        return record.to_dict()

    @app.get('/v1/meetings/{meeting_id}/export', dependencies=[Depends(auth)])
    def export(meeting_id: str, format: Literal['md', 'srt', 'vtt', 'rttm', 'json', 'search'] = 'md') -> Response:
        meta = meta_or_404(meeting_id)
        transcript, record = store.transcript(meeting_id), store.record(meeting_id)
        if transcript is None:
            raise HTTPException(409, 'The meeting has no transcript yet')
        if format == 'md':
            return PlainTextResponse(formats.to_markdown(transcript, record, meta.get('title', 'Meeting')), media_type='text/markdown')
        if format in ('srt', 'vtt'):
            return PlainTextResponse(formats.to_srt(transcript, vtt=format == 'vtt'))
        if format == 'rttm':
            return PlainTextResponse(formats.to_rttm(transcript.segments(), meeting_id))
        if format == 'search':
            lines = formats.to_search_records(meeting_id, meta.get('title', meeting_id), transcript, record)
            return PlainTextResponse('\n'.join(json.dumps(r) for r in lines) + '\n', media_type='application/x-ndjson')
        return Response(json.dumps({'meeting': meta, 'transcript': transcript.to_dict(), 'record': record.to_dict() if record else None}),
                        media_type='application/json')

    @app.get('/v1/meetings/{meeting_id}/audio', dependencies=[Depends(auth)])
    def audio(meeting_id: str) -> FileResponse:
        meta_or_404(meeting_id)
        path = store.audio_path(meeting_id)
        if path is None:
            raise HTTPException(404, 'No audio stored for this meeting')
        return FileResponse(path)

    @app.get('/v1/meetings/{meeting_id}/briefing', dependencies=[Depends(auth)])
    def briefing(meeting_id: str) -> Response:
        meta = meta_or_404(meeting_id)
        record = store.record(meeting_id)
        if record is None:
            raise HTTPException(409, 'The meeting has no record yet')
        from . import tts
        try:
            voice = pipeline._cached(('tts',), lambda: tts.make_tts(os.environ.get('CONVO_TTS', 'piper')))
        except (RuntimeError, FileNotFoundError) as e:
            raise HTTPException(503, str(e)) from None
        speech = tts.speak(voice, tts.briefing(record, meta.get('title', '')))
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(speech.rate)
            from .audio import to_pcm16
            w.writeframes(to_pcm16(speech.samples))
        return Response(buffer.getvalue(), media_type='audio/wav',
                        headers={'X-First-Audio-Seconds': f'{speech.first_audio_seconds:.3f}'})

    @app.websocket('/ws/transcribe')
    async def live(ws: WebSocket, mode: str = Query(default='streaming'), key: str | None = Query(default=None)) -> None:
        if not authorized(key):
            await ws.close(code=4401)
            return
        await ws.accept()
        from .audio import pcm16
        from .streaming import ChunkedTranscriber, StreamingTranscriber
        loop = asyncio.get_running_loop()
        try:
            transcriber = await loop.run_in_executor(None, lambda: ChunkedTranscriber() if mode == 'chunked' else StreamingTranscriber())
        except Exception as e:
            await ws.send_json({'type': 'error', 'message': f'{type(e).__name__}: {e}'[:300]})
            await ws.close()
            return
        await ws.send_json({'type': 'ready', 'mode': mode, 'model': transcriber.name, 'sample_rate': 16000})

        def step(data: bytes | None) -> list[dict]:
            with live_lock:                                   # one block at a time: a recognizer already uses the available cores
                return transcriber.finish() if data is None else transcriber.accept(pcm16(data))
        try:
            while True:
                message = await ws.receive()
                if message['type'] == 'websocket.disconnect':
                    break
                if message.get('bytes'):
                    events = await loop.run_in_executor(None, step, message['bytes'])
                elif (message.get('text') or '').strip().lower() in ('end', 'stop'):
                    events = await loop.run_in_executor(None, step, None)
                    events.append({'type': 'end'})
                else:
                    continue
                for event in events:
                    await ws.send_json(event)
        except WebSocketDisconnect:
            pass

    return app


def app_from_env() -> FastAPI:
    """Entry point for ``uvicorn conversation_intelligence.api:app_from_env --factory``."""
    options = pipeline.Options(asr=os.environ.get('CONVO_ASR', 'local'), asr_model=os.environ.get('CONVO_ASR_MODEL'),
                               diarizer=os.environ.get('CONVO_DIARIZER', 'local'), extract=os.environ.get('CONVO_EXTRACT', 'auto'),
                               llm_base_url=os.environ.get('CONVO_LLM_BASE_URL'))
    return create_app(defaults=options)
