import json
import time

import pytest

fastapi = pytest.importorskip('fastapi')
from fastapi.testclient import TestClient  # noqa: E402

from conversation_intelligence import pipeline  # noqa: E402
from conversation_intelligence.api import create_app  # noqa: E402
from conversation_intelligence.cli import main  # noqa: E402
from conversation_intelligence.formats import load_transcript  # noqa: E402
from conversation_intelligence.store import MeetingStore  # noqa: E402

from conftest import EXAMPLE  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.delenv('CONVO_API_KEY', raising=False)
    return TestClient(create_app(MeetingStore(tmp_path / 'meetings'), pipeline.Options(extract='rules')))


def wait(client, meeting_id):
    for _ in range(100):
        body = client.get(f'/v1/meetings/{meeting_id}').json()
        if body['status'] in ('done', 'failed'):
            return body
        time.sleep(0.05)
    raise AssertionError('processing did not finish')


def upload(client, name='sync.txt', data=None, **form):
    return client.post('/v1/meetings', files={'file': (name, data or EXAMPLE.read_bytes())}, data=form)


def test_transcript_upload_produces_record_and_exports(client):
    r = upload(client, title='Product sync')
    assert r.status_code == 202
    body = wait(client, r.json()['id'])
    assert body['status'] == 'done' and body['title'] == 'Product sync' and body['speakers'] == ['Maya', 'Tom', 'Priya']
    assert body['record']['action_items'] and body['record']['backend'] == 'rules' and not body['has_audio']
    mid = body['id']
    assert '## Action items' in client.get(f'/v1/meetings/{mid}/export?format=md').text
    assert client.get(f'/v1/meetings/{mid}/export?format=srt').text.startswith('1\n00:00:00,000')
    lines = client.get(f'/v1/meetings/{mid}/export?format=search').text.strip().splitlines()
    assert json.loads(lines[0])['title'].startswith('Product sync')
    assert client.get(f'/v1/meetings/{mid}/audio').status_code == 404
    assert [m['id'] for m in client.get('/v1/meetings').json()['meetings']] == [mid]


def test_rename_speakers_updates_transcript_and_record(client):
    mid = wait(client, upload(client).json()['id'])['id']
    body = client.patch(f'/v1/meetings/{mid}', json={'speakers': {'Tom': 'Tom Berger'}, 'title': 'Renamed'}).json()
    assert body['title'] == 'Renamed' and 'Tom Berger' in body['speakers']
    assert any(a['owner'] == 'Tom Berger' for a in body['record']['action_items'])
    assert client.patch(f'/v1/meetings/{mid}', json={'unknown': 1}).status_code == 422


def test_audio_upload_runs_the_speech_pipeline(client, monkeypatch, tmp_path):
    seen = {}

    def fake_transcribe(path, options):
        seen.update(path=str(path), speakers=options.speakers, diarizer=options.diarizer)
        return pipeline.Result(load_transcript(EXAMPLE), None, {'asr': 1.0, 'audio_seconds': 100.0})
    monkeypatch.setattr(pipeline, 'transcribe', fake_transcribe)
    r = upload(client, 'call.wav', b'RIFF....', speakers='3', diarizer='channels')
    body = wait(client, r.json()['id'])
    assert body['status'] == 'done' and seen['speakers'] == 3 and seen['diarizer'] == 'channels' and body['has_audio']
    assert client.get(f"/v1/meetings/{body['id']}/audio").content == b'RIFF....'
    assert client.delete(f"/v1/meetings/{body['id']}").status_code == 204
    assert client.get(f"/v1/meetings/{body['id']}").status_code == 404


def test_failures_are_reported_in_the_meeting_status(client, monkeypatch):
    def broken(path, options):
        raise RuntimeError('model missing')
    monkeypatch.setattr(pipeline, 'transcribe', broken)
    body = wait(client, upload(client, 'call.wav', b'x').json()['id'])
    assert body['status'] == 'failed' and 'model missing' in body['error']


def test_rejects_unknown_types_bad_ids_and_large_uploads(client, monkeypatch, tmp_path):
    assert upload(client, 'notes.pdf', b'%PDF').status_code == 415
    assert client.get('/v1/meetings/..%2F..%2Fetc').status_code == 404
    assert client.get('/v1/meetings/nope').status_code == 404
    monkeypatch.setenv('CONVO_MAX_UPLOAD_MB', '0.001')
    small = TestClient(create_app(MeetingStore(tmp_path / 'small')))
    assert upload(small, 'big.wav', b'x' * 5000).status_code == 413
    assert small.get('/v1/meetings').json()['meetings'] == []


def test_api_key_is_enforced_when_set(client, monkeypatch):
    monkeypatch.setenv('CONVO_API_KEY', 'secret')
    assert client.get('/v1/meetings').status_code == 401
    assert client.get('/v1/meetings', headers={'Authorization': 'Bearer wrong'}).status_code == 401
    assert client.get('/v1/meetings', headers={'Authorization': 'Bearer secret'}).status_code == 200
    assert client.get('/health').json()['auth_required'] is True
    assert 'Conversation Intelligence' in client.get('/').text
    with pytest.raises(Exception):
        with client.websocket_connect('/ws/transcribe'):
            pass


def test_re_extract_and_health(client):
    mid = wait(client, upload(client, extract='none').json()['id'])['id']
    assert client.get(f'/v1/meetings/{mid}').json()['record'] is None
    record = client.post(f'/v1/meetings/{mid}/extract', json={'backend': 'rules', 'redact': True}).json()
    assert record['decisions'] and record['backend'] == 'rules'
    health = client.get('/health').json()
    assert health['status'] == 'ok' and 'parakeet-tdt-0.6b-v2' in health['models']


def test_cli_process_extract_export_eval(tmp_path, capsys):
    out = tmp_path / 'out'
    assert main(['process', str(EXAMPLE), '--extract', 'rules', '-o', str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {'transcript.json', 'transcript.srt', 'minutes.md', 'record.json'}
    assert main(['extract', str(out / 'transcript.json'), '--extract', 'rules', '--format', 'json']) == 0
    assert json.loads(capsys.readouterr().out)['action_items']
    assert main(['export', str(out / 'transcript.json'), '--record', str(out / 'record.json'), '--format', 'search']) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[0])['text']
    assert main(['eval', 'wer', str(EXAMPLE), str(out / 'transcript.srt')]) == 0
    assert 'WER 0.0000' in capsys.readouterr().out
    assert main(['eval', 'cpwer', str(EXAMPLE), str(out / 'transcript.json')]) == 0
    assert 'cpWER 0.0000' in capsys.readouterr().out
    assert main(['models']) == 0 and 'parakeet-tdt-0.6b-v2' in capsys.readouterr().out
    assert main(['process', str(tmp_path / 'missing.txt')]) == 1
