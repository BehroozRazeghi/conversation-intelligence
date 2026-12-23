import importlib.util
import io
import urllib.error
from pathlib import Path

import pytest

from conversation_intelligence import diarize, pipeline
from conversation_intelligence.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_threshold_default_is_the_same_everywhere(capsys):
    assert diarize.DEFAULT_THRESHOLD == pipeline.Options().threshold == 0.9
    with pytest.raises(SystemExit):
        main(['process', '-h'])
    assert 'default: 0.9' in ' '.join(capsys.readouterr().out.split())


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'benchmarks' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ami_download_retries_when_the_mirror_is_busy(tmp_path, monkeypatch):
    prepare = load_script('ami_prepare')
    calls = {'n': 0}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(url, timeout):
        calls['n'] += 1
        if calls['n'] < 3:
            raise urllib.error.HTTPError(url, 503, 'Service Unavailable', {}, None)
        return Response(b'RIFF-audio')
    monkeypatch.setattr(prepare.urllib.request, 'urlopen', fake_urlopen)
    monkeypatch.setattr(prepare.time, 'sleep', lambda s: None)
    target = tmp_path / 'headset.wav'
    prepare.download('https://example.invalid/a.wav', target, attempts=5, wait=0)
    assert target.read_bytes() == b'RIFF-audio' and calls['n'] == 3 and not target.with_suffix('.part').exists()

    def not_found(url, timeout):
        raise urllib.error.HTTPError(url, 404, 'Not Found', {}, None)
    monkeypatch.setattr(prepare.urllib.request, 'urlopen', not_found)
    with pytest.raises(urllib.error.HTTPError):
        prepare.download('https://example.invalid/b.wav', tmp_path / 'b.wav', attempts=5, wait=0)
