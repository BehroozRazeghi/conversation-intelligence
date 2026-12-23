"""Speaker attribution, format round-trips, API response parsing and the streaming simulator, without any model."""
import json

import numpy as np
import pytest

from conversation_intelligence import attribute, formats, registry
from conversation_intelligence.asr import _join_tokens, _split_at_pauses, _spread, parse_deepgram, parse_openai
from conversation_intelligence.audio import RATE, pcm16, resample, to_pcm16
from conversation_intelligence.diarize import channel_diarize, merge, relabel
from conversation_intelligence.models import Segment, Transcript, Turn, Word
from conversation_intelligence.streaming import latency, simulate
from conversation_intelligence.tts import briefing
from conversation_intelligence.extract import extract_rules


def words(text, start, step=0.4):
    return [Word(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(text.split())]


def test_words_are_assigned_to_the_active_speaker():
    segments = [Segment(0, 2, 'S1'), Segment(2, 4, 'S2'), Segment(6, 8, 'S1')]
    turns = attribute.by_words(words('hello there friend', 0.2) + words('hi back', 2.2) + words('later on', 6.1), segments)
    assert [(t.speaker, t.text) for t in turns] == [('S1', 'hello there friend'), ('S2', 'hi back'), ('S1', 'later on')]
    assert turns[0].start == pytest.approx(0.2) and len(turns[0].words) == 3


def test_word_outside_any_segment_goes_to_nearest_speaker_or_unknown():
    segments = [Segment(0, 2, 'S1'), Segment(10, 12, 'S2')]
    labelled = attribute.assign_words([Word('near', 2.3, 2.6), Word('far', 5.8, 6.1), Word('late', 9.2, 9.5)], segments)
    assert [w.speaker for w in labelled] == ['S1', 'unknown', 'S2']


def test_long_pause_starts_a_new_turn():
    turns = attribute.words_to_turns([Word('a', 0, 0.3, 'S1'), Word('b', 0.4, 0.7, 'S1'), Word('c', 5.0, 5.3, 'S1')])
    assert [t.text for t in turns] == ['a b', 'c']


class FakeAsr:
    model, max_chunk = 'fake', 24.0

    def decode(self, samples):
        n = round(len(samples) / RATE)
        return f'{n} seconds', [('x', 0.0, 0.5)]


def test_turn_mode_transcribes_each_merged_segment():
    samples = np.zeros(RATE * 10, np.float32)
    segments = [Segment(0, 2, 'S1'), Segment(2.2, 4, 'S1'), Segment(5, 8, 'S2'), Segment(8.5, 8.6, 'S1')]
    turns = attribute.by_turns(samples, segments, FakeAsr(), pad=0.0)
    assert [(t.speaker, t.text) for t in turns] == [('S1', '4 seconds'), ('S2', '3 seconds')]


def test_merge_and_relabel():
    merged = merge([Segment(0, 1, 'b'), Segment(1.1, 2, 'b'), Segment(1.5, 3, 'a'), Segment(5, 6, 'b')], gap=0.2)
    assert merged == [Segment(0, 2, 'b'), Segment(1.5, 3, 'a'), Segment(5, 6, 'b')]
    assert [s.speaker for s in relabel(merged)] == ['S1', 'S2', 'S1']


def test_channel_diarization_finds_who_speaks_on_which_channel():
    rng = np.random.default_rng(0)
    left, right = rng.normal(0, 0.001, RATE * 6).astype(np.float32), rng.normal(0, 0.001, RATE * 6).astype(np.float32)
    left[RATE:2 * RATE] += 0.3 * np.sin(np.arange(RATE) * 0.2).astype(np.float32)
    right[3 * RATE:5 * RATE] += 0.3 * np.sin(np.arange(2 * RATE) * 0.2).astype(np.float32)
    segments = channel_diarize([left, right], ['agent', 'customer'])
    assert [(s.speaker, round(s.start), round(s.end)) for s in segments] == [('agent', 1, 2), ('customer', 3, 5)]


def test_token_joining_and_time_interpolation():
    joined = _join_tokens([' He', 'llo', ' wor', 'ld', '.'], [0.1, 0.2, 0.5, 0.6, 0.7], 1.0)
    assert [(w, s) for w, s, _ in joined] == [('Hello', 0.1), ('world.', 0.5)] and joined[0][2] == 0.5
    spread = _spread('a bb cccc', 10.0, 20.0)
    assert spread[0][1] == 10.0 and spread[-1][2] == pytest.approx(20.0) and spread[2][2] - spread[2][1] > spread[0][2] - spread[0][1]


def test_long_regions_are_split_at_the_quietest_point():
    samples = np.ones(RATE * 30, np.float32) * 0.2
    samples[RATE * 14:RATE * 14 + 1600] = 0.0
    parts = _split_at_pauses(samples, 0.0, 30.0, 20.0)
    assert len(parts) == 2 and 14.0 <= parts[0][1] <= 14.1 and parts[1] == (parts[0][1], 30.0)


def test_deepgram_and_openai_responses_are_parsed():
    payload = {'results': {'channels': [{'alternatives': [{'words': [
        {'word': 'hello', 'punctuated_word': 'Hello,', 'start': 0.1, 'end': 0.4, 'speaker': 0},
        {'word': 'hi', 'punctuated_word': 'Hi.', 'start': 0.9, 'end': 1.1, 'speaker': 1}]}]}]}}
    parsed, labelled = parse_deepgram(payload)
    assert labelled and [(w.text, w.speaker) for w in parsed] == [('Hello,', 'S1'), ('Hi.', 'S2')]
    assert parse_deepgram({}) == ([], False)
    timed, exact = parse_openai({'words': [{'word': ' Hello', 'start': 0.0, 'end': 0.3}]}, 1.0)
    assert exact and timed[0].text == 'Hello'
    rough, exact = parse_openai({'segments': [{'text': 'two words', 'start': 2.0, 'end': 4.0}]}, 4.0)
    assert not exact and [w.start for w in rough] == [2.0, 2.8]


def test_pcm_round_trip_and_resampling():
    x = np.linspace(-1, 1, 1000, dtype=np.float32)
    assert np.abs(pcm16(to_pcm16(x)) - x).max() < 1e-3
    assert len(resample(np.zeros(8000, np.float32), 8000)) == 16000


def test_subtitle_and_rttm_round_trip(tmp_path, transcript):
    path = tmp_path / 'meeting.srt'
    path.write_text(formats.to_srt(transcript))
    again = formats.load_transcript(path)
    assert [(t.speaker, t.text) for t in again.turns] == [(t.speaker, t.text) for t in transcript.turns]
    vtt = tmp_path / 'meeting.vtt'
    vtt.write_text(formats.to_srt(transcript, vtt=True))
    assert len(formats.load_transcript(vtt).turns) == len(transcript.turns)
    rttm = tmp_path / 'meeting.rttm'
    rttm.write_text(formats.to_rttm(transcript.segments(), 'meeting'))
    assert [(s.speaker, round(s.start, 2)) for s in formats.read_rttm(rttm)] == [(t.speaker, round(t.start, 2)) for t in transcript.turns]
    js = tmp_path / 'meeting.json'
    js.write_text(json.dumps(transcript.to_dict()))
    assert formats.load_transcript(js).text() == transcript.text()


class FakeStream:
    """Emits a partial after every block and a final at the end; each block 'costs' no real time."""
    name = 'fake'

    def __init__(self):
        self.n = 0

    def accept(self, samples):
        self.n += 1
        return [{'type': 'partial', 'text': f'word{self.n}', 'start': 0.0, 'end': self.n * 0.1}] if self.n >= 3 else []

    def finish(self):
        return [{'type': 'final', 'text': 'all words', 'start': 0.0, 'end': self.n * 0.1}]


def test_stream_simulation_reports_when_text_would_appear():
    run = simulate(FakeStream(), np.zeros(RATE, np.float32), chunk_seconds=0.1)
    partials = [e for e in run['events'] if e['type'] == 'partial']
    assert partials[0]['shown'] == pytest.approx(0.3, abs=0.02) and run['text'] == 'all words'
    lat = latency(run, speech_start=0.1, speech_end=0.9)
    assert lat['first_word'] == pytest.approx(0.2, abs=0.02) and lat['final'] == pytest.approx(0.1, abs=0.03)


def test_registry_reports_missing_models_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setenv('CONVO_MODELS', str(tmp_path))
    assert not registry.is_installed('silero-vad')
    with pytest.raises(FileNotFoundError, match='convo models download'):
        registry.resolve('silero-vad', fetch=False)
    (tmp_path / 'silero_vad.onnx').write_bytes(b'x')
    assert registry.resolve('silero-vad', fetch=False).endswith('silero_vad.onnx')
    with pytest.raises(KeyError):
        registry.resolve('no-such-model')
    assert {e['kind'] for e in registry.CATALOG.values()} >= {'asr', 'streaming', 'vad', 'segmentation', 'embedding', 'tts'}
    assert all(registry.CATALOG[name]['kind'] == kind for kind, name in registry.DEFAULTS.items())


def test_briefing_reads_the_record(transcript):
    text = briefing(extract_rules(transcript), 'Product sync')
    assert text.startswith('Product sync.') and 'action items.' in text and 'Tom:' in text and 'due Wednesday' in text
