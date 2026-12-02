import urllib.error
from datetime import datetime

import pytest

from local_pipeline import local_llm, voiceprint

MORNING = datetime(2026, 12, 2, 6, 30)
EVENING = datetime(2026, 12, 2, 21, 0)


# ---------------------------------------------------------------- decide
@pytest.mark.parametrize('voice,kind,start,bucket', [
    ('others', None, MORNING, 'v'),
    ('solo', 'journal', EVENING, 'j'),
    ('solo', 'dream', MORNING, 'd'),
    ('solo', 'dream', EVENING, None),          # a "dream" at 9pm -> ask
    ('solo', 'conversation', MORNING, None),   # one voice that reads like a call -> ask
    (None, 'dream', MORNING, None),            # voice unknown -> never auto-file
])
def test_decide(voice, kind, start, bucket):
    assert local_llm.decide(voice, kind, start)[0] == bucket


# ---------------------------------------------------------------- summarizer
LONG = 'so today I went to work and ' * 20


def test_summary_skips_short_entries():
    assert local_llm.summarize_journal('short entry', MORNING) == ''


def test_summary_temperature_ladder(monkeypatch):
    monkeypatch.setattr(local_llm, 'ensure_ollama', lambda: None)
    temps = []

    def gen(model, prompt, schema, options, timeout):
        temps.append(options['temperature'])
        if len(temps) < 3:       # the model loops twice, Ollama aborts with a 500
            raise urllib.error.HTTPError('u', 500, 'token repeat limit reached', {}, None)
        return {'gist': 'Work was long.', 'points': ['- Finish the report', '']}
    monkeypatch.setattr(local_llm, '_generate', gen)
    assert local_llm.summarize_journal(LONG, MORNING) == 'Work was long.\n\n• Finish the report'
    assert temps == [0.2, 0.5, 0.8]


def test_summary_none_when_ollama_down(monkeypatch):
    monkeypatch.setattr(local_llm, 'ensure_ollama', lambda: None)
    monkeypatch.setattr(local_llm, '_generate', lambda *a, **k: (_ for _ in ()).throw(ConnectionRefusedError()))
    assert local_llm.summarize_journal(LONG, MORNING) is None


def test_low_confidence_label_becomes_unclear(monkeypatch):
    monkeypatch.setattr(local_llm, 'ensure_ollama', lambda: None)
    monkeypatch.setattr(local_llm, '_generate', lambda *a, **k: {'reason': 'r', 'kind': 'dream', 'sure': 'low'})
    assert local_llm.classify('I was flying', MORNING) == 'unclear'


def test_name_fixes(monkeypatch):
    monkeypatch.setattr(local_llm, 'NAME_FIXES', [(r'\b(?:Jon|Jonn)\b', 'John')])
    assert local_llm.fix_names('Jon and Jonn') == 'John and John'


# ---------------------------------------------------------------- voiceprint
ME, OTHER, MID = [1.0, 0.0], [0.0, 1.0], [0.76, 0.65]   # MID scores 0.76: between "other" (<0.72) and "me" (>=0.80)
SEC = voiceprint.SAMPLE_RATE * 2          # each fake window = 2 s of speech


def trained(tmp_path, windows):
    vp = voiceprint.Voiceprint(tmp_path / 'vp.json', embed=lambda s: windows)
    vp.sum = ME
    vp.files = ['a', 'b', 'c']
    vp.self_scores = [0.95] * 20
    return vp


def test_voiceprint_solo_and_others(tmp_path):
    assert trained(tmp_path, [(SEC, ME)] * 5).check(None)[0] == 'solo'
    assert trained(tmp_path, [(SEC, ME)] * 3 + [(SEC, OTHER)] * 2).check(None)[0] == 'others'


def test_voiceprint_grey_zone_is_unsure(tmp_path):
    # 2 s clearly me, 8 s in the grey zone: only a fifth of the speech is readable.
    # The original compared samples with seconds here, so this came back 'solo'.
    verdict, why = trained(tmp_path, [(SEC, ME)] + [(SEC, MID)] * 4).check(None)
    assert verdict is None and why == 'voices unclear'


def test_voiceprint_needs_enough_speech(tmp_path):
    assert trained(tmp_path, [(SEC, ME)]).check(None) == (None, 'too little speech to tell whose voice')


def test_voiceprint_learning_rejects_background_voices(tmp_path):
    vp = trained(tmp_path, [(SEC, ME), (SEC, ME), (SEC, OTHER)])
    vp.learn('d', None)
    assert vp.sum == [2.0, 0.0]          # the other voice never entered the print
