import os
import sys
import tempfile
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ['DEMO_DATA_DIR'] = tempfile.mkdtemp()   # before demo_app is imported
os.environ.pop('ANTHROPIC_API_KEY', None)


def text_block(text):
    return SimpleNamespace(type='text', text=text)


def tool_block(id_, name, inp):
    return SimpleNamespace(type='tool_use', id=id_, name=name, input=inp)


def response(blocks, stop='end_turn', model='claude-opus-5-5'):
    return SimpleNamespace(content=blocks, stop_reason=stop, model=model,
                           usage=SimpleNamespace(input_tokens=10, output_tokens=5))


class FakeClient:
    """Scripted stand-in for anthropic.Anthropic: returns the queued responses
    in order and records every request it was given."""

    def __init__(self, *responses):
        self.queue = list(responses)
        self.calls = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append({**kw, 'messages': list(kw.get('messages', []))})   # snapshot: the caller keeps appending
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fresh_data(monkeypatch):
    d = tempfile.mkdtemp()
    from message_agent import demo_app
    monkeypatch.setattr(demo_app, 'DATA_DIR', d)
    return d
