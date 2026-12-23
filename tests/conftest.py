import json
from pathlib import Path

import pytest

from conversation_intelligence.formats import load_transcript
from conversation_intelligence.llm import Usage

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples' / 'product-sync.txt'


@pytest.fixture()
def transcript():
    return load_transcript(EXAMPLE)


class FakeLLM:
    """Returns queued structured replies and records the prompts it was given."""
    provider, model = 'fake', 'fake-1'

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def structured(self, system, user, schema):
        self.calls.append((system, user, schema))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(system, user)
        return json.loads(json.dumps(reply)), Usage(100, 20)


@pytest.fixture()
def fake_llm():
    return FakeLLM
