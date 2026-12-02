import base64
import hashlib
import hmac
import json
from datetime import timedelta

import pytest
from conftest import FakeClient, response, text_block, tool_block
from werkzeug.datastructures import MultiDict

from message_agent import agent, channels, demo_app


@pytest.fixture(autouse=True)
def _data(fresh_data):
    return fresh_data


def today():
    return agent.now().date().isoformat()


# ---------------------------------------------------------------- tools
def test_walk_adds_and_correction_sets():
    agent.run_tool('log_exercise', {'walk_min': 30})
    agent.run_tool('log_exercise', {'walk_min': 15, 'lifted': True})
    day = demo_app.load('exercise', {})[today()]
    assert day['walked_min'] == 45 and day['lifted'] is True
    agent.run_tool('set_exercise_totals', {'walk_min': 20})
    assert demo_app.load('exercise', {})[today()]['walked_min'] == 20


def test_future_dates_and_route_validation_reach_the_model():
    future = (agent.now().date() + timedelta(days=1)).isoformat()
    with pytest.raises(agent.ToolError, match='future'):
        agent.run_tool('set_mood', {'score': 7, 'date': future})
    with pytest.raises(agent.ToolError, match='1-10'):        # the ROUTE's rule, not the agent's
        agent.run_tool('set_mood', {'score': 11})


def test_read_app_catalog_is_the_boundary():
    with pytest.raises(agent.ToolError, match='not a readable endpoint'):
        agent.run_tool('read_app', {'path': '/api/secrets'})
    assert isinstance(agent.run_tool('read_app', {'path': '/api/todos'}), list)


def test_read_app_big_answer_becomes_a_shape_map_then_select(monkeypatch):
    monkeypatch.setattr(agent, 'READ_MAX', 200)
    out = agent.run_tool('read_app', {'path': '/api/exercise?days=30'})
    assert out['too_big'] and 'days' in out['shape']['keys']
    out = agent.run_tool('read_app', {'path': '/api/exercise?days=30', 'select': ['walk_min_total']})
    assert out == {'walk_min_total': 0}


def test_dedupe_and_history_window():
    assert agent.claim('wa:1') and not agent.claim('wa:1')
    agent.remember('walked 30', 'Logged 30 minutes.')
    assert [m['role'] for m in agent.history()] == ['user', 'assistant']


# ---------------------------------------------------------------- the loop
def test_tool_loop_logs_then_answers():
    c = FakeClient(
        response([tool_block('t1', 'log_exercise', {'walk_min': 30}),
                  tool_block('t2', 'set_mood', {'score': 7})], stop='tool_use'),
        response([text_block('Logged a 30 minute walk and a mood of 7.')]))
    reply = agent.think('walked 30, mood is a 7', client=c)
    assert reply == 'Logged a 30 minute walk and a mood of 7.'
    results = c.calls[1]['messages'][-1]['content']
    assert [r['tool_use_id'] for r in results] == ['t1', 't2']    # both results in ONE user message
    assert demo_app.load('mood', {})[today()]['score'] == 7


def test_tool_error_goes_back_as_is_error():
    c = FakeClient(response([tool_block('t1', 'complete_todo', {'todo_id': 99})], stop='tool_use'),
                   response([text_block("I couldn't find that to-do.")]))
    agent.think('done with the flowers', client=c)
    err = c.calls[1]['messages'][-1]['content'][0]
    assert err['is_error'] and 'no such to-do' in err['content']


def test_failure_after_a_write_says_what_saved():
    import anthropic
    import httpx2 as httpx
    c = FakeClient(response([tool_block('t1', 'log_exercise', {'walk_min': 10})], stop='tool_use'),
                   anthropic.APIConnectionError(request=httpx.Request('POST', 'https://api.anthropic.com')))
    assert agent.think('walked 10', client=c) == "Couldn't reach Claude. Already saved: log exercise."


def test_step_cap():
    loop = [response([tool_block(f't{i}', 'list_todos', {})], stop='tool_use') for i in range(agent.MAX_STEPS)]
    assert agent.think('?', client=FakeClient(*loop)).startswith('That took too many steps')


def test_sms_asks_for_short_replies():
    c = FakeClient(response([text_block('ok')]))
    agent.think('hi', channel='sms', client=c)
    assert 'under 300 characters' in c.calls[0]['messages'][-1]['content'][-1]['text']


# ---------------------------------------------------------------- webhooks
def test_whatsapp_signature():
    body = b'{"entry": []}'
    good = 'sha256=' + hmac.new(b's3cret', body, hashlib.sha256).hexdigest()
    assert channels.wa_signature_ok(body, good, 's3cret')
    assert not channels.wa_signature_ok(body + b' ', good, 's3cret')
    assert not channels.wa_signature_ok(body, good, '')          # no secret configured -> refuse all


def test_twilio_signature():
    url = 'https://example.com/webhooks/sms'
    form = MultiDict([('From', '+15551234567'), ('Body', 'walked 30')])
    payload = url + 'Bodywalked 30From+15551234567'
    good = base64.b64encode(hmac.new(b'tok', payload.encode(), hashlib.sha1).digest()).decode()
    assert channels.twilio_signature_ok(url, form, good, 'tok')
    assert not channels.twilio_signature_ok(url + 'x', form, good, 'tok')


def test_webhook_routes(monkeypatch):
    from flask import Flask
    app = Flask('t')
    channels.register(app)
    monkeypatch.setenv('WA_VERIFY_TOKEN', 'vt')
    monkeypatch.setenv('WA_APP_SECRET', 's3cret')
    c = app.test_client()
    assert c.get('/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=vt&hub.challenge=42').data == b'42'
    assert c.get('/webhooks/whatsapp?hub.mode=subscribe&hub.verify_token=no&hub.challenge=1').status_code == 403
    body = json.dumps({'entry': []}).encode()
    assert c.post('/webhooks/whatsapp', data=body).status_code == 403
    sig = 'sha256=' + hmac.new(b's3cret', body, hashlib.sha256).hexdigest()
    assert c.post('/webhooks/whatsapp', data=body, headers={'X-Hub-Signature-256': sig}).status_code == 200


def test_unknown_senders_are_ignored(monkeypatch):
    monkeypatch.setenv('WA_ALLOWED_FROM', '15551234567')
    sent = []
    channels._process('wa', '19998887777', 'm1', lambda: ('hi', None), lambda to, t: sent.append(t))
    assert sent == []
