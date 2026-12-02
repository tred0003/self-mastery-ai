import base64
import json
from datetime import date

from conftest import FakeClient, response, text_block

from claude_features import dream_tagger, lift_coach, ride_reader
from claude_features.structured import structured_call

SCHEMA = {'type': 'object', 'properties': {'a': {'type': 'integer'}}, 'required': ['a'],
          'additionalProperties': False}


# ---------------------------------------------------------------- structured_call
def test_structured_call_sends_schema_fallback_and_effort():
    c = FakeClient(response([text_block('{"a": 1}')]))
    out, model, err = structured_call('sys', SCHEMA, 'hi', effort='low', client=c)
    assert (out, err) == ({'a': 1}, None)
    kw = c.calls[0]
    assert kw['fallbacks'] == 'default' and 'server-side-fallback-2026-07-01' in kw['betas']
    assert kw['output_config'] == {'effort': 'low', 'format': {'type': 'json_schema', 'schema': SCHEMA}}


def test_structured_call_refusal_and_garbage_are_sentences():
    assert structured_call('s', SCHEMA, 'x', client=FakeClient(response([], stop='refusal')))[2] \
        == 'Claude declined this one.'
    assert structured_call('s', SCHEMA, 'x', client=FakeClient(response([text_block('not json')])))[2] \
        == 'Got a garbled answer - try again.'


def test_structured_call_without_key_says_so():
    assert 'ANTHROPIC_API_KEY' in structured_call('s', SCHEMA, 'x')[2]


# ---------------------------------------------------------------- ride reader
PNG = base64.b64encode(b'\x89PNG\r\n\x1a\n' + b'\0' * 40).decode()


def test_sniff_media_type():
    assert ride_reader.sniff_media_type(PNG) == 'image/png'
    assert ride_reader.sniff_media_type(base64.b64encode(b'\xff\xd8\xff' + b'\0' * 30).decode()) == 'image/jpeg'
    assert ride_reader.sniff_media_type(base64.b64encode(b'%PDF-1.7' + b'\0' * 30).decode()) is None


def test_ride_reader_range_checks_and_dates():
    ride = {k: None for k in ride_reader.FIELDS}
    ride.update(is_ride=True, minutes=20, avg_watts=-5, calories=250, date='not a date',
                class_title='20 min Climb', instructor=None)
    out, err = ride_reader.read_ride('data:image/png;base64,' + PNG,
                                     client=FakeClient(response([text_block(json.dumps(ride))])))
    assert err is None
    assert out['minutes'] == 20 and out['calories'] == 250
    assert out['avg_watts'] is None          # out of range -> dropped, not trusted
    assert out['date'] is None and out['instructor'] == ''


def test_ride_reader_rejects_non_rides():
    ride = {k: None for k in ride_reader.FIELDS} | {'is_ride': False, 'date': None, 'class_title': None,
                                                    'instructor': None}
    _, err = ride_reader.read_ride(PNG, client=FakeClient(response([text_block(json.dumps(ride))])))
    assert err == "That doesn't look like a ride summary."


# ---------------------------------------------------------------- lift coach
LOG = {'bodyweight': 200, 'exercises': {'sq': {'name': 'Squat'}, 'pu': {'name': 'Pull-up', 'bw': True}},
       'log': {'2026-11-28': [{'ex': 'sq', 'sets': [{'w': 135, 'r': 5, 'warmup': True}, {'w': 225, 'r': 6}]},
                              {'ex': 'pu', 'sets': [{'w': 25, 'r': 6}]}],
               '2026-08-01': [{'ex': 'sq', 'sets': [{'w': 185, 'r': 5}]}]},
       'warnings': [{'level': 'warn', 'title': 'Big jump', 'detail': 'Squat +20 lb'}],
       'deload': {'streak': 4, 'every': 5, 'due': False}}


def test_coach_prompt_has_log_rules_and_window():
    p = lift_coach.build_prompt(LOG, date(2026, 12, 2))
    assert 'W 135x5, 225x6' in p and 'e1RM 270' in p            # 225 * (1 + 6/30)
    assert 'BW+25x6' in p and 'e1RM 270' in p                     # (200+25) * 1.2
    assert '[warn] Big jump' in p
    assert '2026-08-01' not in p                                   # outside the 8-week window


def test_coach_daily_cap_spends_nothing():
    c = FakeClient()
    _, _, err = lift_coach.coach(LOG, date(2026, 12, 2), runs_today=5, client=c)
    assert 'try again tomorrow' in err and c.calls == []


# ---------------------------------------------------------------- dream tagger
def _tag_json(**kw):
    base = {'title': 'Lost at the airport', 'summary': 's', 'text': 't', 'people': ['a stranger'],
            'places': ['airport'], 'themes': ['late for something'], 'emotions': ['anxious'], 'symbols': [],
            'lucid': False, 'lucidity': 1, 'dream_signs': [{'sign': 'house has extra rooms', 'kind': 'bogus'}],
            'nightmare': False, 'vividness': 9, 'reflection': ''}
    return json.dumps(base | kw)


def test_tag_prompt_carries_existing_vocabulary():
    dreams = [{'id': 1, 'themes': ['being chased', 'being chased'], 'dream_signs': [{'sign': 'flying'}]},
              {'id': 2, 'themes': ['being chased']}]
    p = dream_tagger.build_prompt({'id': 3, 'raw': 'um so I was', 'recorded': '2026-12-02T06:10'}, dreams)
    assert 'themes: being chased' in p and 'dream_signs: flying' in p


def test_tag_cleans_output_and_respects_hand_edits():
    dream = {'id': 1, 'raw': 'uh I was at the airport', 'lucidity': 4, 'lucid': True, 'lucidity_manual': True}
    err = dream_tagger.tag(dream, [], client=FakeClient(response([text_block(_tag_json())])))
    assert err is None
    assert dream['lucidity'] == 4                                     # his grade survives
    assert dream['vividness'] == 5                                    # clamped
    assert dream['dream_signs'] == [{'sign': 'house has extra rooms', 'kind': 'inconsistency'}]


def test_backfill_skips_bad_items_but_stops_on_global_errors():
    import httpx2 as httpx
    from anthropic import APIConnectionError
    dreams = [{'id': i, 'text': f'dream {i}', 'night': '2026-11-01'} for i in range(4)]
    c = FakeClient(response([], stop='refusal'),                                     # item error -> skip
                   response([text_block('{"lucidity": 2, "dream_signs": []}')]),    # ok
                   response([], stop='end_turn'),                                   # garbled -> skip
                   APIConnectionError(request=httpx.Request('POST', 'https://api.anthropic.com')))  # stop
    out = dream_tagger.backfill_signs(dreams, client=c)
    assert out == {'done': 1, 'skipped': 2, 'stopped': "Couldn't reach Claude - try again."}
    assert dreams[0]['signs_error'] == 'Claude declined this one.'
    assert dreams[1]['lucid'] is True and 'signs_at' in dreams[1]
    assert 'signs_at' not in dreams[3] and 'signs_error' not in dreams[3]   # untouched, retried next time


def test_backfill_honors_time_budget():
    ticks = iter([0, 0, 61])
    dreams = [{'id': i, 'text': 'x'} for i in range(3)]
    c = FakeClient(response([text_block('{"lucidity": 0, "dream_signs": []}')]))
    out = dream_tagger.backfill_signs(dreams, client=c, clock=lambda: next(ticks))
    assert out['done'] == 1 and len(c.calls) == 1
