"""The message agent: one incoming text (or photo) -> Claude + tools -> a reply.

Spoken into smart glasses ("text my app: walked 30 minutes, mood's a 7"),
delivered as a WhatsApp message or an SMS, answered out loud. The glasses are
used for voice only; photos (a meal, a workout screen) are sent from the phone.
See channels.py for the webhooks; this file is the agent.

Design decisions, in the order they matter:

1. **Writes go through the app's real routes** (`_api` -> Flask test_client
   with the app's token), never straight into its files. Every validation the
   phone app is held to applies to the agent too, for free.
2. **Read-only access to anything, through one tool.** `read_app` takes a path
   from an allow-listed catalog of GET endpoints. A big answer comes back as a
   *shape map* (keys and sizes, list item labels) and the model reads again
   with `select=["dotted.paths"]` - so a big report never floods the
   context, and adding a tab to the app makes it askable without a new tool.
3. **Honest failure.** Every write that succeeds is recorded, so if a later
   step fails the reply says what DID save ("Already saved: log exercise.").
   Tool errors go back to the model as `is_error` results so it can recover
   (e.g. call list_todos to find an id) instead of crashing the turn.
4. **Short memory, on purpose.** The last 12 messages from the last 6 hours
   ride along so "make that 45" works, and the prompt says earlier turns are
   context only - never redo something already logged.
5. **The user's clock, not the server's.** Dates default to the user's local
   day, and future dates are refused.
6. **Bounded.** At most MAX_STEPS tool rounds per message, low effort (it's a
   voice loop: speed over depth), server-side fallback on a refusal.
"""
import base64
import contextlib
import json
import os
import threading
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

try:
    import fcntl          # Linux server: the lock spans gunicorn workers
except ImportError:       # Windows dev box: one process, a thread lock is enough
    fcntl = None

from . import demo_app

MODEL = 'claude-opus-5-5'
MAX_STEPS = 8
HISTORY_TURNS = 12
HISTORY_HOURS = 6
SEEN_KEEP = 300
READ_MAX = 14000          # characters of JSON handed to Claude per read

_lock = threading.Lock()


def _cfg(key, default=''):
    return (os.environ.get(key) or default).strip()


def now():
    return datetime.now(ZoneInfo(_cfg('AGENT_TZ', 'America/New_York')))


# ---------------------------------------------------------------- state
STATE = 'agent_state'


@contextlib.contextmanager
def serial():
    """One message at a time, across processes: "walked 30" then "make that 45"
    must run in order, and a double delivery must not slip past the seen-check."""
    with _lock:
        if fcntl is None:
            yield
            return
        os.makedirs(demo_app.DATA_DIR, exist_ok=True)
        with open(demo_app._path(STATE) + '.lock', 'w') as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


def _state():
    s = demo_app.load(STATE, {})        # a file broken mid-write starts over instead of failing forever
    if not isinstance(s, dict):
        s = {}
    s.setdefault('seen', [])
    s.setdefault('history', [])
    return s


def claim(msg_id):
    """True the first time a message id is seen (webhooks can deliver twice)."""
    s = _state()
    if msg_id in s['seen']:
        return False
    s['seen'] = (s['seen'] + [msg_id])[-SEEN_KEEP:]
    demo_app.save(STATE, s)
    return True


def history():
    cutoff = (now() - timedelta(hours=HISTORY_HOURS)).isoformat()
    turns = [t for t in _state()['history'] if t.get('at', '') >= cutoff][-HISTORY_TURNS:]
    while turns and turns[0]['role'] != 'user':
        turns.pop(0)
    return [{'role': t['role'], 'content': t['text']} for t in turns]


def remember(user_text, reply):
    s = _state()
    at = now().isoformat(timespec='seconds')
    s['history'] = (s['history'] + [{'role': 'user', 'text': user_text, 'at': at},
                                    {'role': 'assistant', 'text': reply, 'at': at}])[-HISTORY_TURNS * 2:]
    demo_app.save(STATE, s)


# ---------------------------------------------------------------- tools
class ToolError(Exception):
    pass


def _api(method, path, body=None):
    with demo_app.app.test_client() as c:
        r = c.open(path, method=method, json=body, headers={'X-Token': demo_app.API_TOKEN})
    data = r.get_json(silent=True)
    if r.status_code >= 400 or (isinstance(data, dict) and data.get('ok') is False):
        msg = data.get('error') if isinstance(data, dict) else None
        raise ToolError(msg or f'HTTP {r.status_code}')
    return data


def _day(inp):
    """The tool's date, defaulting to the user's today; never in the future."""
    today = now().date()
    raw = (inp.get('date') or '').strip()
    if not raw:
        return today.isoformat()
    try:
        d = date.fromisoformat(raw)
    except ValueError:
        raise ToolError('date must be YYYY-MM-DD')
    if d > today:
        raise ToolError('that date is in the future')
    return d.isoformat()


def t_get_today(inp):
    ds = now().date().isoformat()
    return {'date': ds,
            'open_todos': [t['text'] for t in demo_app.load('todos', []) if not t.get('completed')],
            'exercise': demo_app.load('exercise', {}).get(ds, {}),
            'mood': demo_app.load('mood', {}).get(ds),
            'food_totals': _api('GET', f'/api/food?date={ds}')['totals']}


def t_list_todos(inp):
    return [{'id': t['id'], 'text': t['text'], 'priority': t['priority']}
            for t in demo_app.load('todos', []) if not t.get('completed')]


def t_add_todo(inp):
    out = _api('POST', '/api/todos', {'text': inp.get('text'), 'priority': inp.get('priority')})
    return {'ok': True, 'added': out['todo']}


def t_complete_todo(inp):
    _api('PUT', f"/api/todos/{int(inp['todo_id'])}", {'completed': True})
    return {'ok': True}


def t_log_exercise(inp):
    ds = _day(inp)
    body = {'date': ds, 'walked_min': inp.get('walk_min') or 0,
            'stillness_min': inp.get('stillness_min') or 0, 'lifted': bool(inp.get('lifted'))}
    if not (body['walked_min'] or body['stillness_min'] or body['lifted']):
        raise ToolError('nothing to log')
    return {'ok': True, 'date': ds, 'day_now': _api('POST', '/api/exercise/log', body)['entry']}


def t_set_exercise_totals(inp):
    ds = _day(inp)
    done = {}
    for key, kind in (('walk_min', 'walked_min'), ('stillness_min', 'stillness_min')):
        if inp.get(key) is not None:
            _api('PUT', '/api/exercise/total', {'date': ds, 'kind': kind, 'minutes': int(inp[key])})
            done[key] = int(inp[key])
    if not done:
        raise ToolError('give walk_min and/or stillness_min')
    return {'ok': True, 'date': ds, 'set': done}


def t_set_mood(inp):
    ds = _day(inp)
    _api('PUT', '/api/mood', {'date': ds, 'score': inp.get('score'), 'note': inp.get('note') or ''})
    return {'ok': True, 'date': ds, 'score': inp.get('score')}


def t_log_food(inp):
    ds = _day(inp)
    out = _api('POST', '/api/food/entry', {'date': ds, 'name': inp.get('name'), 'kcal': inp.get('kcal'),
                                           'p': inp.get('protein_g'), 'c': inp.get('carbs_g'),
                                           'f': inp.get('fat_g')})
    return {'ok': True, 'day_totals': out['totals']}


# ---- read_app: one read-only tool over an allow-listed catalog
# '<x>' matches one path segment. Left out on purpose: anything private,
# binary, or a secret - the catalog is the security boundary.
READ_CATALOG = {
    '/api/todos': 'to-do list (open and done)',
    '/api/exercise': 'exercise by day, walk total, lift days (?days=N)',
    '/api/mood/chart': 'daily mood scores (?days=N)',
    '/api/food': 'food log and macro totals for a day (?date=YYYY-MM-DD)',
}


def catalog_match(path):
    parts = path.rstrip('/').split('/')
    for pat in READ_CATALOG:
        pp = pat.split('/')
        if len(pp) == len(parts) and all(a == b or a.startswith('<') for a, b in zip(pp, parts)):
            return True
    return False


def _label(item):
    if isinstance(item, dict):
        for k in ('name', 'title', 'text', 'date', 'id'):
            if isinstance(item.get(k), (str, int, float)):
                return f'{k}={item[k]}'
    return None


def shape(v):
    """A small map of a value too big to send whole, so the next read can aim."""
    size = len(json.dumps(v, separators=(',', ':'), default=str))
    if isinstance(v, dict):
        return {'type': 'object', 'chars': size,
                'keys': {k: len(json.dumps(x, separators=(',', ':'), default=str)) for k, x in v.items()}}
    if isinstance(v, list):
        return {'type': 'list', 'chars': size, 'length': len(v),
                'items': [_label(x) or f'#{i}' for i, x in enumerate(v[:60])],
                'first_item_keys': list(v[0].keys()) if v and isinstance(v[0], dict) else None}
    return v


def select(data, dotted):
    cur = data
    for seg in dotted.split('.'):
        if isinstance(cur, list):
            cur = cur[int(seg)]
        elif isinstance(cur, dict):
            cur = cur[seg]
        else:
            raise ToolError(f"can't go into {seg}")
    return cur


def t_read_app(inp):
    path = (inp.get('path') or '').strip()
    base, _, query = path.partition('?')
    if not base.startswith('/api/') or not catalog_match(base):
        raise ToolError('not a readable endpoint - use one from the catalog in the tool description')
    if 'today=' not in query:           # the server's date may not be the user's
        query = (query + '&' if query else '') + 'today=' + now().date().isoformat()
    data = _api('GET', base + '?' + query)
    picks = [s for s in (inp.get('select') or []) if isinstance(s, str) and s.strip()]
    if picks:
        try:
            data = {s: select(data, s) for s in picks}
        except (KeyError, IndexError, ValueError):
            raise ToolError('a select path does not exist - read without select to see the shape')
    if len(json.dumps(data, separators=(',', ':'), default=str)) <= READ_MAX:
        return data
    if isinstance(data, dict) and picks:
        return {'too_big': True, 'shapes': {k: shape(v) for k, v in data.items()},
                'hint': 'narrow select with dotted paths, e.g. "days.2026-11-30"'}
    return {'too_big': True, 'shape': shape(data),
            'hint': 'call again with select=[dotted paths] to pick the parts you need'}


def _date_prop():
    return {'type': 'string', 'description': 'YYYY-MM-DD. Leave out for today.'}


def _tool(name, desc, props=None, required=()):
    return {'name': name, 'description': desc,
            'input_schema': {'type': 'object', 'properties': props or {}, 'required': list(required),
                             'additionalProperties': False}}


TOOLS = [
    _tool('get_today', "Today's snapshot: open to-dos, exercise, mood, food totals. For 'how am I doing'."),
    _tool('list_todos', 'Open to-dos with ids.'),
    _tool('add_todo', 'Add a to-do.',
          {'text': {'type': 'string'}, 'priority': {'type': 'string', 'enum': ['high', 'medium', 'low']}}, ['text']),
    _tool('complete_todo', 'Mark a to-do done.', {'todo_id': {'type': 'integer'}}, ['todo_id']),
    _tool('log_exercise', "walk_min and stillness_min (meditation) ADD to the day's total; lifted marks it done.",
          {'walk_min': {'type': 'integer'}, 'stillness_min': {'type': 'integer'},
           'lifted': {'type': 'boolean'}, 'date': _date_prop()}),
    _tool('set_exercise_totals', "Correct a day's walk and/or stillness TOTAL to an exact number "
          "('make that 45', 'that should have been 20').",
          {'walk_min': {'type': 'integer'}, 'stillness_min': {'type': 'integer'}, 'date': _date_prop()}),
    _tool('set_mood', 'Mood 1-10 for a day.',
          {'score': {'type': 'integer', 'minimum': 1, 'maximum': 10}, 'note': {'type': 'string'},
           'date': _date_prop()}, ['score']),
    _tool('log_food', 'Quick-add food by calories and macros (estimate them if none are given).',
          {'name': {'type': 'string'}, 'kcal': {'type': 'number'}, 'protein_g': {'type': 'number'},
           'carbs_g': {'type': 'number'}, 'fat_g': {'type': 'number'}, 'date': _date_prop()}, ['name', 'kcal']),
    _tool('read_app', 'Read any part of the app to answer a question (read-only). Endpoints:\n'
          + '\n'.join(f'{p} - {d}' for p, d in READ_CATALOG.items())
          + '\nA big answer comes back as a shape map; read again with select=[dotted paths] to get just those parts.',
          {'path': {'type': 'string', 'description': 'e.g. /api/mood/chart?days=30'},
           'select': {'type': 'array', 'items': {'type': 'string'}}}, ['path']),
]
HANDLERS = {
    'get_today': t_get_today, 'list_todos': t_list_todos, 'add_todo': t_add_todo,
    'complete_todo': t_complete_todo, 'log_exercise': t_log_exercise,
    'set_exercise_totals': t_set_exercise_totals, 'set_mood': t_set_mood, 'log_food': t_log_food,
    'read_app': t_read_app,
}
READ_ONLY = {'get_today', 'list_todos', 'read_app'}

SYSTEM = """You are the assistant for a personal habit-tracker app. The user reaches you through smart glasses: their speech becomes a message (WhatsApp or a text), and your reply is read aloud into their ear.

Act on the newest message. Earlier turns are context only (so "make that 45" works) - never redo something an earlier turn already logged.

Logging: when the meaning is clear, log it with the tools and confirm. Spoken input is messy, so take the obvious reading ("tread" = treadmill walk, "sat" or "meditated" = stillness). To complete a to-do, look up the id first; if two match equally well, ask which one instead of guessing. Never log anything the user is only asking about.

Questions: answer from their data with read_app. Look it up rather than guess, and answer with the actual numbers.

Photos: a plate of food means estimate it and log_food (say it's an estimate). Anything else, just answer.

Replies are heard, not read: one to three short plain sentences, no lists, no markdown, no emoji. Say what you logged with the numbers. If a tool fails, say what didn't save."""


def run_tool(name, inp):
    fn = HANDLERS.get(name)
    if not fn:
        raise ToolError(f'unknown tool {name}')
    try:
        return fn(inp or {})
    except ToolError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ToolError(f'bad input: {e}')
    except Exception as e:
        raise ToolError(f'server error in {name}: {type(e).__name__}')


# ---------------------------------------------------------------- the loop
def think(text, image=None, channel='whatsapp', client=None):
    """One incoming message -> the reply text. image = (bytes, mime) or None."""
    import anthropic
    if client is None:
        if not os.environ.get('ANTHROPIC_API_KEY'):
            return 'The server has no Claude API key yet.'
        client = anthropic.Anthropic(timeout=60.0, max_retries=1)
    content = []
    if image:
        data, mime = image
        content.append({'type': 'image', 'source': {'type': 'base64', 'media_type': mime,
                                                    'data': base64.standard_b64encode(data).decode()}})
    note = ', by text message: keep the reply under 300 characters' if channel == 'sms' else ''
    content.append({'type': 'text', 'text': f"[{now():%A %Y-%m-%d %H:%M} their time{note}]\n{text or '(photo)'}"})
    messages = history() + [{'role': 'user', 'content': content}]

    resp = None
    saved = []      # writes that succeeded, so a later failure can still say what stuck

    def cut_short(why):
        return why + (f" Already saved: {', '.join(saved)}." if saved else ' Nothing was saved.')

    for _ in range(MAX_STEPS):
        try:
            resp = client.beta.messages.create(
                model=MODEL, max_tokens=4000,
                betas=['server-side-fallback-2026-07-01'], fallbacks='default',
                output_config={'effort': 'low'},
                system=SYSTEM, tools=TOOLS, messages=messages,
            )
        except anthropic.AuthenticationError:
            return cut_short("The server's Claude key was rejected.")
        except anthropic.RateLimitError:
            return cut_short('Claude is rate limited right now, try again in a minute.')
        except anthropic.APIStatusError as e:
            return cut_short(f'Claude error {e.status_code}.')
        except anthropic.APIConnectionError:
            return cut_short("Couldn't reach Claude.")
        if resp.stop_reason == 'refusal':
            return cut_short('Claude declined that one.')
        messages.append({'role': 'assistant', 'content': resp.content})
        if resp.stop_reason != 'tool_use':
            break
        results = []        # every tool_result for this turn goes back in ONE user message
        for b in resp.content:
            if b.type != 'tool_use':
                continue
            try:
                out = run_tool(b.name, b.input)
                if b.name not in READ_ONLY:
                    saved.append(b.name.replace('_', ' '))
                results.append({'type': 'tool_result', 'tool_use_id': b.id,
                                'content': json.dumps(out, default=str)})
            except ToolError as e:
                results.append({'type': 'tool_result', 'tool_use_id': b.id, 'content': str(e), 'is_error': True})
        messages.append({'role': 'user', 'content': results})
    else:
        return cut_short('That took too many steps, so I stopped.')
    reply = ' '.join(b.text for b in resp.content if b.type == 'text').strip()
    if resp.stop_reason == 'max_tokens' or not reply:
        return cut_short('My answer got cut off.')
    return reply


if __name__ == '__main__':      # python -m message_agent.agent "walked 30 minutes"
    import sys
    msg = ' '.join(sys.argv[1:]) or "how's my day looking?"
    reply = think(msg)
    remember(msg, reply)
    print(reply)
