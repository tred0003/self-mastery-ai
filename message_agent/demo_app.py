"""A tiny stand-in for the real habit-tracker backend, so the agent runs on its own.

The real app has dozens of tabs; this keeps four (to-dos, exercise, mood, food) with
the same shape: JSON files on disk behind /api routes, every write checked by
the route itself. The agent never touches these files - it calls the routes
(see agent._api), so the same validation the phone app hits applies to it.
"""
import json
import os
import threading
from datetime import date, timedelta

from flask import Flask, g, jsonify, request

DATA_DIR = os.environ.get('DEMO_DATA_DIR') or os.path.join(os.path.dirname(__file__), '..', 'data')
API_TOKEN = os.environ.get('DEMO_API_TOKEN', 'local-dev-token')

app = Flask(__name__)
_io = threading.Lock()


def _path(name):
    return os.path.join(DATA_DIR, name + '.json')


def load(name, default):
    try:
        with open(_path(name), encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def save(name, value):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = _path(name) + '.tmp'
    with _io:
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(value, fh, indent=1)
        os.replace(tmp, _path(name))        # atomic: a crash never leaves half a file


def bad(msg, code=400):
    return jsonify({'ok': False, 'error': msg}), code


def _today():
    raw = request.args.get('today')         # the caller's clock, not the server's
    try:
        return date.fromisoformat(raw) if raw else date.today()
    except ValueError:
        return date.today()


def _ds(body):
    try:
        return date.fromisoformat(body.get('date') or '').isoformat()
    except ValueError:
        return None


@app.before_request
def auth():
    if request.path.startswith('/api/') and request.headers.get('X-Token') != API_TOKEN:
        return bad('unauthorized', 401)
    g.body = request.get_json(silent=True) or {}


# ---------------------------------------------------------------- to-dos
@app.get('/api/todos')
def todos():
    return jsonify(load('todos', []))


@app.post('/api/todos')
def add_todo():
    text = str(g.body.get('text') or '').strip()
    if not text:
        return bad('empty to-do')
    items = load('todos', [])
    item = {'id': max([t['id'] for t in items], default=0) + 1, 'text': text[:200],
            'priority': g.body.get('priority') if g.body.get('priority') in ('high', 'medium', 'low') else 'medium',
            'completed': False}
    save('todos', items + [item])
    return jsonify({'ok': True, 'todo': item})


@app.put('/api/todos/<int:tid>')
def update_todo(tid):
    items = load('todos', [])
    for t in items:
        if t['id'] == tid:
            t['completed'] = bool(g.body.get('completed'))
            save('todos', items)
            return jsonify({'ok': True})
    return bad('no such to-do', 404)


# ---------------------------------------------------------------- exercise
@app.get('/api/exercise')
def exercise():
    days = int(request.args.get('days') or 14)
    ex = load('exercise', {})
    today = _today()
    recent = {(today - timedelta(days=i)).isoformat(): ex.get((today - timedelta(days=i)).isoformat(), {})
              for i in range(days)}
    return jsonify({'days': recent,
                    'walk_min_total': sum(v.get('walked_min', 0) for v in recent.values()),
                    'lift_days': sum(1 for v in recent.values() if v.get('lifted'))})


@app.post('/api/exercise/log')
def log_exercise():
    ds = _ds(g.body)
    if not ds:
        return bad('date must be YYYY-MM-DD')
    ex = load('exercise', {})
    day = ex.setdefault(ds, {})
    for k in ('walked_min', 'stillness_min'):         # minutes ADD
        day[k] = day.get(k, 0) + max(0, int(g.body.get(k) or 0))
    if g.body.get('lifted'):                          # yes/no only ever turns on
        day['lifted'] = True
    save('exercise', ex)
    return jsonify({'ok': True, 'entry': day})


@app.put('/api/exercise/total')
def set_exercise_total():
    ds = _ds(g.body)
    kind = g.body.get('kind')
    if not ds or kind not in ('walked_min', 'stillness_min'):
        return bad('need date and kind')
    ex = load('exercise', {})
    ex.setdefault(ds, {})[kind] = max(0, int(g.body.get('minutes') or 0))
    save('exercise', ex)
    return jsonify({'ok': True, 'entry': ex[ds]})


# ---------------------------------------------------------------- mood
@app.get('/api/mood/chart')
def mood_chart():
    days = int(request.args.get('days') or 30)
    mood = load('mood', {})
    today = _today()
    return jsonify([{'date': (today - timedelta(days=i)).isoformat(),
                     **mood.get((today - timedelta(days=i)).isoformat(), {})} for i in range(days)][::-1])


@app.put('/api/mood')
def set_mood():
    ds = _ds(g.body)
    try:
        score = int(g.body.get('score'))
    except (TypeError, ValueError):
        return bad('score must be 1-10')
    if not ds or not 1 <= score <= 10:
        return bad('score must be 1-10')
    mood = load('mood', {})
    mood[ds] = {'score': score, 'note': str(g.body.get('note') or '')[:300]}
    save('mood', mood)
    return jsonify({'ok': True})


# ---------------------------------------------------------------- food
@app.get('/api/food')
def food():
    ds = request.args.get('date') or _today().isoformat()
    log = load('food', {}).get(ds, [])
    return jsonify({'date': ds, 'entries': log, 'totals': _totals(log)})


def _totals(log):
    return {k: round(sum(e.get(k) or 0 for e in log), 1) for k in ('kcal', 'p', 'c', 'f')}


@app.post('/api/food/entry')
def add_food():
    ds = _ds(g.body)
    try:
        kcal = float(g.body.get('kcal'))
    except (TypeError, ValueError):
        return bad('kcal is required')
    if not ds or not 0 <= kcal <= 5000:
        return bad('kcal must be 0-5000')
    food = load('food', {})
    food.setdefault(ds, []).append({'name': str(g.body.get('name') or 'Quick add')[:80], 'kcal': kcal,
                                    **{k: g.body.get(k) for k in ('p', 'c', 'f')}})
    save('food', food)
    return jsonify({'ok': True, 'totals': _totals(food[ds])})
