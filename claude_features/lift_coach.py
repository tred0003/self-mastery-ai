"""Lift coach: one Claude call reads ~8 weeks of training and writes a coach's read.

The design point: Claude is ADVICE ON TOP of deterministic rules, never instead
of them. The app already plans each workout and raises injury warnings with
plain code (weight-jump limits, same-grip overuse, workload spikes, deload
timing). The prompt hands Claude the raw log AND those rule outputs, and tells
it the rules stand - so it adds judgment without being able to overrule a
safety check.

Other choices:
- The lifter's profile (injuries, equipment, progression scheme) lives in the
  system prompt, so every read is specific instead of generic gym advice.
- A daily cap (DAILY_MAX) so a fat-fingered button can't drain API credits.
- Structured output with five fixed sections, so the phone renders cards
  instead of parsing prose.

The profile below is an EXAMPLE. The real one describes the real lifter.
"""
from datetime import date, timedelta

from .structured import structured_call

WEEKS = 8
DAILY_MAX = 5

PROFILE = """- Goal: strength and size. Each session is 4 lifts x (warm-up + 3 working sets), 30-45 minutes.
- Left shoulder: flares up with heavy overhead pressing, so overhead work stays at moderate reps. Don't ask him to rate it every session.
- Knees: fine for squats, but no jumping or plyometrics.
- Equipment: adjustable dumbbells (uneven weight steps), barbell, rack, flat/incline bench, pull-up bar, landmine.
- Progression is double progression: rep ranges 5-8 main barbell, 6-10 other compounds, 8-12 isolation; all sets at the top of the range earns one weight jump.
- PRs are estimated 1RM (Epley). Bodyweight lifts log ADDED weight."""

SYSTEM = f"""You are a strength coach reviewing one lifter's training log. He trains at home and logs every set in his app.

His situation:
{PROFILE}

His app already plans each workout and flags injury risks (weight jumps, same-grip overuse, workload spikes, sore joints, deload timing). Those rules stand; you advise on top of them, never against them. If his data shows a problem the warnings already cover, say so briefly rather than repeating it.

Be a coach, not a report: specific lifts, specific numbers from his log, plain words. Every point should be something he can act on or should know. Do not invent data that is not in the log, and say so when there is too little history to judge something. Keep each list item to one or two sentences."""

SCHEMA = {
    'type': 'object',
    'properties': {
        'headline': {'type': 'string', 'description': 'One sentence: the single most important thing right now.'},
        'going_well': {'type': 'array', 'items': {'type': 'string'}},
        'watch': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Stalls, imbalances, injury risks.'},
        'next_session': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Concrete for the next workout.'},
        'next_weeks': {'type': 'array', 'items': {'type': 'string'},
                       'description': 'Program-level changes for the next 2-4 weeks.'},
    },
    'required': ['headline', 'going_well', 'watch', 'next_session', 'next_weeks'],
    'additionalProperties': False,
}


def epley(weight, reps):
    return weight * (1 + reps / 30) if reps else 0


def fmt_sets(sets, bodyweight_lift=False):
    out = []
    for s in sets:
        w = s.get('w') or 0
        w = int(w) if float(w).is_integer() else w
        if bodyweight_lift:
            w = f'BW+{w}' if w else 'BW'
        out.append(f"{'W ' if s.get('warmup') else ''}{w}x{s.get('r')}")
    return ', '.join(out)


def build_prompt(data, today):
    """Everything the coach reads, as plain text: the raw log, then what the
    app's own rules already concluded from it (warnings, deload, soreness, plan).

    data = {'bodyweight', 'exercises': {id: {name, bw}}, 'log': {date: [{ex, sets}]},
            'warnings': [{level, title, detail}], 'deload': {...},
            'soreness': {joint: {score, date}}, 'plan': [{ex, range, sets}]}"""
    ex = data.get('exercises', {})
    bw = data.get('bodyweight') or 0
    since = (today - timedelta(weeks=WEEKS)).isoformat()
    lines = [f"Today is {today.isoformat()} ({today:%A}). Bodyweight: {bw or 'not set'} lb.", '',
             f'## Log, last {WEEKS} weeks (W = warm-up; e1RM from working sets)']
    days = sorted(ds for ds in data.get('log', {}) if since <= ds <= today.isoformat())
    if not days:
        lines.append('(nothing logged)')
    for ds in days:
        lines.append(f'{ds} {date.fromisoformat(ds):%a}:')
        for e in data['log'][ds]:
            meta = ex.get(e['ex'], {'name': e['ex']})
            work = [s for s in e.get('sets', []) if not s.get('warmup')]
            add = bw if meta.get('bw') else 0
            e1 = max((epley((s.get('w') or 0) + add, s.get('r') or 0) for s in work), default=0)
            lines.append(f"  - {meta['name']}: {fmt_sets(e.get('sets', []), meta.get('bw'))}"
                         + (f'  (e1RM {round(e1)})' if e1 else ''))

    dl = data.get('deload') or {}
    lines += ['', '## Deload',
              f"hard weeks in a row: {dl.get('streak')}; deload every {dl.get('every')} weeks; due: {dl.get('due')}"]
    lines += ['', '## App warnings right now']
    lines += [f"- [{w['level']}] {w['title']}: {w['detail']}" for w in data.get('warnings', [])] or ['(none)']
    lines += ['', '## Joint soreness (0-10, latest check-in)']
    lines += [f"- {j}: {v['score']} on {v['date']}" for j, v in (data.get('soreness') or {}).items()] \
        or ['(no check-ins)']
    if data.get('plan'):
        lines += ['', "## Today's planned workout"]
        for it in data['plan']:
            tgt = ', '.join(f"{s['w']}x{s['r']}" for s in it.get('sets', []))
            lines.append(f"- {ex.get(it['ex'], {}).get('name', it['ex'])} {it.get('range', '')}: {tgt}")
    lines += ['', 'Give me your read on my training.']
    return '\n'.join(lines)


def coach(data, today, runs_today=0, client=None):
    """-> (read dict, model, error). The caller stores the read by date."""
    if runs_today >= DAILY_MAX:
        return None, None, f"That's {runs_today} analyses today - try again tomorrow."
    out, model, err = structured_call(SYSTEM, SCHEMA, build_prompt(data, today), effort='medium', client=client)
    if err:
        return None, None, err
    return {k: out.get(k) for k in SCHEMA['properties']}, model, None
