"""Dream tagger: a groggy voice-memo transcript -> a clean journal entry + tags.

The input is Whisper output recorded seconds after waking: filler, false
starts, misheard words. One structured Claude call rewrites it in the
dreamer's own voice and tags it.

What makes it more than "summarize this":
- **Countable tags.** The prompt includes the journal's existing tag
  vocabulary (most-used first) and tells the model to reuse exact spellings.
  Without that, "being chased" / "chased" / "someone chasing me" split one
  pattern three ways and the stats page counts nothing.
- **A graded scale instead of a yes/no.** Lucidity is 0-4 with every level
  defined, and `lucid` is kept as lucidity >= 2 so older code keeps working.
- **Hand edits win.** If the user graded lucidity or edited the dream signs
  by hand, a re-tag never overwrites them.
- **Backfill without clobbering.** Dreams tagged before "dream signs" existed
  get a second, narrower call (signs + lucidity only, low effort) so their
  titles and edits survive. That backfill runs in small batches under a time
  budget (the web server kills a request at 120 s), and it tells
  per-dream errors (skip and mark it) from errors that would hit every dream
  (stop the batch).
- The prompt forbids embellishing and diagnosing: "reflection" is allowed only
  when the transcript itself mentions something in waking life.
"""
import time
from datetime import datetime

from .structured import structured_call

TAG_KEYS = ('people', 'places', 'themes', 'emotions', 'symbols')
SIGN_KINDS = ('inconsistency', 'form', 'context', 'action')
LUCID_MIN = 2

SYSTEM = """You tidy and tag entries in a dream journal. The dreamer speaks into a voice recorder the moment he wakes up, and the transcript comes from Whisper speech-to-text, so expect grogginess, filler, false starts, repetition and misheard words.

text: rewrite the transcript as a clean first-person account in his own voice. Keep every detail he remembered, including his uncertainty ("I think it was my old house"). Remove filler and repeats, fix obvious mishearings, and use short paragraphs. Do not add details, interpret, or embellish. If he describes more than one separate dream, put a line containing only --- between them. If the recording has no dream in it (he only says he can't remember, or it is noise), make text an empty string and title "No recall".

title: 3-7 words, concrete and memorable ("Flooded basement at Mom's").
summary: one plain sentence.
people: who appeared. Use names as he says them; for unnamed people a short description ("a stranger", "old coworker"). Reuse the exact spelling from the existing tag list when it is the same person.
places: settings, short ("childhood home", "airport").
themes: short lowercase dream themes ("being chased", "late for something", "flying", "work stress"). Reuse existing tags when they fit, so patterns can be counted.
emotions: single lowercase words for how he felt in the dream.
symbols: notable objects or images (lowercase).
lucid: true only if he says he knew he was dreaming.
lucidity: 0 = no sign of awareness; 1 = he questioned whether it was real or noticed something was off but didn't realize he was dreaming; 2 = he realized he was dreaming but woke up or lost it almost at once; 3 = he stayed aware he was dreaming for a while; 4 = he stayed aware and deliberately steered the dream. Only from what he says.
dream_signs: the things in this dream that could not or would not happen awake - the clues that could have told him he was dreaming. Each has a short reusable sign ("back at old job", "dead relative alive", "can't run", "house has extra rooms", "flying", "teeth falling out") and a kind: "inconsistency" (something contradicts waking reality: wrong layout, dead person alive, wrong era), "form" (his body or an object/person changes shape or works wrong), "context" (he is somewhere or doing something he wouldn't be), or "action" (he or someone does something impossible or strange: flying, can't move). Reuse an existing sign's exact wording when it is the same clue, so they can be counted. Empty list if nothing dreamlike stood out.
nightmare: true if it was frightening or distressing.
vividness: 1 (fragment) to 5 (long, detailed, sensory).
reflection: at most two sentences tentatively linking the dream to waking life, only if the transcript itself gives a reason (he mentions something going on in his life). Otherwise an empty string. Never diagnose."""

SIGN_ITEM = {
    'type': 'object',
    'properties': {'sign': {'type': 'string'}, 'kind': {'type': 'string', 'enum': list(SIGN_KINDS)}},
    'required': ['sign', 'kind'],
    'additionalProperties': False,
}

SCHEMA = {
    'type': 'object',
    'properties': {
        'title': {'type': 'string'}, 'summary': {'type': 'string'}, 'text': {'type': 'string'},
        **{k: {'type': 'array', 'items': {'type': 'string'}} for k in TAG_KEYS},
        'lucid': {'type': 'boolean'}, 'lucidity': {'type': 'integer'},
        'dream_signs': {'type': 'array', 'items': SIGN_ITEM},
        'nightmare': {'type': 'boolean'}, 'vividness': {'type': 'integer'}, 'reflection': {'type': 'string'},
    },
    'required': ['title', 'summary', 'text', *TAG_KEYS, 'lucid', 'lucidity', 'dream_signs',
                 'nightmare', 'vividness', 'reflection'],
    'additionalProperties': False,
}

# The narrower backfill prompt is cut from the main one, so the two can't drift apart.
SIGNS_SYSTEM = SYSTEM.split('\n\ntext:')[0] + (
    '\n\nYou are given an entry that is already cleaned up. Return only:\n'
    + '\n'.join(line for line in SYSTEM.splitlines() if line.startswith(('lucidity:', 'dream_signs:'))))
SIGNS_SCHEMA = {
    'type': 'object',
    'properties': {'lucidity': {'type': 'integer'}, 'dream_signs': {'type': 'array', 'items': SIGN_ITEM}},
    'required': ['lucidity', 'dream_signs'],
    'additionalProperties': False,
}

BATCH = 6          # backfill calls per request
BUDGET_S = 60      # stop starting calls after this; one more can take ~25 s
ITEM_ERRORS = ('Claude declined this one.', 'Got a garbled answer - try again.', 'Nothing to read.')


# ---------------------------------------------------------------- vocabulary
def tag_counts(dreams, exclude_id=None):
    counts = {k: {} for k in TAG_KEYS}
    for dr in dreams:
        if dr.get('id') == exclude_id:
            continue
        for k in TAG_KEYS:
            for t in dr.get(k) or []:
                counts[k][t] = counts[k].get(t, 0) + 1
    return {k: sorted(v.items(), key=lambda kv: (-kv[1], kv[0].lower())) for k, v in counts.items()}


def sign_vocab(dreams, exclude_id=None):
    counts = {}
    for dr in dreams:
        if dr.get('id') == exclude_id:
            continue
        for sg in dr.get('dream_signs') or []:
            counts[sg['sign']] = counts.get(sg['sign'], 0) + 1
    return [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0].lower()))]


def build_prompt(dream, dreams):
    vocab = tag_counts(dreams, exclude_id=dream.get('id'))
    lines = [f'{k}: ' + ', '.join(t for t, _ in vocab[k][:40]) for k in TAG_KEYS if vocab[k]]
    signs = sign_vocab(dreams, exclude_id=dream.get('id'))
    if signs:
        lines.append('dream_signs: ' + ', '.join(signs[:40]))
    head = ('Existing tags in his journal (reuse when they fit):\n' + '\n'.join(lines) + '\n\n') if lines else ''
    return head + f"Transcript, recorded {dream.get('recorded')}:\n\n{dream['raw'].strip()}"


# ---------------------------------------------------------------- cleaning
def clean_list(v):
    if not isinstance(v, list):
        return []
    out, seen = [], set()
    for x in v:
        s = str(x).strip()[:60]
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out[:20]


def clean_signs(v):
    if not isinstance(v, list):
        return []
    out, seen = [], set()
    for x in v:
        if not isinstance(x, dict):
            continue
        sign = str(x.get('sign') or '').strip()[:60]
        kind = x.get('kind') if x.get('kind') in SIGN_KINDS else 'inconsistency'
        if sign and sign.lower() not in seen:
            seen.add(sign.lower())
            out.append({'sign': sign, 'kind': kind})
    return out[:12]


def set_lucidity(dream, value):
    try:
        lv = max(0, min(4, int(value)))
    except (TypeError, ValueError):
        lv = 0
    dream['lucidity'] = lv
    dream['lucid'] = lv >= LUCID_MIN


def _now():
    return datetime.now().isoformat(timespec='seconds')


# ---------------------------------------------------------------- calls
def tag(dream, dreams, client=None):
    """Tidy + tag one dream in place. Returns an error sentence or None."""
    if not (dream.get('raw') or '').strip():
        return 'Nothing to tag - the transcript is empty.'
    out, model, err = structured_call(SYSTEM, SCHEMA, build_prompt(dream, dreams), client=client)
    if err:
        return err
    dream['title'] = str(out.get('title') or '').strip()[:120] or 'Untitled dream'
    dream['summary'] = str(out.get('summary') or '').strip()[:400]
    dream['text'] = str(out.get('text') or '').strip()
    dream['reflection'] = str(out.get('reflection') or '').strip()[:600]
    for k in TAG_KEYS:
        dream[k] = clean_list(out.get(k))
    if not dream.get('lucidity_manual'):           # a grade set by hand survives a re-tag
        lv = out.get('lucidity') if isinstance(out.get('lucidity'), int) else 0
        set_lucidity(dream, max(lv, LUCID_MIN if out.get('lucid') else 0))
    if not dream.get('signs_manual'):
        dream['dream_signs'] = clean_signs(out.get('dream_signs'))
        dream['signs_at'] = _now()
    dream['nightmare'] = bool(out.get('nightmare'))
    try:
        dream['vividness'] = max(1, min(5, int(out.get('vividness') or 3)))
    except (TypeError, ValueError):
        dream['vividness'] = 3
    dream['tagged_at'] = _now()
    dream['tag_model'] = model
    return None


def read_signs(dream, dreams, client=None):
    """Signs + lucidity only, for an already-cleaned dream -> (fields, error).
    Never edits `dream`, so the caller can apply it to a fresh copy of the file."""
    body = (dream.get('text') or dream.get('raw') or '').strip()
    if not body:
        return None, 'Nothing to read.'
    signs = sign_vocab(dreams, exclude_id=dream.get('id'))
    prompt = (('Existing dream signs (reuse when they fit): ' + ', '.join(signs[:40]) + '\n\n') if signs else '') \
        + f"Dream, night of {dream.get('night')}:\n\n{body}"
    out, _model, err = structured_call(SIGNS_SYSTEM, SIGNS_SCHEMA, prompt, effort='low', client=client)
    if err:
        return None, err
    lv = out.get('lucidity') if isinstance(out.get('lucidity'), int) else 0
    return {'dream_signs': clean_signs(out.get('dream_signs')), 'lucidity': lv}, None


def backfill_signs(dreams, client=None, clock=time.monotonic):
    """One request's worth of backfill. -> {'done': n, 'skipped': n, 'stopped': error|None}."""
    todo = [d for d in dreams if not d.get('signs_at') and not d.get('signs_error')
            and (d.get('text') or d.get('raw') or '').strip() and d.get('title') != 'No recall']
    t0, done, skipped = clock(), 0, 0
    for dream in todo[:BATCH]:
        if clock() - t0 > BUDGET_S:
            break
        fields, err = read_signs(dream, dreams, client=client)
        if err in ITEM_ERRORS:            # about THIS dream: mark it, move on
            dream['signs_error'] = err
            skipped += 1
            continue
        if err:                           # would hit every dream (key, credits, network): stop
            return {'done': done, 'skipped': skipped, 'stopped': err}
        if not dream.get('signs_manual'):
            dream['dream_signs'] = fields['dream_signs']
        if not dream.get('lucidity_manual') and not isinstance(dream.get('lucidity'), int):
            set_lucidity(dream, max(fields['lucidity'], 3 if dream.get('lucid') else 0))
        dream['signs_at'] = _now()
        done += 1
    return {'done': done, 'skipped': skipped, 'stopped': None}
