"""Small local language model (Ollama) for the two jobs that must stay on this PC.

1. classify(): is a voice memo a dream or a journal entry? ("conversation" is
   a third label so a memo with more than one speaker is caught and held back,
   even when the voiceprint couldn't tell.)
2. summarize_journal(): a rambling spoken journal entry -> gist + bullets.

Why local and not Claude: journal entries are private. They're encrypted
before they leave the PC, so the text is never sent anywhere readable - the
summary has to be written here, before encryption. Dreams are fine to send to
Claude (see claude_features/dream_tagger.py); journals are not. That's also
why misfiling matters in ONE direction: a journal entry filed as a dream would
reach Claude. decide() is built around that asymmetry.

What testing changed:
- **Reasoning before the label.** Small models label far better after one
  sentence of "why": llama3.2:3b called an obvious dream "unclear" without it.
  gemma3:4b and qwen2.5:7b both got 6/6 on the test memos; gemma is smaller
  and ~7 s per memo on a laptop, so it's the default.
- **A "sure" field.** Low confidence becomes "unclear" -> a human decides.
- **JSON schema via Ollama's `format`**, temperature 0 for classification.
- **Temperature ladder for summaries.** On a repetitive ramble a small model
  at low temperature can loop until Ollama aborts ("token repeat limit
  reached", HTTP 500). The retry steps 0.2 -> 0.5 -> 0.8 with a repeat
  penalty, which loosens it out of the loop.
- **Name fixes after the model.** Whisper mangles names in predictable ways
  and the model only fixes some; a short regex list fixes the rest.
"""
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA = 'http://127.0.0.1:11434'
DEFAULT_MODEL = 'gemma3:4b'
MORNING_END_HOUR = 11       # a "dream" recorded after this needs a person to confirm it
SUMMARY_MIN_WORDS = 80      # shorter entries already read fast

CLASSIFY_PROMPT = """Below is a voice memo one person recorded, transcribed. Classify it.

dream = they are retelling a dream they had while asleep. Dreams have impossible or jumbled events, places that shift, people from different parts of life together, "I was...", "then suddenly", "I woke up".
journal = they are talking about their real life: what happened today, plans, to-dos, feelings, reflections, gratitude.
conversation = two or more people talking back and forth with each other.

Recorded {when}.
Memo (may be cut off):
\"\"\"{text}\"\"\"

First write one short sentence of reasoning, then the label, and how sure you are."""
CLASSIFY_SCHEMA = {'type': 'object', 'required': ['reason', 'kind', 'sure'], 'properties': {
    'reason': {'type': 'string'},
    'kind': {'type': 'string', 'enum': ['dream', 'journal', 'conversation']},
    'sure': {'type': 'string', 'enum': ['high', 'medium', 'low']}}}

SUMMARY_PROMPT = """Below is a voice journal entry someone spoke into a recorder, transcribed by speech-to-text. They ramble, repeat themselves and wander. Write a tight summary they can read in a few seconds.
{names}
Rules:
- Write it as they would, first person ("I").
- gist: 1-2 sentences, what this entry is really about.
- points: 2-6 short bullets of the specifics worth remembering - what happened, decisions, plans or to-dos, how they felt. Skip filler and repeats. Fewer is fine.
- Only what they actually said. Do not add advice, interpretation or anything they did not say.

Recorded {when}.
Entry:
\"\"\"{text}\"\"\""""
SUMMARY_SCHEMA = {'type': 'object', 'required': ['gist', 'points'], 'properties': {
    'gist': {'type': 'string'},
    'points': {'type': 'array', 'items': {'type': 'string'}}}}

# Whisper's usual misspellings -> the real name. Fill in your own people:
# NAME_FIXES = [(r"\b(?:Jon|Jonn)\b", 'John')]
NAME_FIXES = []
PEOPLE = ''     # e.g. "John (brother), Maria (wife)" - helps the model spell them right


# ---------------------------------------------------------------- Ollama
_checked = False


def ensure_ollama():
    """Start Ollama's server if it isn't up (normally the tray app runs it)."""
    global _checked
    if _checked:
        return
    _checked = True

    def up():
        try:
            urllib.request.urlopen(OLLAMA + '/api/version', timeout=2).read()
            return True
        except Exception:
            return False
    if up():
        return
    exe = shutil.which('ollama') or str(Path(os.environ.get('LOCALAPPDATA', '')) / 'Programs' / 'Ollama' / 'ollama.exe')
    if not Path(exe).exists():
        return
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
    subprocess.Popen([exe, 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    for _ in range(20):
        time.sleep(0.5)
        if up():
            return


def _generate(model, prompt, schema, options, timeout):
    body = json.dumps({'model': model, 'stream': False, 'format': schema,
                       'options': options, 'prompt': prompt}).encode()
    req = urllib.request.Request(OLLAMA + '/api/generate', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        out = json.loads(res.read())
    return json.loads(out.get('response') or '{}')


# ---------------------------------------------------------------- jobs
def classify(text, start, model=DEFAULT_MODEL):
    """'dream' | 'journal' | 'conversation' | 'unclear', or None if Ollama is unreachable."""
    if not (text or '').strip():
        return 'unclear'
    ensure_ollama()
    try:
        ans = _generate(model, CLASSIFY_PROMPT.format(when=f'{start:%A} at {start:%I:%M %p}', text=text[:2500]),
                        CLASSIFY_SCHEMA, {'temperature': 0}, timeout=180)
    except Exception:
        return None
    return 'unclear' if ans.get('sure') == 'low' else ans.get('kind', 'unclear')


def fix_names(text):
    for pat, name in NAME_FIXES:
        text = re.sub(pat, name, text)
    return text


def summarize_journal(text, start, model=DEFAULT_MODEL):
    """Gist + bullets as one string. '' if the entry is already short;
    None if Ollama isn't reachable or every attempt failed."""
    if not model or len((text or '').split()) < SUMMARY_MIN_WORDS:
        return ''
    when = f'{start:%A %b %d} at {start:%I:%M %p}' if start else 'recently'
    names = f"\nPeople in their life: {PEOPLE}. Speech-to-text often mangles those names - write them correctly.\n" \
        if PEOPLE else ''
    prompt = SUMMARY_PROMPT.format(names=names, when=when, text=text[:16000])
    ensure_ollama()
    for temp in (0.2, 0.5, 0.8):      # a looping model gets looser on each retry
        try:
            ans = _generate(model, prompt, SUMMARY_SCHEMA,
                            {'temperature': temp, 'num_ctx': 8192, 'repeat_penalty': 1.15}, timeout=300)
        except urllib.error.HTTPError:  # e.g. "token repeat limit reached"
            continue
        except Exception:
            return None                 # not running / not reachable
        gist = (ans.get('gist') or '').strip()
        points = [p.strip().lstrip('-•* ').strip() for p in ans.get('points') or [] if str(p).strip()]
        if gist or points:
            return fix_names('\n'.join([gist] + (([''] + ['• ' + p for p in points[:6]]) if points else [])).strip())
    return None


# ---------------------------------------------------------------- the decision
def decide(voice, kind, start):
    """Combine the voiceprint and the local model -> (bucket | None, guess, reason).
    bucket 'd' dream, 'j' journal, 'v' other voices (kept on this PC, never
    uploaded); None = ask a person (guess is the default they can accept with Enter).

    A dream is only auto-filed when the model says dream AND it was recorded in
    the morning: a journal misfiled as a dream would be sent to Claude, the one
    mistake that matters. Everything uncertain goes to a human."""
    morning = start.hour < MORNING_END_HOUR
    if voice == 'others':
        return 'v', 'v', 'other voices'
    if voice == 'solo':
        if kind == 'journal':
            return 'j', 'j', 'only you; sounds like a journal entry'
        if kind == 'dream' and morning:
            return 'd', 'd', 'only you; sounds like a dream; morning'
        if kind == 'dream':
            return None, 'd', 'sounds like a dream, but recorded after the morning'
        if kind == 'conversation':
            return None, 'v', 'only your voice, but it reads like a conversation (a phone call?)'
        return None, 'd' if morning else 'j', 'only you; the local model could not tell dream from journal'
    # voice unknown: the model's read is a suggestion only
    guess = {'dream': 'd', 'journal': 'j', 'conversation': 'v'}.get(kind) or ('d' if start.hour < 10 else None)
    return None, guess, None
