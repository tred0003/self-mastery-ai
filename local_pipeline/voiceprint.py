"""Privacy filter: is this recording only my voice? Speaker embeddings, on this PC
(sherpa-onnx, ~26 MB, no PyTorch).

Only memos that are clearly just me (a dream or a journal entry) move on to
transcription and the app. If anyone else's voice is on a recording, it's kept
on this PC and never uploaded or sent to a cloud model. Nothing is transcribed
for this check.

How it works:
- Speech is found with Silero VAD (via faster-whisper) and chopped into 2 s
  windows, at most 90, spread across the recording.
- Each window becomes a speaker embedding. The voiceprint is a running SUM of
  per-recording means, so it keeps learning as more recordings are filed.
- **The cutoff is learned, not hard-coded.** How "me" scores against the print
  depends on the mic and the room, so the print keeps how my own windows
  scored, and "someone else" means well under my usual low end (5th
  percentile minus a margin). Scores in between are ignored, not guessed.
- Learning is guarded: once the print is ready, a window that doesn't sound
  like me is dropped before it's added, so a TV in the background can't
  slowly poison the print.
- Self-scores are taken against the print BEFORE the new recording is added,
  so "how I usually score" isn't flattered by comparing me with myself.
- Returns None ("unsure") rather than a weak guess: too little speech, voices
  unclear, or a mix in the grey zone. Unsure recordings go to a human.
"""
import json
import math
import urllib.request
from pathlib import Path

SAMPLE_RATE = 16000
MODEL_URL = ('https://github.com/k2-fsa/sherpa-onnx/releases/download/'
             'speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx')
MODEL_PATH = Path.home() / '.cache' / 'self-mastery-ai' / 'wespeaker_en_voxceleb_resnet34_LM.onnx'
WINDOW_S = 2.0
MAX_WINDOWS = 90
MIN_SPEECH_S = 4
SELF_PCT = 0.05         # my low end = this percentile of my own scores
MARGIN = 0.08           # someone else = this far under my low end
CUTOFF_CLAMP = (0.25, 0.80)
MAX_SELF_SCORES = 600
OTHERS_SHARE = 0.20     # this much speech by someone else = a conversation
SOLO_SHARE = 0.05       # at most this much = just me
MIN_PRINT_FILES = 3
MAX_LEARN_FILES = 60

_extractor = None


def _get_extractor():
    global _extractor
    if _extractor is None:
        import sherpa_onnx
        if not MODEL_PATH.exists():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            print('  downloading the voiceprint model (26 MB, once)...')
            tmp = MODEL_PATH.with_suffix('.part')
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.replace(MODEL_PATH)
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(MODEL_PATH), num_threads=4)
        _extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    return _extractor


def speech_windows(samples):
    """(start, end) sample ranges of WINDOW_S of speech, evenly picked."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    spans = get_speech_timestamps(samples, VadOptions(min_silence_duration_ms=300))
    w = int(WINDOW_S * SAMPLE_RATE)
    wins = []
    for s in spans:
        a, b = s['start'], s['end']
        while b - a >= w * 0.75:
            wins.append((a, min(a + w, b)))
            a += w
    if len(wins) > MAX_WINDOWS:
        step = len(wins) / MAX_WINDOWS
        wins = [wins[int(i * step)] for i in range(MAX_WINDOWS)]
    return wins


def _embed(samples, a, b):
    ex = _get_extractor()
    st = ex.create_stream()
    st.accept_waveform(SAMPLE_RATE, samples[a:b])
    st.input_finished()
    if not ex.is_ready(st):
        return None
    v = ex.compute(st)
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cos(u, v):
    return sum(a * b for a, b in zip(u, v)) / ((math.sqrt(sum(a * a for a in u)) or 1.0) *
                                                (math.sqrt(sum(b * b for b in v)) or 1.0))


def embed_windows(samples):
    """[(length_in_samples, unit_vector)] for each speech window."""
    out = []
    for a, b in speech_windows(samples):
        v = _embed(samples, a, b)
        if v:
            out.append((b - a, v))
    return out


class Voiceprint:
    """Running average of one voice, stored as a sum so it can keep learning.
    `embed` is injectable so the decision logic can be tested without audio."""

    def __init__(self, path, embed=embed_windows):
        self.path = Path(path)
        self.embed = embed
        d = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}
        self.sum = d.get('sum')
        self.files = d.get('files', [])
        self.self_scores = d.get('self_scores', [])

    def cutoffs(self):
        """(me_at_or_above, other_below)"""
        sc = sorted(self.self_scores)
        low = sc[int(len(sc) * SELF_PCT)] if len(sc) >= 10 else 0.6
        me = min(max(low, CUTOFF_CLAMP[0]), CUTOFF_CLAMP[1])
        return me, me - MARGIN

    @property
    def ready(self):
        return bool(self.sum) and len(self.files) >= MIN_PRINT_FILES

    def learn(self, key, samples):
        """Add one recording that is only me. Returns seconds of speech used."""
        if key in self.files or len(self.files) >= MAX_LEARN_FILES:
            return 0
        wins = self.embed(samples)
        if self.ready:      # don't let a stray background voice into the print
            wins = [(n, v) for n, v in wins if cos(v, self.sum) >= self.cutoffs()[1]]
        if len(wins) < 2:
            return 0
        mean = [sum(v[i] for _, v in wins) / len(wins) for i in range(len(wins[0][1]))]
        ref = self.sum if self.sum else mean    # score against the print BEFORE adding this one
        self.self_scores = (self.self_scores + [round(cos(v, ref), 3) for _, v in wins])[-MAX_SELF_SCORES:]
        self.sum = [a + b for a, b in zip(self.sum, mean)] if self.sum else mean
        self.files.append(key)
        self.save()
        return sum(n for n, _ in wins) / SAMPLE_RATE

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({'model': MODEL_PATH.name, 'files': self.files,
                                         'self_scores': self.self_scores,
                                         'sum': [round(x, 6) for x in self.sum]}), encoding='utf-8')

    def check(self, samples):
        """'others' | 'solo' | None (unsure), plus a short reason."""
        if not self.ready:
            return None, f'voiceprint still learning ({len(self.files)}/{MIN_PRINT_FILES} recordings)'
        wins = self.embed(samples)
        total = sum(n for n, _ in wins) / SAMPLE_RATE
        if total < MIN_SPEECH_S:
            return None, 'too little speech to tell whose voice'
        me_at, other_below = self.cutoffs()
        me = other = 0.0
        for n, v in wins:
            c = cos(v, self.sum)
            if c >= me_at:
                me += n
            elif c < other_below:
                other += n
        share = other / (me + other) if me + other else 0
        if me + other < total * SAMPLE_RATE * 0.5:
            return None, 'voices unclear'
        if share >= OTHERS_SHARE:
            return 'others', f'other voices ({share:.0%} of the talking)'
        if share <= SOLO_SHARE:
            return 'solo', 'only your voice'
        return None, f'mostly you, some other voice ({share:.0%})'
