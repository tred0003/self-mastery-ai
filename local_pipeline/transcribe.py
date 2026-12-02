"""Speech-to-text with faster-whisper, on this PC. GPU if it works, CPU if not.

Voice recordings never leave the machine as audio. Choices that came from
testing on real recordings, not defaults:

- Model: large-v3-turbo on a GPU, small.en on CPU.
- Greedy decoding on CPU (beam 1): half the time of beam 5, same words on a
  2-minute test recording.
- NOT BatchedInferencePipeline: it was faster, but it dropped a third of the
  words from that same recording.
- VAD filter on, plus an `initial_prompt` with the user's own vocabulary
  (names, jargon) so Whisper spells them right more often.
- The GPU is tried once. If CUDA isn't usable (no card, missing DLLs), the
  run remembers that and stays on CPU instead of failing on every file.
"""
SAMPLE_RATE = 16000
_models = {}


def get_model(name, device):
    if device in _models:
        return _models[device]
    from faster_whisper import WhisperModel
    if name == 'auto':
        name = 'large-v3-turbo' if device == 'cuda' else 'small.en'
    print(f'  loading Whisper {name} on {device} (first time downloads it)...')
    m = WhisperModel(name, device=device, compute_type='float16' if device == 'cuda' else 'int8')
    _models[device] = m
    return m


def load_audio(path):
    """16 kHz mono samples, decoded once and reused (length, snippet, transcript)."""
    from faster_whisper import decode_audio
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE)


def transcribe(samples, state, prompt='', vocabulary='', model='auto', beam_size=None, quick=False):
    """quick = a 12-second label check: greedy, no batching.
    state is a dict kept for the run (remembers 'cpu_only')."""
    prompt = (prompt + ' ' + ', '.join(v.strip() for v in vocabulary.split(',') if v.strip())).strip()
    if 'cpu_only' not in state:
        try:        # no usable GPU: don't load the big model just to watch it fail
            import ctranslate2
            state['cpu_only'] = ctranslate2.get_cuda_device_count() == 0
        except Exception:
            state['cpu_only'] = False
    last = None
    for device in (['cpu'] if state['cpu_only'] else ['cuda', 'cpu']):
        try:
            m = get_model(model, device)
            beam = 1 if quick else (beam_size or (5 if device == 'cuda' else 1))
            segments, _ = m.transcribe(samples, language='en', vad_filter=True,
                                       initial_prompt=prompt or None, beam_size=beam)
            return ' '.join(s.text.strip() for s in segments).strip()
        except Exception as e:      # no GPU / missing CUDA DLLs -> CPU
            last = e
            if device == 'cuda':
                print(f'  GPU unavailable ({str(e).splitlines()[0][:90]}), using CPU')
                state['cpu_only'] = True
    raise last
