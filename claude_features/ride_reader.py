"""Ride reader: a photo of a Peloton ride summary -> numbers, via Claude vision.

Flow in the app: snap the bike screen -> Claude reads it -> the user CONFIRMS
-> logged as a ride. The model never writes to the log by itself.

Choices worth noting:
- "Never guess a number": every field is nullable, and the prompt says null
  when it isn't visible. A wrong average-watts number is worse than a blank.
- `is_ride` lets the model say "this isn't a ride summary" instead of
  inventing one from a photo of a cat.
- The image type is sniffed from its magic bytes, not trusted from the client.
- Every number is range-checked after the model returns it (belt and braces:
  schema-valid is not the same as sane).
- Effort is low: this is reading, not reasoning.
"""
import base64
from datetime import date

from .structured import structured_call

FIELDS = ('minutes', 'distance_mi', 'output_kj', 'avg_watts', 'avg_cadence',
          'avg_resistance', 'avg_hr', 'calories', 'strive_score')

SCHEMA = {
    'type': 'object',
    'properties': {
        'is_ride': {'type': 'boolean'},
        'date': {'type': ['string', 'null']},
        'class_title': {'type': ['string', 'null']},
        'instructor': {'type': ['string', 'null']},
        **{k: {'type': ['number', 'null']} for k in FIELDS},
    },
    'required': ['is_ride', 'date', 'class_title', 'instructor', *FIELDS],
    'additionalProperties': False,
}

SYSTEM = """You read workout numbers off a photo or screenshot of a Peloton bike ride summary (the bike's screen, the Peloton app, or a phone photo of either - it may be angled, glary or partly cut off).

Return only what is actually shown; use null for anything not visible. Never guess a number.
- is_ride: false if the image is not a cycling workout summary.
- date: YYYY-MM-DD only if a date is shown.
- minutes: ride length in minutes (a 20 min class is 20; "32:15" elapsed is 32.25).
- distance_mi: miles (convert km if shown in km).
- output_kj: Total Output in kJ.
- avg_watts / avg_cadence (rpm) / avg_resistance (%) / avg_hr (bpm): the AVERAGE values, not max.
- calories: kcal. strive_score: Strive Score if shown."""


def sniff_media_type(b64):
    """The image type from its first bytes, or None if it isn't an image we take."""
    try:
        head = base64.b64decode(b64[:32] + '=' * (-len(b64[:32]) % 4))
    except ValueError:
        return None
    if head.startswith(b'\x89PNG'):
        return 'image/png'
    if head.startswith(b'\xff\xd8'):
        return 'image/jpeg'
    if head[8:12] == b'WEBP':
        return 'image/webp'
    if head.startswith(b'GIF'):
        return 'image/gif'
    return None


def _num(v, lo=0, hi=100000):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return round(x, 2) if lo <= x <= hi else None


def clean(out):
    """Model output -> a ride the app can show for confirmation."""
    ride = {k: _num(out.get(k)) for k in FIELDS}
    ride['class_title'] = (out.get('class_title') or '')[:120]
    ride['instructor'] = (out.get('instructor') or '')[:60]
    try:
        ride['date'] = date.fromisoformat(out.get('date') or '').isoformat()
    except ValueError:
        ride['date'] = None
    return ride


def read_ride(image_b64, client=None):
    """-> (ride dict, error). image_b64 may carry a data: URL prefix."""
    b64 = (image_b64 or '').split(',')[-1]
    if not b64:
        return None, 'No image'
    media = sniff_media_type(b64)
    if not media:
        return None, 'Use a JPEG or PNG photo'
    out, _model, err = structured_call(SYSTEM, SCHEMA, [
        {'type': 'image', 'source': {'type': 'base64', 'media_type': media, 'data': b64}},
        {'type': 'text', 'text': 'Read this ride summary.'},
    ], effort='low', max_tokens=4000, client=client)
    if err:
        return None, err
    if not out.get('is_ride'):
        return None, "That doesn't look like a ride summary."
    return clean(out), None
