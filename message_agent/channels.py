"""Webhooks: WhatsApp (Meta Cloud API) and SMS (Twilio) -> agent.think().

Both channels share one pipeline (_process): allow-list the sender, take the
cross-process lock, de-duplicate by message id, run the agent, remember the
turn, send the reply.

Security, because these URLs are public:
- WhatsApp POSTs must carry a valid X-Hub-Signature-256 (HMAC-SHA256 of the
  raw body with the app secret); Twilio POSTs a valid X-Twilio-Signature
  (HMAC-SHA1 over the public URL + sorted form params). Anything else: 403.
- Only numbers in WA_ALLOWED_FROM / SMS_ALLOWED_FROM get an answer.
- Bodies over 1 MB are refused before they're read.
- Twilio media redirects to a signed storage URL, so credentials are attached
  with add_unredirected_header - they never follow the redirect.

Latency: both webhooks answer at once and do the work on a thread. Meta re-sends
slow webhooks; Twilio gives up after 15 s. The reply goes out separately.

Config: WA_ACCESS_TOKEN, WA_APP_SECRET, WA_VERIFY_TOKEN, WA_PHONE_NUMBER_ID,
WA_ALLOWED_FROM; TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM,
TWILIO_WEBHOOK_URL, SMS_ALLOWED_FROM.
"""
import base64
import hashlib
import hmac
import json
import logging
import threading
import urllib.parse
import urllib.request

from flask import request

from . import agent
from .agent import _cfg

log = logging.getLogger(__name__)
MAX_BODY = 1024 * 1024


def digits(s):
    return ''.join(ch for ch in str(s or '') if ch.isdigit())


def allowed(sender):
    raw = _cfg('WA_ALLOWED_FROM') + ',' + _cfg('SMS_ALLOWED_FROM')
    return sender in {digits(x) for x in raw.split(',') if digits(x)}


def _process(channel, sender, msg_id, get_input, send):
    """get_input() -> (text, image|None), or None to skip quietly."""
    if not allowed(sender):
        log.warning('ignored %s message from an unknown number', channel)
        return
    try:
        with agent.serial():
            if not agent.claim(f'{channel}:{msg_id}'):
                return
            got = get_input()
            if got is None:
                return
            text, image = got
            reply = agent.think(text, image, channel)
            agent.remember(text or '(photo)', reply)
            send(sender, reply)
    except Exception:
        log.exception('failed handling a %s message', channel)
        try:
            send(sender, 'Something broke on the server, some of that may not have saved.')
        except Exception:
            pass


# ---------------------------------------------------------------- WhatsApp
def _graph(path, body=None, raw=False):
    url = path if path.startswith('https://') else \
        f"https://graph.facebook.com/{_cfg('WA_GRAPH_VERSION', 'v24.0')}/{path}"
    req = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + _cfg('WA_ACCESS_TOKEN')})
    if body is not None:
        req.data = json.dumps(body).encode()
        req.add_header('Content-Type', 'application/json')
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
        return (data, r.headers.get('Content-Type', '')) if raw else json.loads(data or b'{}')


def send_whatsapp(to, text):
    text = (text or '').strip() or 'Done.'
    for i in range(0, len(text), 4000):        # WhatsApp caps a message at 4096
        _graph(f"{_cfg('WA_PHONE_NUMBER_ID')}/messages", {
            'messaging_product': 'whatsapp', 'to': digits(to), 'type': 'text', 'text': {'body': text[i:i + 4000]}})


def _wa_media(media_id):
    meta = _graph(media_id)
    data, ctype = _graph(meta['url'], raw=True)
    return data, (meta.get('mime_type') or ctype or 'image/jpeg').split(';')[0]


def wa_signature_ok(raw, sent, secret):
    if not secret or not sent.startswith('sha256='):
        return False
    want = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sent[7:], want)


def _wa_handle(msg):
    sender = digits(msg.get('from'))

    def get_input():
        kind = msg.get('type')
        if kind == 'text':
            return (msg.get('text') or {}).get('body', ''), None
        if kind == 'image':
            return (msg.get('image') or {}).get('caption', ''), _wa_media(msg['image']['id'])
        if kind in ('audio', 'voice'):
            send_whatsapp(sender, "I can't hear voice notes yet. Send it as a text message.")
        return None

    _process('wa', sender, msg.get('id') or '', get_input, send_whatsapp)


# ---------------------------------------------------------------- Twilio SMS
def _twilio_auth():
    raw = f"{_cfg('TWILIO_ACCOUNT_SID')}:{_cfg('TWILIO_AUTH_TOKEN')}".encode()
    return 'Basic ' + base64.b64encode(raw).decode()


def twilio_signature_ok(url, form, sent, token):
    """Twilio signs the public URL plus every POST param sorted by name (HMAC-SHA1,
    base64). The URL is the one Twilio called, not what Flask sees behind a proxy."""
    if not token or not sent:
        return False
    payload = url + ''.join(k + v for k in sorted(form) for v in form.getlist(k))
    want = base64.b64encode(hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()).decode()
    return hmac.compare_digest(sent, want)


def send_sms(to, text):
    text = (text or '').strip() or 'Done.'
    for i in range(0, len(text), 1500):
        body = urllib.parse.urlencode({'To': '+' + digits(to), 'From': _cfg('TWILIO_FROM'),
                                       'Body': text[i:i + 1500]}).encode()
        req = urllib.request.Request(
            f"https://api.twilio.com/2010-04-01/Accounts/{_cfg('TWILIO_ACCOUNT_SID')}/Messages.json",
            data=body, headers={'Authorization': _twilio_auth()})
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()


def _sms_media(url):
    req = urllib.request.Request(url)
    req.add_unredirected_header('Authorization', _twilio_auth())   # never sent to the redirect target
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read(), (r.headers.get('Content-Type') or 'image/jpeg').split(';')[0]


def _sms_handle(form):
    sender = digits(form.get('From'))

    def get_input():
        text = (form.get('Body') or '').strip()
        image = None
        for i in range(int(form.get('NumMedia') or 0)):
            if (form.get(f'MediaContentType{i}') or '').startswith('image/'):
                image = _sms_media(form[f'MediaUrl{i}'])
                break
        return (text, image) if (text or image) else None

    _process('sms', sender, form.get('MessageSid') or '', get_input, send_sms)


# ---------------------------------------------------------------- routes
def register(app):
    @app.get('/webhooks/whatsapp')
    def wa_verify():
        # Meta's one-time handshake when the webhook URL is saved in its dashboard
        token = _cfg('WA_VERIFY_TOKEN')
        if (request.args.get('hub.mode') == 'subscribe' and token
                and hmac.compare_digest(request.args.get('hub.verify_token', ''), token)):
            return request.args.get('hub.challenge', ''), 200
        return 'forbidden', 403

    @app.post('/webhooks/whatsapp')
    def wa_incoming():
        if (request.content_length or 0) > MAX_BODY:
            return 'too big', 413
        raw = request.get_data()
        if not wa_signature_ok(raw, request.headers.get('X-Hub-Signature-256', ''), _cfg('WA_APP_SECRET')):
            return 'bad signature', 403
        try:
            payload = json.loads(raw or b'{}')
        except ValueError:
            return 'bad json', 400
        for entry in payload.get('entry', []):
            for change in entry.get('changes', []):
                for msg in (change.get('value') or {}).get('messages') or []:
                    threading.Thread(target=_wa_handle, args=(msg,), daemon=True).start()
        return 'ok', 200

    @app.post('/webhooks/sms')
    def sms_incoming():
        if (request.content_length or 0) > MAX_BODY:
            return 'too big', 413
        if not twilio_signature_ok(_cfg('TWILIO_WEBHOOK_URL'), request.form,
                                   request.headers.get('X-Twilio-Signature', ''), _cfg('TWILIO_AUTH_TOKEN')):
            return 'bad signature', 403
        threading.Thread(target=_sms_handle, args=(request.form.to_dict(),), daemon=True).start()
        # Empty TwiML: the reply is sent separately once the agent is done
        return '<?xml version="1.0" encoding="UTF-8"?><Response></Response>', 200, {'Content-Type': 'text/xml'}
