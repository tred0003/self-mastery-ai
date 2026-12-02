"""One structured Claude call -> (dict, model, error).

Every single-shot Claude feature in the app (lift coach, ride reader, dream
tagger) goes through this. Three things it guarantees:

1. The answer is JSON that matches `schema` (structured outputs), so callers
   never regex a reply.
2. A safety-classifier decline re-runs on another model server-side
   (`fallbacks="default"`) instead of failing - dream transcripts can be dark,
   and a nightmare shouldn't come back as an error.
3. Failures come back as a short, human sentence (shown in the phone app),
   never a stack trace, and the specific exception types are caught
   most-specific first so a bad key doesn't read like a network blip.

No retries on purpose: the web server kills a request at 120 s, and a retried
100 s call would blow straight past that.
"""
import json
import os

MODEL = 'claude-opus-5-5'
TIMEOUT_S = 100.0


def structured_call(system, schema, content, effort='medium', max_tokens=16000, client=None):
    """content: a prompt string, or a list of content blocks (e.g. an image + text).
    Returns (parsed_dict | None, model_that_answered | None, error_sentence | None)."""
    try:
        import anthropic
    except ImportError:
        return None, None, "The anthropic package isn't installed."
    if client is None:
        if not os.environ.get('ANTHROPIC_API_KEY'):
            return None, None, 'No API key on the server yet (ANTHROPIC_API_KEY).'
        client = anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            system=system,
            output_config={'effort': effort, 'format': {'type': 'json_schema', 'schema': schema}},
            messages=[{'role': 'user', 'content': content}],
        )
    except anthropic.BadRequestError:
        return None, None, "Claude couldn't take that input (too big?)."
    except anthropic.AuthenticationError:
        return None, None, "The server's API key was rejected."
    except anthropic.RateLimitError:
        return None, None, 'Rate limited or out of credits - try again later.'
    except anthropic.APIStatusError as e:
        return None, None, f'Claude API error {e.status_code}.'
    except anthropic.APIConnectionError:
        return None, None, "Couldn't reach Claude - try again."

    if resp.stop_reason == 'refusal':          # the whole fallback chain declined
        return None, None, 'Claude declined this one.'
    text = next((b.text for b in resp.content if b.type == 'text'), '')
    try:
        return json.loads(text), resp.model, None
    except ValueError:
        return None, None, 'Got a garbled answer - try again.'
