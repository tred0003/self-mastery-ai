# Self Mastery: the AI layer

The AI parts of **Self Mastery**, a personal habit-tracking app I built and use every day: an iOS app (Expo/React Native) and a Flask backend on AWS Lightsail, in daily use since April 2026.

The full app is private because it holds my own journal, health and family data. This repo pulls out **every piece that calls a model**, with the personal data removed, and adds a small demo backend so the agent runs on its own. There's no audio or real data in here, and every test runs offline against a scripted fake Claude client.

```
pytest            # 41 tests, no API key, no network, no audio
```

## What's in here

| Feature | Model | Where it runs | What it does |
|---|---|---|---|
| [Message agent](message_agent/agent.py) | Claude (tool use, vision) | server | I speak a note into my smart glasses (voice only, no camera) → WhatsApp/SMS → an agent that logs to the app and answers questions about my data, out loud. Photos (a meal, a workout screen) come from my phone |
| [Lift coach](claude_features/lift_coach.py) | Claude (structured output) | server | Reads 8 weeks of training plus the app's own safety-rule output and writes a coach's read |
| [Ride reader](claude_features/ride_reader.py) | Claude (vision + structured output) | server | Photo of a Peloton summary screen → ride numbers, confirmed by me before they're saved |
| [Dream tagger](claude_features/dream_tagger.py) | Claude (structured output) | server | Groggy voice-memo transcript → clean journal entry + countable tags, lucidity 0-4, "dream signs" |
| [Transcription](local_pipeline/transcribe.py) | Whisper (faster-whisper) | my PC | Voice recorder audio → text, GPU with CPU fallback |
| [Voiceprint](local_pipeline/voiceprint.py) | Speaker embeddings (sherpa-onnx) | my PC | Privacy filter: if anyone else's voice is on a recording, it's set aside on my PC and never uploaded or sent to a cloud model |
| [Local LLM](local_pipeline/local_llm.py) | gemma3:4b via Ollama | my PC | Sorts my solo memos into dream vs journal, and writes private journal summaries |

## Architecture

```mermaid
flowchart LR
    subgraph Glasses["Smart glasses (voice only)"]
        V[my voice] --> M[WhatsApp / SMS]
    end
    M -->|signed webhook| W[channels.py<br/>verify · allow-list · dedupe]
    W --> A[agent.py<br/>Claude tool loop]
    A -->|writes: real /api routes| APP[(app backend)]
    A -->|reads: read_app catalog| APP
    A -->|reply| M

    subgraph PC["My PC (private data stays here)"]
        R[my voice memos] --> VP[voiceprint]
        VP -->|anyone else's voice| X[kept on my PC<br/>never uploaded]
        VP -->|only me| T[Whisper]
        T --> L[local LLM<br/>classify]
        L -->|journal| S[local LLM<br/>summarize] --> E[encrypt] --> APP
        L -->|dream| APP
        L -->|unsure| H[ask me]
    end
    APP -->|dream transcript| D[Claude dream tagger]
    PH[phone app] -->|ride photo| RR[Claude ride reader]
    PH -->|coach me| LC[Claude lift coach]
```

## Design decisions worth reading

**Which model runs where comes from privacy, not cost.** Journal entries are encrypted before they leave my PC, so their summaries have to be written there, by a small local model. Dreams are fine to send to Claude. That makes one filing mistake much worse than the others: a journal entry misfiled as a dream gets sent to Claude. So [`decide()`](local_pipeline/local_llm.py) only auto-files a dream when the local model says "dream" *and* it was recorded in the morning. Everything uncertain goes to me.

**Other people's voices never leave my PC.** The voiceprint runs *before* transcription. If a recording has anyone else's voice on it, it's set aside locally, any text made while sorting it is thrown away, and nothing from it is uploaded or sent to a cloud model. Only memos that are clearly just me move on.

**The agent writes through the app's real routes.** Every tool call goes through the same `/api` routes the phone uses (via Flask's test client with the app's token). It never writes the data files directly, so every validation rule the phone app hits applies to the agent automatically. A test checks that a bad mood score is refused by the *route*, not by the agent.

**One read tool covers the whole app.** `read_app` takes any path from an allow-listed catalog of GET endpoints, so the catalog is the security boundary. When a response is too big, it returns a *shape map* (keys and sizes, labels for list items) and the model reads again with `select=["dotted.paths"]`. In the real app that covers 36 endpoints, including a large fantasy-football report, without flooding the context. Making a new tab askable means adding one catalog line.

**Failures are honest.** The agent records every write that succeeds. If Claude fails mid-turn, the spoken reply says what *did* save ("Couldn't reach Claude. Already saved: log exercise."). Tool errors go back to the model as `is_error` results so it can recover, for example by looking up an id, instead of the whole turn failing.

**Claude advises on top of deterministic rules and can't override them.** The lift coach gets the raw log *and* the output of the app's own injury rules (weight-jump limits, overuse, deload timing), and the prompt says those rules stand. Claude adds judgment but can't argue past a safety check.

**Structured output everywhere, then validated anyway.** Every single-shot Claude call goes through one [`structured_call()`](claude_features/structured.py) that returns JSON matching a schema. Values are still checked after they come back: a schema-valid `avg_watts: -5` gets dropped, and vividness is clamped to 1-5. The ride reader returns `null` for anything it can't see rather than guessing, and `is_ride: false` for a photo that isn't a ride summary.

**Tags you can count.** The dream tagger's prompt includes the journal's existing tag vocabulary, most-used first, and asks the model to reuse exact spellings. Without that, "being chased", "chased" and "someone chasing me" split one pattern three ways and the stats page counts nothing.

**My hand edits always win.** If I graded a dream's lucidity or edited its signs by hand, re-tagging never overwrites them. Old dreams get a second, narrower call (signs + lucidity only) so their titles and my edits survive. That backfill runs under a time budget (the server kills requests at 120 s). It also separates per-dream errors (mark it, skip it) from errors that would hit every dream (stop the batch).

**Refusals fall back instead of failing.** Every Claude call sets `fallbacks="default"`, so a safety-classifier decline re-runs on another model server-side. Dream transcripts can be dark, and a nightmare shouldn't come back as an error.

## What testing changed (small models)

- **Reasoning before the label.** llama3.2:3b called an obvious dream "unclear" until the prompt asked for one sentence of reasoning *before* the label. With that, gemma3:4b and qwen2.5:7b both got 6/6 on my test memos. gemma is smaller and takes about 7 s per memo on a laptop, so it's the default. Six memos is a smoke test, not an eval.
- **A temperature ladder for loops.** On a repetitive ramble, a small model at low temperature can loop until Ollama aborts ("token repeat limit reached", HTTP 500). Retries step 0.2 → 0.5 → 0.8 with a repeat penalty.
- **Whisper settings came from a real 2-minute recording.** On CPU, greedy decoding gave the same words as beam 5 in half the time. `BatchedInferencePipeline` was faster but dropped a third of the words, so it's off.
- **The voiceprint cutoff is learned, not hard-coded.** How "me" scores depends on the mic and the room, so the print keeps my own scores, and "someone else" means well under my usual low end. Windows in the grey zone are ignored rather than guessed.

## Webhook security

These URLs are public, so `channels.py` refuses anything that isn't signed. WhatsApp requests need an HMAC-SHA256 of the raw body; Twilio requests need an HMAC-SHA1 over the public URL plus the sorted form fields. Only allow-listed phone numbers get an answer, and bodies over 1 MB are rejected before they're read. Both webhooks answer right away and do the work on a thread, because Meta re-sends slow webhooks and Twilio gives up after 15 s. A cross-process file lock keeps "walked 30" and then "make that 45" in order across gunicorn workers.

## Running it

```bash
pip install -r requirements.txt
pytest

# Talk to the agent from the command line (needs ANTHROPIC_API_KEY)
python -m message_agent.agent "walked 30 minutes, mood is a 7"
python -m message_agent.agent "how many minutes did I walk this week?"

# The webhooks (needs the WhatsApp/Twilio values in .env.example)
python -m message_agent.server
```

The local pipeline needs `faster-whisper`, `sherpa-onnx` and [Ollama](https://ollama.com) (`ollama pull gemma3:4b`). Its tests stub the models, so they run without any of those installed.

## Not in this repo

The rest of Self Mastery: the iOS app, the other tabs and their data, encryption of the journal, the recorder ingest CLI that ties the local pipeline together, and deployment. The demo backend in `message_agent/demo_app.py` stands in for the real one with four tabs (to-dos, exercise, mood, food).
