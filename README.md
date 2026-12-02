# Live English Conversation Copilot

Listens to a live English conversation (in person, or a Teams call played through your laptop
speakers), shows a running transcript with Vietnamese translation, and suggests 2-3 natural
replies you can say right away. After the session you can review new vocabulary and compare
what you said with what was suggested.

```
Browser (Chrome/Edge)                      FastAPI backend                    Gemini
 Web Speech API (en-US) ── final text ──▶  /ws  ── one streamed call ──▶  translation +
 partials shown in place                   turns, SQLite history          2-3 suggestions
 transcript + cards  ◀── streamed JSON ──                              ◀── (JSON Lines)
```

- Speech-to-text runs **in the browser** (Web Speech API). The server only ever receives text.
  See [Privacy](#privacy) for what that means in practice.
- Your Gemini key stays on the server; the browser never sees it.
- Speaker turns are separated by silence gaps (1.5 s default). There is no diarization: a line is
  marked **Me** when it closely matches a suggestion you were just shown, or while
  **I'm speaking** is toggled on. Tap the **Them/Me** chip on any line to fix it; switching a
  line to *Them* asks for suggestions for it.

## Setup

Requires Python 3.12 and Chrome or Edge (desktop or Android).

```powershell
pip install -r requirements.txt
copy example.env .env
copy profile.example.json profile.json
```

1. **Get a free Gemini API key:** go to <https://aistudio.google.com/apikey>, sign in with a
   Google account, click **Create API key**, and paste it into `.env` as `GEMINI_API_KEY`.
   The free tier is rate-limited. When you hit the limit the app shows "rate limited, wait a
   moment" and tries again on the next utterance.
2. **Pick a model:** `GEMINI_MODEL` defaults to `gemini-3.8-flash`. Any current Flash model id
   from <https://ai.google.dev/gemini-api/docs/models> works. Check
   <https://ai.google.dev/gemini-api/docs/rate-limits> for your free-tier quota.
3. **Edit `profile.json`** (gitignored) with your role, topics, English level, overused phrases
   and grammar weak points. It is re-read at the start of every session.
4. **Fill in `personal_context`** in the same file: places you've traveled and favorites, hobbies,
   food likes and dislikes, family and pets (share only what you want), and `takes` (your
   real opinions on topics that keep coming up, such as AI replacing jobs, remote work, or
   living in Vietnam). See `profile.example.json` for a filled-in example.

   **The richer `personal_context` is, the better the answers to open-ended questions.** For
   "where have you traveled?" or "what do you think about X?", the app shows one short reply
   plus a full answer: a direct answer, then a concrete detail, then your opinion, and
   sometimes a question back. The full answer may only use facts from this section. When a
   fact is missing, the answer includes a highlighted **[fill in your own detail]** for you to
   complete as you speak. Expect some generic filler around those markers (the model
   occasionally adds vague claims), so the fix is to fill this section in rather than rely on
   the markers.

The env template is named `example.env` rather than `.env.example`. The org's Claude Code
policy blocks tools from touching `.env.*` files. Rename it if you prefer.

## Run

```powershell
python run.py
```

Open <http://localhost:8000> in Chrome or Edge and press **Start**.

### From your phone (same Wi-Fi)

Browsers only allow the microphone on HTTPS or `localhost`, so serve over HTTPS with a
self-signed certificate (generated automatically into `certs/`):

```powershell
python run.py --https
```

It prints a URL like `https://192.168.1.23:8443`. Open it in Chrome on your phone, tap
**Advanced → Proceed** on the certificate warning once, then press Start. If the phone can't
connect, allow Python through Windows Firewall for private networks, or run this in an admin
PowerShell:

```powershell
New-NetFirewallRule -DisplayName "EN Copilot 8443" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow -Profile Private
```

Notes:
- iPhone/Safari isn't supported: Safari's Web Speech support is unreliable for continuous
  listening. Use Chrome on Android, or the laptop.
- On Android, Chrome ends recognition after every phrase (you may hear a beep). The app
  restarts it automatically.
- There is no login. Run it only on a trusted network and stop it when you're done.

## Using it

- **Start / Stop**: starts the mic and a new session. Stopping links to the session review.
- **Status pill**: `Live · 40 ms` (WebSocket round trip), `Reconnecting…`,
  `Mic restarting…`, `Rate limited`.
- **Suggestion cards**: tap one to enlarge it while you read it out.
- **History → session → Generate summary**: overview, new vocabulary, *what you said vs.
  suggested* with a more natural version, and tips.

Data lives in `data/sessions.db` (gitignored). Delete the file to clear history.

## Input modes: Mic vs System audio (Teams desktop)

| | **Mic** (default) | **System audio** |
|---|---|---|
| What it hears | One mic hears both people (in person, or Teams played through speakers) | Teams audio is captured from Windows directly; your mic hears only you |
| Who said what | Guessed (silence gaps, matches with suggestions, Them/Me chips) | By source: system audio = Them, mic = Me |
| Latency | Fastest: live partial text, suggestions about 1.3-2.5 s after they stop | Higher: about 2-4 s, because their speech is transcribed by Gemini per segment |
| Headphones | No (the mic must hear the speakers) | Yes, recommended |
| Works on | Chrome/Edge desktop and Android | Chrome/Edge on desktop only |

Use **Mic** for in-person conversations, on your phone, or when you want the lowest latency.
Use **System audio** for Teams calls on your laptop. Speaker labels are exact, you can wear
headphones, and your pronunciation clips and evaluation only ever contain your own voice.

### Setting up System audio with the Teams desktop app

1. Run the copilot in **Chrome or Edge on the same Windows laptop** as Teams
   (`python run.py`, then open <http://localhost:8000>).
2. Choose **System audio** in the switcher above Start. The app remembers your choice.
3. Press **Start**. Chrome asks what to share: pick **Entire screen**, select your screen,
   tick **Also share system audio** at the bottom, and press **Share**. Sharing a window or
   tab doesn't work, because Teams desktop is a separate app and only "Entire screen"
   includes its audio.
4. The app stops the video right away, so nothing from your screen is recorded, rendered or
   sent. Only the audio is used: it's cut into short segments at pauses (at most about 7s
   each) and transcribed. Segments aren't stored after transcription.
   - **Transcriber:** Groq Whisper (`GROQ_WHISPER_MODEL`, default `whisper-large-v3-turbo`)
     when `GROQ_API_KEY` is set. If Groq returns an error, or no key is set, Gemini
     transcribes instead. On the Whisper path, the Vietnamese translation comes from the
     usual suggestion call.
   - **No-speech guard:** Whisper tends to invent text for music or noise (for example
     "That's the end.", "Thank you."). A segment is dropped when Whisper returns nothing
     usable: empty or punctuation-only text, a repetitive loop, a known filler phrase decoded
     with low confidence, or a decode that needed Whisper's temperature fallback. That last
     one caught every invented transcript in testing. Very noisy real speech can be dropped
     too; the log line says why.
   - Each `SYSAUDIO` log line shows which transcriber handled the segment (`tx=...`).
5. Your own voice still comes from the mic through Web Speech.
6. To stop, press Stop, or click Chrome's **Stop sharing**. If sharing stops while a session
   is running, the app switches back to Mic mode and shows a notice.

**Wear headphones in System audio mode.** Without them, the call audio from your speakers
also reaches your mic and would be transcribed twice. The app detects this when the same
words show up on both channels. It marks the mic copy as *Echo (Teams via mic)*, keeps it
out of the summary and your evaluation, and shows "wear headphones or switch to Mic mode".

Notes: Chrome on Windows labels the checkbox "Also share system audio". If it's missing, update
Chrome or use Edge. The system audio includes everything the laptop plays (notifications,
music too). Silence, music and noise are filtered out, but mute other sounds during calls.

## Latency

Every utterance logs one line on the server, and the status bar shows the total
(⏱ last word → first suggestion):

```
TIMING <uid> "<text>" | a last_word +0 | draft +310 | b final +1017 | c llm_req +311 |
  d 1st_token +1201 | e translation +1201 | f 1st_sugg +1281 | total a->f 1281ms (b->f 263ms) spec=hit
```

- **a** is the last time the interim transcript changed. Web Speech gives no word timings, so
  this is the closest available proxy for the last spoken word. **b** is when Web Speech fires
  its final result (about 1 s of silence later).
- **Speculation:** once the interim text has been stable for `SPECULATIVE_MS` (300 ms), the
  browser sends a draft and Gemini starts right away. If the final result matches it
  (`spec=hit`), that answer is kept. If it differs materially (`spec=miss`), the call is
  cancelled and fired again. Set `SPECULATIVE_MS=0` to always wait for the final.
- **Gemini time to first token (c→d)** is the dominant cost and on the free tier it alternates
  between about 1 s and 5-7 s depending on load (sometimes 503 "high demand"). When it's slow,
  no client-side change can hide it.
- Benchmark without a microphone (the STT timings are simulated, Gemini calls are real):
  `python scripts/bench_latency.py --spec --url ws://localhost:8000/ws`

### Optional: Groq as a hedged fallback

Free-tier Gemini sometimes takes 5-7 s to send its first token. To keep suggestions moving,
add a free Groq key:

1. Sign up at <https://console.groq.com> (no credit card needed), open **API Keys** and
   create a key.
2. Put it in `.env` as `GROQ_API_KEY=...`. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`,
   Groq's fast small model and its recommended replacement for the retired
   `llama-3.1-8b-instant`.

**`HEDGE_MS`** (default 1200) sets how long Gemini gets to produce its first output line,
measured from when the request was sent (speculative requests included). After that, the
same prompt also goes to Groq. If Gemini returns 429 or 503, it goes to Groq right away.
The first provider to produce a suggestion line wins and the other is cancelled. The
translation is shown from whichever provider gets there first, and a provider that goes
silent mid-answer is treated as failed. Each
suggestion card shows a small `gemini`/`groq` tag, and the TIMING line ends with
`prov=... hedge=yes(timer|error +ms)|no`. With no `GROQ_API_KEY` set, the app uses Gemini
only, exactly as before. Lower `HEDGE_MS` gives faster fallback but uses more Groq requests.

To measure how often the hedge fires and who wins, with real calls:
`python scripts/bench_latency.py --spec --hedge-report --rounds 2`

## Speaking evaluation (rubric, target level 4-5)

1. Paste your rubric's exact level descriptors into `evaluation/rubric.md`, replacing each
   `<!-- PASTE ... -->` line. Keep the headings. Until you do, the evaluation scores against
   the summary level-4 markers only and shows a warning saying so.
2. After a session, open it under **History** and click **Evaluate this session**. Gemini
   scores **your** turns (the lines marked *Me*) on Fluency, Vocabulary and Grammar. Each
   criterion gets a score from 1 to 5, 2-3 quotes from your own words as evidence, what
   separates you from level 4-5, and 2-3 things to do next session. Scores are stored per
   session, and a per-criterion trend of the last 10 evaluated sessions is shown below them.
   - **Fluency is a text proxy.** It's based on fillers, repetition, self-corrections,
     variety of connectives and turn length, all from the transcript. It can't hear pace or
     pauses, and Web Speech already removes most "um/uh".
   - **Evidence quotes are checked.** Any quote that isn't word for word from your turns is
     dropped and counted, never shown as evidence.
   - **Fix speaker labels before evaluating.** Only turns marked *Me* are scored, so check
     the Them/Me chips first.
3. **Pronunciation (opt-in).** Turn on **🎙 Clips** before pressing Start. The app records
   a short clip of each utterance next to Web Speech and keeps only the clips of your own
   turns. Clips stay in this browser tab's memory and are never saved to disk; reloading the
   page loses them, so evaluate from the same tab. Up to 10 clips are converted to WAV and
   sent to Gemini as audio. The audio model isn't told what you said: it transcribes the
   clips itself, and the score is shown only if its transcript matches what Web Speech heard
   for at least half of the clips. Otherwise the score is withheld, with the reason shown.
   This uses extra free-tier quota. Some browsers, especially Chrome on Android, won't let
   speech recognition and a recorder share the mic. If recording fails or comes back empty,
   the toggle turns itself off, says why, and live help keeps working.

Optional: `GEMINI_EVAL_MODEL` sets a different (for example stronger) model for evaluations
only.

## Privacy

- **Speech recognition:** the app itself never uploads audio, but Chrome's Web Speech API
  normally sends mic audio to Google's speech service (Edge sends it to Microsoft). If on-device
  recognition is available in your Chrome (language pack installed), the app uses it and the
  footer shows "STT on-device". Otherwise it shows "STT via browser speech service".
- **Pronunciation clips** (only if you turn them on) are short recordings of your own voice, kept in the browser tab's memory and sent to Gemini only when you click Evaluate.
- **Gemini:** each utterance from the other person, plus recent transcript context and your
  profile, is sent to the Gemini API (and, if `GROQ_API_KEY` is set, possibly to Groq). On the **free tier, Google may use this content to
  improve its products.** Don't use the app on calls that contain customer or other
  confidential data unless your organization has approved that.

## Project layout

```
app/main.py      FastAPI app: static SPA, /api/sessions*, /ws
app/session.py   per-connection logic: turns, speaker heuristic, Gemini streaming to UI
app/llm.py       Gemini calls (JSON Lines streaming, 429 retry/backoff, summary)
app/db.py        SQLite: sessions, turns, shown suggestions, cached summaries
app/profile.py   loads profile.json into the system prompt
static/stt.js    STT interface + Web Speech provider (add Azure/Whisper providers here)
static/app.js    live view + router; static/history.js review view
run.py           runner (localhost, or --https on the LAN with a self-signed cert)
```

Lint/format: `ruff check . && ruff format .`
