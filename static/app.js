// Live English Copilot — live view (browser STT -> WebSocket -> transcript + suggestions) and router.
import { renderHistory } from "./history.js";
import { createSTT, sttSupported } from "./stt.js";
import * as clips from "./clips.js";
import * as sysaudio from "./sysaudio.js";

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ---------------------------------------------------------------- state
const S = {
  running: false,
  ws: null,
  sessionId: null,
  reconnectAttempt: 0,
  reconnectTimer: null,
  pingTimer: null,
  rtt: null,
  outbox: [], // utterances queued while the socket is down
  stt: null,
  sttState: "idle",
  sttDetail: "",
  wakeLock: null,
  batch: null,
  rateLimitedUntil: 0,
  forceMe: false,
  // latency instrumentation
  clockOffset: 0, // server clock - client clock (ms), from the lowest-RTT ping
  bestRtt: Infinity,
  uidSeq: 0,
  timings: new Map(), // uid -> {a, b, e, f, reported}
  batchUid: "",
  // speculative firing: send a draft once the interim text is stable for specMs
  specMs: 0,
  curUid: null, // id of the utterance being spoken (assigned at its first interim)
  curTurn: null, // {uid, turnId, base}: turn that already shows the current utterance
  specTimer: null,
  lastDraft: "",
};
const newUid = () => `${Date.now().toString(36)}-${++S.uidSeq}`;

// ---------------------------------------------------------------- status pill
function setStatus(state, text) {
  $("#status").dataset.state = state;
  $("#status-text").textContent = text;
}
function refreshStatus() {
  if (!S.running) return setStatus("idle", "Idle");
  if (!S.ws || S.ws.readyState !== WebSocket.OPEN) return setStatus("warn", "Reconnecting…");
  if (S.sttState === "error") return setStatus("err", "Mic/STT error");
  if (Date.now() < S.rateLimitedUntil) return setStatus("warn", "Rate limited, wait a moment");
  if (S.sttState === "restarting") return setStatus("warn", "Mic restarting…");
  const parts = ["Live"];
  if (S.rtt != null) parts.push(`${S.rtt} ms`);
  if (S.lastTotal != null) parts.push(`⏱ ${(S.lastTotal / 1000).toFixed(2)}s`);
  setStatus("ok", parts.join(" · "));
}

// ---------------------------------------------------------------- websocket
function wsUrl() {
  return `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`;
}

function connect() {
  clearTimeout(S.reconnectTimer);
  if (S.ws && (S.ws.readyState === WebSocket.OPEN || S.ws.readyState === WebSocket.CONNECTING)) return;
  const ws = new WebSocket(wsUrl());
  S.ws = ws;
  refreshStatus();

  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", session_id: S.sessionId }));
  };
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
  ws.onclose = () => {
    if (S.ws !== ws) return;
    clearInterval(S.pingTimer);
    if (S.running) scheduleReconnect();
    refreshStatus();
  };
  ws.onerror = () => {}; // onclose follows
}

function scheduleReconnect() {
  clearTimeout(S.reconnectTimer);
  const delay = Math.min(8000, 500 * 2 ** S.reconnectAttempt++);
  S.reconnectTimer = setTimeout(connect, delay);
}

function isOpen() {
  return S.ws && S.ws.readyState === WebSocket.OPEN && S.sessionId;
}

function send(obj) {
  if (isOpen()) S.ws.send(JSON.stringify(obj));
}

function sendUtterance(msg) {
  if (isOpen()) S.ws.send(JSON.stringify(msg));
  else S.outbox.push(msg); // flushed after the next "session" message
}

function startPing() {
  clearInterval(S.pingTimer);
  const ping = () => send({ type: "ping", t: performance.now() });
  ping();
  S.pingTimer = setInterval(ping, 3000);
}

// ---------------------------------------------------------------- message handling
function handle(m) {
  switch (m.type) {
    case "session":
      S.sessionId = m.session_id;
      S.specMs = m.speculative_ms || 0;
      S.reconnectAttempt = 0;
      if (S.forceMe) send({ type: "force_speaker", speaker: "me" });
      send({ type: "mode", mode: S.activeMode });
      for (const u of S.outbox.splice(0)) S.ws.send(JSON.stringify(u));
      startPing();
      if (!m.llm_configured) showNotice("GEMINI_API_KEY is not set: no translation or suggestions.");
      break;
    case "pong": {
      const rtt = performance.now() - m.t;
      S.rtt = Math.round(rtt);
      if (m.st && rtt <= S.bestRtt) {
        // NTP-style: server time at the midpoint of the round trip.
        S.bestRtt = rtt;
        S.clockOffset = m.st - (Date.now() - rtt / 2);
      }
      break;
    }
    case "turn":
      renderTurn(m);
      clips.onTurn(m.uid, m.turn_id, m.speaker, S.sessionId);
      break;
    case "translation":
      renderTranslation(m.turn_id, m.vi, m.partial);
      if (!m.partial) stamp(S.batchUid, "e");
      break;
    case "speaker_set":
      setTurnSpeaker(m.turn_id, m.speaker);
      clips.onSpeakerSet(m.turn_id, m.speaker);
      break;
    case "suggestions_start":
      startBatch(m);
      break;
    case "kind":
      // Open question: the second card will be a full answer, so make its placeholder tall.
      if (m.batch === S.batch && m.kind === "open") {
        const sk = sugg().querySelector('.skeleton[data-index="1"]');
        if (sk) {
          sk.classList.add("long");
          sk.querySelector(".label").textContent = "full answer coming…";
        }
      }
      break;
    case "suggestion":
      if (m.batch === S.batch) {
        renderCard(m.index, m);
        if (stamp(m.uid || S.batchUid, "f")) maybeReportTiming(m.uid || S.batchUid);
      }
      break;
    case "suggestions_done":
      if (m.batch === S.batch) {
        finishBatch(m);
        const t = S.timings.get(S.batchUid);
        if (t && t.f == null && !m.cancelled) {
          t.noSugg = true; // log even when no suggestion came back
          maybeReportTiming(S.batchUid);
        }
      }
      break;
    case "rate_limited":
      onRateLimited(m);
      break;
    case "error":
      showNotice(m.message);
      break;
    case "sys_status":
      $("#sys-status").textContent = m.pending ? `Them: transcribing system audio… (${m.pending})` : "";
      break;
    case "echo_warning":
      $("#echo-hint").hidden = false;
      break;
  }
  refreshStatus();
}

// ---------------------------------------------------------------- latency instrumentation
// Stamps are client-clock epoch ms; converted to server clock when reported so the server
// can print one timeline per utterance next to its own (c) request / (d) first-token stamps.
function stamp(uid, key) {
  const t = uid && S.timings.get(uid);
  if (!t || t[key] != null) return false;
  t[key] = Date.now();
  return true;
}

// With speculation the first suggestion can render before the STT final arrives, so report
// once both b (final) and f (first suggestion) are known.
function maybeReportTiming(uid) {
  const t = S.timings.get(uid);
  if (t && !t.reported && t.b != null && (t.f != null || t.noSugg)) {
    t.reported = true;
    reportTiming(uid);
  }
}

function reportTiming(uid) {
  const t = S.timings.get(uid);
  if (!t) return;
  const toServer = (v) => (v == null ? null : v + S.clockOffset);
  send({
    type: "timing", uid,
    a: toServer(t.a), b: toServer(t.b), e: toServer(t.e), f: toServer(t.f),
  });
  if (t.f != null) {
    S.lastTotal = t.f - (t.a ?? t.b);
    $("#latency").textContent =
      `last word → suggestion ${(S.lastTotal / 1000).toFixed(2)}s` +
      (t.b != null ? ` (final → suggestion ${((t.f - t.b) / 1000).toFixed(2)}s)` : "");
  }
}

function onRateLimited(m) {
  const secs = Math.ceil(m.retry_in || 5);
  S.rateLimitedUntil = Date.now() + secs * 1000;
  if (m.gave_up) {
    showNotice(`Gemini free-tier rate limit. Wait ~${secs}s; the next utterance will try again.`);
  } else {
    $("#sugg-meta").textContent = `rate limited, retrying in ${secs}s…`;
  }
}

// ---------------------------------------------------------------- transcript rendering
const transcript = () => $("#transcript");
let partialEl = null;

function nearBottom(node) {
  return node.scrollHeight - node.scrollTop - node.clientHeight < 80;
}
function withAutoScroll(fn) {
  const t = transcript();
  const stick = nearBottom(t);
  fn();
  if (stick) t.scrollTop = t.scrollHeight;
}

function renderPartial(text) {
  $("#transcript-empty")?.remove();
  const cur = S.curTurn && S.curTurn.uid === S.curUid ? turnNode(S.curTurn.turnId) : null;
  if (cur) {
    // A draft already created this utterance's turn: keep updating it in place.
    clearPartial();
    withAutoScroll(() => {
      cur.querySelector(".en").textContent = `${S.curTurn.base} ${text}`.trim();
      cur.classList.add("live");
    });
    return;
  }
  withAutoScroll(() => {
    if (!partialEl) {
      partialEl = el("div", "turn partial");
      partialEl.append(el("div", "en"));
    }
    transcript().append(partialEl); // always last
    partialEl.querySelector(".en").textContent = text;
  });
}

function clearPartial() {
  partialEl?.remove();
  partialEl = null;
}

function turnNode(id) {
  return transcript().querySelector(`[data-turn="${id}"]`);
}

function renderTurn(m) {
  $("#transcript-empty")?.remove();
  withAutoScroll(() => {
    let node = turnNode(m.turn_id);
    if (!node) {
      node = el("div", "turn");
      node.dataset.turn = m.turn_id;
      const meta = el("div", "meta");
      const chip = el("button", "chip");
      chip.type = "button";
      chip.title = "Tap to switch who said this";
      chip.onclick = () => {
        const next = node.dataset.speaker === "me" ? "them" : "me";
        setTurnSpeaker(m.turn_id, next);
        clips.onSpeakerSet(m.turn_id, next);
        send({ type: "set_speaker", turn_id: m.turn_id, speaker: next });
      };
      meta.append(chip);
      node.append(meta, el("div", "en"), el("div", "vi"));
      transcript().append(node);
      if (partialEl) transcript().append(partialEl); // keep partial below finished turns
    }
    node.querySelector(".en").textContent = m.en;
    node.classList.toggle("live", m.final === false);
    setTurnSpeaker(m.turn_id, m.speaker, node);
  });
  if (m.uid) S.curTurn = { uid: m.uid, turnId: m.turn_id, base: m.base || "" };
}

function renderTranslation(turnId, vi, partial) {
  const node = turnNode(turnId);
  if (!node) return;
  const v = node.querySelector(".vi");
  v.textContent = vi;
  v.classList.toggle("pending", !!partial);
}

function setTurnSpeaker(turnId, speaker, node) {
  node ??= turnNode(turnId);
  if (!node) return;
  node.dataset.speaker = speaker;
  node.classList.toggle("me", speaker === "me");
  node.querySelector(".chip").textContent =
    speaker === "me" ? "Me" : speaker === "echo" ? "Echo (Teams via mic)" : "Them";
}

// ---------------------------------------------------------------- suggestion cards
const sugg = () => $("#suggestions");

function startBatch(m) {
  S.batch = m.batch;
  S.batchUid = m.uid || "";
  const t = S.timings.get(S.batchUid);
  if (t && !t.reported) {
    // re-fired after a speculative miss: measure the call that actually answers
    t.e = null;
    t.f = null;
  }
  const en = turnNode(m.turn_id)?.querySelector(".en");
  $("#sugg-for").classList.remove("error");
  $("#sugg-for").textContent = en ? `Re: “${en.textContent}”` : "";
  $("#sugg-meta").textContent = "thinking…";
  sugg().replaceChildren();
  for (let i = 0; i < 2; i++) {
    const sk = el("div", "card skeleton");
    sk.dataset.index = i;
    sk.append(el("span", "label muted small"), el("div", "bar"), el("div", "bar"));
    sk.lastChild.style.width = "60%";
    sugg().append(sk);
  }
}

const FILL_IN = /(\[fill in[^\]]*\])/i;

// Full answers arrive as "part\npart\npart": one line per part (answer / detail / opinion /
// question back) so it can be skimmed while speaking. "[fill in your own detail]" is marked.
function renderEnglish(node, text, long) {
  node.replaceChildren();
  const parts = long ? text.split("\n") : [text];
  for (const part of parts) {
    const line = el("span", long ? "part" : null);
    for (const piece of part.split(FILL_IN)) {
      if (!piece) continue;
      line.append(FILL_IN.test(piece) ? el("mark", "fill", piece) : document.createTextNode(piece));
    }
    node.append(line);
  }
}

function renderCard(index, s) {
  let card = sugg().querySelector(`[data-index="${index}"]`);
  if (!card || card.classList.contains("skeleton")) {
    const fresh = el("button", "card");
    fresh.type = "button";
    fresh.dataset.index = index;
    const head = el("span", "card-head");
    head.append(el("span", "tone"), el("span", "prov"));
    fresh.append(head, el("span", "en"), el("span", "vi"));
    fresh.onclick = () => {
      const was = fresh.classList.contains("picked");
      sugg().querySelectorAll(".picked").forEach((c) => c.classList.remove("picked"));
      if (!was) fresh.classList.add("picked");
    };
    if (card) card.replaceWith(fresh);
    else sugg().append(fresh);
    card = fresh;
  }
  card.classList.toggle("streaming", !!s.streaming);
  card.classList.toggle("long", !!s.long);
  renderEnglish(card.querySelector(".en"), s.en || "", !!s.long);
  if (s.vi != null) card.querySelector(".vi").textContent = s.vi;
  const tone = card.querySelector(".tone");
  tone.textContent = s.long ? `${s.tone || ""} · full answer` : s.tone || "";
  tone.className = `tone ${s.tone || ""}`;
  const prov = card.querySelector(".prov");
  prov.textContent = s.provider || "";
  prov.dataset.provider = s.provider || "";
}

function finishBatch(m) {
  sugg().querySelectorAll(".skeleton").forEach((n) => n.remove());
  sugg().querySelectorAll(".streaming").forEach((n) => n.classList.remove("streaming"));
  if (m.cancelled || m.first_ms == null) {
    if ($("#sugg-meta").textContent === "thinking…") $("#sugg-meta").textContent = "";
    if (!sugg().children.length && !m.cancelled) {
      sugg().append(el("p", "empty", "No suggestions this time."));
    }
    return;
  }
  const secs = (m.first_ms / 1000).toFixed(1);
  $("#sugg-meta").textContent = `first in ${secs}s`;
  $("#latency").textContent = `help started ${secs}s after they stopped`;
}

let noticeTimer;
function showNotice(text) {
  const n = $("#sugg-for");
  n.textContent = text;
  n.classList.add("error");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => n.classList.remove("error"), 8000);
}

// ---------------------------------------------------------------- STT wiring
function makeSTT() {
  return createSTT("webspeech", {
    lang: "en-US",
    onPartial: (text, { tStart, tLastWord }) => {
      if (!S.curUid) {
        S.curUid = newUid();
        S.lastDraft = "";
      }
      clips.onSpeechStart();
      renderPartial(text);
      scheduleDraft(text, tStart, tLastWord);
    },
    onFinal: (text, { tStart, tEnd, tLastWord, tFinal }) => {
      clearTimeout(S.specTimer);
      clearPartial();
      const uid = S.curUid || newUid();
      S.curUid = null;
      const t = timingFor(uid);
      t.a = tLastWord;
      t.b = tFinal;
      sendUtterance({ type: "utterance", uid, text, t_start: tStart, t_end: tEnd });
      clips.onUtteranceFinal(S.sessionId, uid, text);
      maybeReportTiming(uid); // speculation may already have produced the suggestion
    },
    onState: (state, detail) => {
      if (state === "mode") {
        $("#stt-mode").textContent =
          detail === "on-device" ? "STT on-device" : "STT via browser speech service";
        return;
      }
      if (state === "speech") {
        $("#hearing").dataset.on = "true";
        clips.onSpeechStart();
      }
      if (state === "silence" || state === "stopped" || state === "restarting") {
        $("#hearing").dataset.on = "false";
      }
      if (state === "fatal") {
        if (clips.clipsActive() && /microphone|audio/i.test(detail || "")) {
          // Likely the second mic consumer: drop pronunciation capture, keep live help.
          clips.stopClips();
          pronUnavailable("speech recognition lost the microphone while clips were recording");
          S.stt?.start();
          return;
        }
        showNotice(detail);
        stop();
        return;
      }
      if (state === "error") showNotice(detail);
      if (["listening", "restarting", "error"].includes(state)) {
        S.sttState = state;
        S.sttDetail = detail || "";
      }
      refreshStatus();
    },
  });
}

function timingFor(uid) {
  if (!S.timings.has(uid)) {
    S.timings.set(uid, {});
    if (S.timings.size > 50) S.timings.delete(S.timings.keys().next().value);
  }
  return S.timings.get(uid);
}

// Web Speech waits ~1 s of silence before its final result. Once the interim text has been
// stable for specMs, send it as a draft so the server can start the LLM call early.
function scheduleDraft(text, tStart, tLastWord) {
  clearTimeout(S.specTimer);
  if (!S.specMs) return;
  const uid = S.curUid;
  S.specTimer = setTimeout(() => {
    if (uid !== S.curUid || text === S.lastDraft || !isOpen()) return;
    S.lastDraft = text;
    timingFor(uid).a = tLastWord;
    send({ type: "draft", uid, text, t_start: tStart, t_last_word: tLastWord });
  }, S.specMs);
}

async function keepAwake(on) {
  try {
    if (on && "wakeLock" in navigator) S.wakeLock = await navigator.wakeLock.request("screen");
    else if (!on) {
      await S.wakeLock?.release();
      S.wakeLock = null;
    }
  } catch { /* not critical */ }
}

// ---------------------------------------------------------------- start / stop
async function start() {
  if (!window.isSecureContext) {
    showNotice("Microphone needs HTTPS or localhost. See README (python run.py --https).");
    return;
  }
  // System-audio mode: ask for the screen/audio share first, while the Start click still
  // counts as a user gesture. Cancel or no audio -> fall back to mic mode with a notice.
  S.activeMode = "mic";
  if (S.mode === "system") {
    try {
      await startSystem();
      S.activeMode = "system";
    } catch (e) {
      showNotice(`System audio unavailable (${e.message}). Using Mic mode.`);
      renderMode("mic");
    }
  }
  S.running = true;
  S.sessionId = null;
  S.outbox = [];
  S.reconnectAttempt = 0;
  S.rateLimitedUntil = 0;
  S.lastTotal = null;
  S.bestRtt = Infinity;
  S.timings.clear();
  S.curUid = null;
  S.curTurn = null;
  transcript().replaceChildren();
  sugg().replaceChildren(el("p", "empty", "Listening… suggestions appear after the other person speaks."));
  $("#sugg-for").textContent = "";
  $("#latency").textContent = "";
  const btn = $("#start-btn");
  btn.textContent = "Stop";
  btn.classList.add("recording");
  connect();
  keepAwake(true);
  if (S.pronOn) await clips.startClips(pronUnavailable);
  S.stt = makeSTT();
  await S.stt.start();
}

function stop() {
  if (!S.running) return;
  S.stt?.stop(); // flushes any half-finished utterance first
  S.stt = null;
  clips.stopClips(); // releases the second mic stream; recorded clips stay in memory
  sysaudio.stopSystemAudio();
  S.activeMode = "mic";
  renderMode(S.mode);
  $("#sys-status").textContent = "";
  S.running = false;
  clearTimeout(S.reconnectTimer);
  clearInterval(S.pingTimer);
  send({ type: "stop" });
  const ws = S.ws;
  S.ws = null;
  setTimeout(() => ws?.close(), 500);
  keepAwake(false);
  clearPartial();
  const btn = $("#start-btn");
  btn.textContent = "Start";
  btn.classList.remove("recording");
  $("#hearing").dataset.on = "false";
  if (S.sessionId) {
    const link = el("a", null, "Review this session →");
    link.href = `#/session/${S.sessionId}`;
    const p = el("p", "empty");
    p.append(link);
    transcript().append(p);
  }
  S.sttState = "idle";
  refreshStatus();
}

$("#start-btn").onclick = () => (S.running ? stop() : start());
$("#me-toggle").onclick = (e) => {
  S.forceMe = !S.forceMe;
  e.currentTarget.setAttribute("aria-pressed", String(S.forceMe));
  send({ type: "force_speaker", speaker: S.forceMe ? "me" : null });
};

// Pronunciation clips (opt-in, default off): records the user's own turns, memory only.
function setPronToggle(on) {
  S.pronOn = on;
  $("#pron-toggle").setAttribute("aria-pressed", String(on));
}

function pronUnavailable(reason) {
  setPronToggle(false);
  $("#pron-status").textContent = "Pronunciation clips off";
  showNotice(`Pronunciation capture turned off: ${reason}. Live help keeps working.`);
}

$("#pron-toggle").onclick = async () => {
  const on = !S.pronOn;
  setPronToggle(on);
  $("#pron-status").textContent = on ? "Clips on: your turns are kept in memory only" : "";
  if (S.running) {
    if (on) await clips.startClips(pronUnavailable);
    else clips.stopClips();
  }
};
// ---------------------------------------------------------------- input mode
// "mic": one mic hears both sides, speaker guessed. "system": Teams audio via screen share
// (= Them, transcribed server-side, higher latency) + mic via Web Speech (= Me).
const MODE_HINTS = {
  mic: "Mic hears both sides; who spoke is guessed. Fastest.",
  system:
    'Teams desktop: on Start pick "Entire screen" and tick "Also share system audio". ' +
    "Higher latency (~2-4 s). Headphones are fine.",
};

function storedMode() {
  try { return localStorage.getItem("inputMode") === "system" ? "system" : "mic"; } catch { return "mic"; }
}
function storeMode(m) {
  try { localStorage.setItem("inputMode", m); } catch { /* private mode etc. */ }
}

// Show a mode in the switcher (the active one while running, else the chosen one).
function renderMode(m) {
  document.querySelectorAll(".seg [data-mode]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.mode === m)),
  );
  $("#mode-hint").textContent = MODE_HINTS[m];
  $("#me-toggle").disabled = m === "system"; // speaker comes from the source in this mode
}

async function startSystem() {
  await sysaudio.startSystemAudio({
    onSegment: (seg) => {
      send({
        type: "sys_audio", uid: newUid(), wav_b64: seg.wavB64, complete: seg.complete,
        t_start: seg.tStart, t_end: seg.tEnd, t_end_srv: seg.tEnd + S.clockOffset,
      });
    },
    onEnded: (reason) => {
      // The user clicked "Stop sharing" (or the share died): keep going on the mic.
      S.activeMode = "mic";
      renderMode("mic");
      send({ type: "mode", mode: "mic" });
      $("#sys-status").textContent = "";
      showNotice(`${reason[0].toUpperCase()}${reason.slice(1)}: switched to Mic mode.`);
    },
  });
}

document.querySelectorAll(".seg [data-mode]").forEach((b) => {
  b.onclick = async () => {
    const m = b.dataset.mode;
    S.mode = m;
    storeMode(m);
    renderMode(m);
    if (!S.running || m === S.activeMode) return;
    if (m === "system") {
      try {
        await startSystem(); // this click is the user gesture getDisplayMedia needs
        S.activeMode = "system";
        send({ type: "mode", mode: "system" });
      } catch (e) {
        renderMode("mic");
        showNotice(`System audio unavailable (${e.message}). Staying in Mic mode.`);
      }
    } else {
      sysaudio.stopSystemAudio();
      S.activeMode = "mic";
      send({ type: "mode", mode: "mic" });
      $("#sys-status").textContent = "";
    }
  };
});
$("#echo-dismiss").onclick = () => ($("#echo-hint").hidden = true);

S.mode = sysaudio.sysAudioSupported() ? storedMode() : "mic";
S.activeMode = "mic";
if (!sysaudio.sysAudioSupported()) {
  const b = document.querySelector('.seg [data-mode="system"]');
  b.disabled = true;
  b.title = "This browser can't share system audio (use desktop Chrome or Edge)";
}
renderMode(S.mode);

if (!clips.clipsSupported()) {
  $("#pron-toggle").disabled = true;
  $("#pron-toggle").title = "This browser can't record audio (no MediaRecorder)";
}

if (!sttSupported("webspeech")) {
  $("#unsupported").hidden = false;
  $("#start-btn").disabled = true;
  $("#me-toggle").disabled = true;
}

// Reconnect fast when the network or tab comes back.
window.addEventListener("online", () => S.running && connect());
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && S.running) {
    connect();
    keepAwake(true);
  }
});
setInterval(refreshStatus, 1000);

// ---------------------------------------------------------------- router
function route() {
  const h = location.hash || "#/live";
  const live = h.startsWith("#/live");
  $("#view-live").hidden = !live;
  $("#view-history").hidden = live;
  document.querySelectorAll("[data-nav]").forEach((a) =>
    a.classList.toggle("active", live ? a.dataset.nav === "live" : a.dataset.nav === "history"),
  );
  if (!live) renderHistory($("#history-root"), h);
}
window.addEventListener("hashchange", route);
route();
