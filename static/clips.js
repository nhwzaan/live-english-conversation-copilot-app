// Pronunciation clips: records the user's own turns with MediaRecorder while Web Speech runs.
//
// - Opt-in (toggle on the Live view, default off).
// - One recording per utterance: starts when speech is detected, stops at the STT final.
// - Memory only: clips live in this tab and are gone on reload; nothing is written to disk.
// - Only the user's turns are kept: as soon as the server labels an utterance's turn "Them",
//   its clip is discarded (so a turn flipped to "Me" later has no audio).
// - Degrades gracefully: no MediaRecorder, mic refused, or recordings coming back empty
//   (some browsers won't share the mic with speech recognition) -> capture switches off and
//   onUnavailable(reason) is called.

const MAX_CLIP_MS = 20000;
const MAX_CLIPS = 60;
const EMPTY_BYTES = 2000; // a real 1 s opus clip is several KB

const C = {
  enabled: false,
  stream: null,
  rec: null, // {recorder, chunks, startedAt, timer}
  clips: [], // {sid, uid, turnId, speaker, text, blob, ms}
  pendingSpeaker: new Map(), // uid -> {turnId, speaker} known before the clip is finished
  emptyStreak: 0,
  onUnavailable: () => {},
};

export function clipsSupported() {
  return typeof MediaRecorder !== "undefined" && !!navigator.mediaDevices?.getUserMedia;
}

function mimeType() {
  for (const t of ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]) {
    if (MediaRecorder.isTypeSupported?.(t)) return t;
  }
  return "";
}

export async function startClips(onUnavailable) {
  C.onUnavailable = onUnavailable || (() => {});
  if (!clipsSupported()) return fail("this browser has no MediaRecorder");
  try {
    // A second consumer of the mic, alongside Web Speech. Keep the browser's processing off
    // so the clip sounds like the user, not a noise-suppressed version.
    C.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
  } catch (e) {
    return fail(`could not open the microphone a second time (${e.name || e.message})`);
  }
  C.enabled = true;
  C.emptyStreak = 0;
  return true;
}

export function stopClips() {
  C.enabled = false;
  abortRecording();
  C.stream?.getTracks().forEach((t) => t.stop());
  C.stream = null;
}

export function clipsActive() {
  return C.enabled;
}

function fail(reason) {
  stopClips();
  C.onUnavailable(reason);
  return false;
}

function abortRecording() {
  if (!C.rec) return;
  clearTimeout(C.rec.timer);
  C.rec.discard = true;
  try { C.rec.recorder.stop(); } catch { /* already stopped */ }
  C.rec = null;
}

// Called when Web Speech detects speech (or the first interim arrives). Idempotent.
export function onSpeechStart() {
  if (!C.enabled || C.rec || !C.stream) return;
  let recorder;
  try {
    const type = mimeType();
    recorder = new MediaRecorder(C.stream, type ? { mimeType: type } : undefined);
  } catch (e) {
    fail(`MediaRecorder could not start (${e.message})`);
    return;
  }
  const rec = { recorder, chunks: [], startedAt: performance.now(), discard: false };
  recorder.ondataavailable = (ev) => ev.data.size && rec.chunks.push(ev.data);
  rec.timer = setTimeout(abortRecording, MAX_CLIP_MS + 2000); // never record a whole meeting
  recorder.start();
  C.rec = rec;
}

// Called at the STT final for utterance `uid` with its recognized text.
export function onUtteranceFinal(sid, uid, text) {
  const rec = C.rec;
  if (!rec) return;
  C.rec = null;
  clearTimeout(rec.timer);
  rec.recorder.onstop = () => {
    if (rec.discard) return;
    const ms = performance.now() - rec.startedAt;
    const blob = new Blob(rec.chunks, { type: rec.recorder.mimeType || "audio/webm" });
    if (blob.size < EMPTY_BYTES) {
      // Some browsers hand the mic to speech recognition exclusively; recordings then come
      // back empty. Three in a row -> give up and tell the user.
      if (++C.emptyStreak >= 3) fail("recordings are empty: this browser does not share the mic with speech recognition");
      return;
    }
    C.emptyStreak = 0;
    if (ms > MAX_CLIP_MS) return; // too long to send; skip rather than truncate mid-word
    const known = C.pendingSpeaker.get(uid);
    if (known?.speaker === "them") return; // not the user's turn: don't keep it
    C.clips.push({ sid, uid, turnId: known?.turnId ?? null, speaker: known?.speaker ?? null, text, blob, ms });
    if (C.clips.length > MAX_CLIPS) C.clips.shift();
  };
  try { rec.recorder.stop(); } catch { /* already stopped */ }
}

// Server told us which turn (and speaker) an utterance belongs to.
export function onTurn(uid, turnId, speaker, sid) {
  if (!uid) return;
  C.pendingSpeaker.set(uid, { turnId, speaker });
  if (C.pendingSpeaker.size > 200) C.pendingSpeaker.delete(C.pendingSpeaker.keys().next().value);
  for (const c of C.clips) {
    if (c.uid === uid) Object.assign(c, { turnId, speaker, sid: c.sid || sid });
  }
  if (speaker === "them") C.clips = C.clips.filter((c) => c.uid !== uid);
}

// Speaker flipped on a turn (tap on the chip).
export function onSpeakerSet(turnId, speaker) {
  if (speaker === "them") C.clips = C.clips.filter((c) => c.turnId !== turnId);
  for (const v of C.pendingSpeaker.values()) if (v.turnId === turnId) v.speaker = speaker;
}

// Clips for the user's turns in a session (meTurnIds from the stored transcript).
export function clipsForSession(sid, meTurnIds) {
  const ids = new Set(meTurnIds);
  return C.clips.filter((c) => c.sid === sid && ids.has(c.turnId));
}

// --- WAV conversion (Gemini accepts WAV, not WebM) -----------------------------------------

export async function blobToWavBase64(blob) {
  const ctx = new AudioContext();
  let audio;
  try {
    audio = await ctx.decodeAudioData(await blob.arrayBuffer());
  } finally {
    ctx.close();
  }
  const rate = 16000;
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(audio.duration * rate)), rate);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination); // mixes down to mono and resamples to 16 kHz
  src.start();
  const pcm = (await off.startRendering()).getChannelData(0);
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    const s = Math.max(-1, Math.min(1, pcm[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  let bin = "";
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}
