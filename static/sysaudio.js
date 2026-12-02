// System-audio input (the OTHER side of a Teams desktop call).
//
// Chrome can't capture another app's audio directly, but screen sharing can include system
// audio: getDisplayMedia -> user picks "Entire screen" + ticks "Also share system audio".
// The video track is stopped immediately; only the audio track is used, nothing from the
// screen is recorded or rendered. The audio is cut into speech segments on silence
// (~5 s max) and handed to onSegment as 16 kHz mono WAV for transcription on the server.

const FRAME_MS = 100;
const PRE_ROLL = 3; // frames kept before speech onset (300 ms)
const END_SILENCE_FRAMES = 6; // 600 ms of silence ends an utterance
const MIN_SPEECH_FRAMES = 5; // ignore blips shorter than 500 ms
const SOFT_MAX_FRAMES = 50; // ~5 s: look for a quiet point to cut at
const HARD_MAX_FRAMES = 70; // 7 s: cut no matter what

const S = {
  stream: null,
  ctx: null,
  node: null,
  onSegment: null,
  onEnded: null,
  onLevel: null,
  // segmenter state
  noise: 0.004, // adaptive noise floor (RMS)
  pre: [], // pre-roll frames
  seg: null, // {frames: [{pcm, rms, t}], voiced: n, silent: n, tStart}
};

export function sysAudioSupported() {
  return !!navigator.mediaDevices?.getDisplayMedia;
}

export function sysAudioActive() {
  return !!S.stream;
}

/** Ask the user to share a screen with system audio. Throws a user-readable Error. */
export async function startSystemAudio(handlers) {
  if (!sysAudioSupported()) throw new Error("this browser can't share system audio");
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: true, // required by Chrome; stopped right away below
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      systemAudio: "include",
      selfBrowserSurface: "exclude",
      surfaceSwitching: "exclude",
      monitorTypeSurfaces: "include",
    });
  } catch (e) {
    throw new Error(e.name === "NotAllowedError" ? "screen share was cancelled" : e.message);
  }
  stream.getVideoTracks().forEach((t) => t.stop()); // never used: no screen data kept
  if (!stream.getAudioTracks().length) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error('no audio in the share: pick "Entire screen" and tick "Also share system audio"');
  }
  await startFromStream(stream, handlers);
}

/** Also used by tests: any MediaStream with an audio track. */
export async function startFromStream(stream, { onSegment, onEnded, onLevel } = {}) {
  stopSystemAudio();
  Object.assign(S, { stream, onSegment, onEnded, onLevel, pre: [], seg: null, noise: 0.004 });
  const track = stream.getAudioTracks()[0];
  track.addEventListener("ended", () => {
    const cb = S.onEnded;
    stopSystemAudio();
    cb?.("system audio sharing stopped");
  });
  const ctx = new AudioContext();
  S.ctx = ctx;
  await ctx.audioWorklet.addModule("/static/sys-worklet.js");
  const src = ctx.createMediaStreamSource(new MediaStream([track]));
  const node = new AudioWorkletNode(ctx, "sys-audio-processor");
  S.node = node;
  node.port.onmessage = ({ data }) => onFrame(data.pcm, data.rms);
  src.connect(node);
  const sink = ctx.createGain(); // pull the graph without playing anything
  sink.gain.value = 0;
  node.connect(sink).connect(ctx.destination);
  if (ctx.state === "suspended") await ctx.resume();
}

export function stopSystemAudio() {
  flush(true);
  S.stream?.getTracks().forEach((t) => t.stop());
  S.node?.port && (S.node.port.onmessage = null);
  S.ctx?.close();
  Object.assign(S, { stream: null, ctx: null, node: null, seg: null, pre: [] });
}

// --- segmenter -------------------------------------------------------------------------

function isSpeech(rms) {
  return rms > Math.max(0.008, S.noise * 3);
}

function onFrame(pcm, rms) {
  const t = Date.now();
  S.onLevel?.(rms);
  const speech = isSpeech(rms);
  if (!speech) S.noise = S.noise * 0.97 + rms * 0.03; // track the noise floor in silence
  const frame = { pcm, rms, t, speech };
  if (!S.seg) {
    S.pre.push(frame);
    if (S.pre.length > PRE_ROLL) S.pre.shift();
    if (speech) {
      S.seg = { frames: [...S.pre], voiced: 1, silent: 0, tStart: S.pre[0].t - FRAME_MS };
      S.pre = [];
    }
    return;
  }
  const seg = S.seg;
  seg.frames.push(frame);
  if (speech) {
    seg.voiced++;
    seg.silent = 0;
  } else {
    seg.silent++;
  }
  if (seg.silent >= END_SILENCE_FRAMES) {
    flush(true); // the speaker paused: utterance complete
  } else if (seg.frames.length >= HARD_MAX_FRAMES) {
    cutAt(seg.frames.length - 1);
  } else if (seg.frames.length >= SOFT_MAX_FRAMES && !speech) {
    cutAt(seg.frames.length - 1); // long utterance: cut at this quiet frame
  }
}

// Emit frames [0..i] as an incomplete segment and keep the rest as the next one.
function cutAt(i) {
  const seg = S.seg;
  const head = seg.frames.slice(0, i + 1);
  const tail = seg.frames.slice(i + 1);
  emit(head, false);
  S.seg = { frames: tail, voiced: tail.filter((f) => f.speech).length, silent: 0, tStart: head.at(-1).t };
}

function flush(complete) {
  const seg = S.seg;
  S.seg = null;
  if (!seg || seg.voiced < MIN_SPEECH_FRAMES) return;
  // keep 200 ms after the last voiced frame, drop the rest of the trailing silence
  let last = seg.frames.length - 1;
  while (last > 0 && !seg.frames[last].speech) last--;
  emit(seg.frames.slice(0, last + 3), complete);
}

function emit(frames, complete) {
  if (!frames.length || !S.onSegment) return;
  const voiced = frames.filter((f) => f.speech);
  if (voiced.length < 2) return;
  const pcm = new Float32Array(frames.length * 1600);
  frames.forEach((f, i) => pcm.set(f.pcm, i * 1600));
  S.onSegment({
    wavB64: wavBase64(pcm),
    tStart: frames[0].t - FRAME_MS,
    tEnd: voiced.at(-1).t, // last voiced frame ~ last spoken word
    seconds: frames.length / 10,
    complete,
  });
}

function wavBase64(pcm) {
  const rate = 16000;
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
