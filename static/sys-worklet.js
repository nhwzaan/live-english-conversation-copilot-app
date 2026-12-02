// AudioWorklet for system audio: Float32 @ context rate -> mono 16 kHz, posted as 100 ms
// Float32 frames with their RMS level (the segmenter decides where speech starts/ends).
const TARGET_RATE = 16000;
const FRAME = 1600; // 100 ms

class SysAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.rest = new Float32Array(0);
    this.frac = 0;
    this.frame = new Float32Array(FRAME);
    this.n = 0;
    this.sumSq = 0;
  }

  push(v) {
    this.frame[this.n++] = v;
    this.sumSq += v * v;
    if (this.n === FRAME) {
      const rms = Math.sqrt(this.sumSq / FRAME);
      this.port.postMessage({ pcm: this.frame, rms }, [this.frame.buffer]);
      this.frame = new Float32Array(FRAME);
      this.n = 0;
      this.sumSq = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    // Mix all channels down to mono (system audio is usually stereo).
    const len = input[0].length;
    const mono = new Float32Array(len);
    for (const ch of input) for (let i = 0; i < len; i++) mono[i] += ch[i] / input.length;
    const buf = new Float32Array(this.rest.length + len);
    buf.set(this.rest);
    buf.set(mono, this.rest.length);
    // Box-filter decimation (cheap anti-aliasing).
    let t = this.frac;
    const r = this.ratio;
    while (t + r <= buf.length) {
      const a = Math.floor(t);
      const b = Math.max(a + 1, Math.floor(t + r));
      let s = 0;
      for (let k = a; k < b; k++) s += buf[k];
      this.push(s / (b - a));
      t += r;
    }
    const keep = Math.floor(t);
    this.rest = buf.slice(keep);
    this.frac = t - keep;
    return true;
  }
}

registerProcessor("sys-audio-processor", SysAudioProcessor);
