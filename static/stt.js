// Speech-to-text layer. The rest of the app only talks to this interface:
//
//   const stt = createSTT("webspeech", {
//     lang: "en-US",
//     onPartial(text, { tStart, tLastWord })  // interim text of the utterance in progress
//     onFinal(text, { tStart, tEnd, tLastWord, tFinal })
//                                      // utterance finished; epoch ms timestamps.
//                                      // tLastWord = last time the interim text changed
//                                      // (best available proxy for the last spoken word)
//     onState(state, detail)           // "listening" | "speech" | "silence" | "restarting"
//                                      // | "error" | "fatal" | "stopped" | "mode"
//   });
//   await stt.start(); stt.stop();
//
// To add a fallback (Azure Speech, Groq Whisper, ...): write a class with the same
// constructor options + start()/stop(), add a static isSupported(), and register it in
// PROVIDERS. A server-side provider would capture mic audio here, stream it to a new backend
// endpoint, and call onPartial/onFinal from that endpoint's results.

const SR = window.SpeechRecognition || window.webkitSpeechRecognition;

class WebSpeechSTT {
  static isSupported() {
    return !!SR;
  }

  constructor(opts) {
    this.o = opts;
    this.active = false;
    this.rec = null;
    this.interim = "";
    this.utterStart = null;
    this.lastChange = null;
    this.startedAt = 0;
    this.quickFails = 0;
    this.restartTimer = null;
  }

  async start() {
    this.active = true;
    this.quickFails = 0;
    await this._detectMode();
    this._spawn();
  }

  stop() {
    this.active = false;
    clearTimeout(this.restartTimer);
    this._flushInterim();
    try { this.rec?.stop(); } catch { /* already stopped */ }
    this.rec = null;
    this.o.onState("stopped");
  }

  // Newer Chrome can recognize on-device (audio never leaves the machine). Use it when the
  // language pack is already installed; otherwise Chrome streams audio to Google's servers.
  async _detectMode() {
    this.local = false;
    try {
      if (typeof SR.available === "function") {
        const status = await SR.available({ langs: [this.o.lang], processLocally: true });
        this.local = status === "available";
        this.localStatus = status;
      }
    } catch { /* API not present or different shape: fall back to default */ }
    this.o.onState("mode", this.local ? "on-device" : "cloud");
  }

  _spawn() {
    const rec = new SR();
    rec.lang = this.o.lang;
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    if (this.local) {
      try { rec.processLocally = true; } catch { /* ignore */ }
    }

    rec.onstart = () => {
      this.startedAt = Date.now();
      this.o.onState("listening");
    };
    rec.onspeechstart = () => this.o.onState("speech");
    rec.onspeechend = () => this.o.onState("silence");

    rec.onresult = (e) => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        const text = r[0].transcript;
        if (r.isFinal) {
          const tFinal = Date.now();
          const tLastWord = this.lastChange ?? tFinal;
          const tStart = this.utterStart ?? tLastWord - 1000;
          this.utterStart = null;
          this.lastChange = null;
          this.interim = "";
          if (text.trim()) {
            this.o.onFinal(text.trim(), { tStart, tEnd: tLastWord, tLastWord, tFinal });
          }
        } else {
          interim += text;
        }
      }
      if (interim) {
        this.utterStart ??= Date.now();
        if (interim !== this.interim) this.lastChange = Date.now();
        this.interim = interim;
        this.o.onPartial(interim, { tStart: this.utterStart, tLastWord: this.lastChange });
      }
    };

    rec.onerror = (e) => {
      switch (e.error) {
        case "no-speech":
        case "aborted":
          return; // normal; onend restarts
        case "not-allowed":
        case "service-not-allowed":
          this.active = false;
          this.o.onState("fatal", "Microphone permission was denied. Allow it in the address bar and press Start again.");
          return;
        case "audio-capture":
          this.active = false;
          this.o.onState("fatal", "No microphone found.");
          return;
        case "language-not-supported":
          this.active = false;
          this.o.onState("fatal", `Language ${this.o.lang} is not supported by this browser.`);
          return;
        case "network":
          this.o.onState("error", "Speech service unreachable (network). Retrying…");
          return;
        default:
          this.o.onState("error", `Speech recognition error: ${e.error}`);
      }
    };

    // Chrome silently ends continuous recognition after a while (and Android after every
    // phrase). Restart immediately, backing off only if it keeps dying right away.
    rec.onend = () => {
      if (this.rec !== rec) return;
      this._flushInterim();
      if (!this.active) {
        this.o.onState("stopped");
        return;
      }
      const lived = Date.now() - this.startedAt;
      this.quickFails = lived < 1500 ? this.quickFails + 1 : 0;
      const delay = this.quickFails ? Math.min(5000, 250 * 2 ** this.quickFails) : 50;
      this.o.onState("restarting");
      this.restartTimer = setTimeout(() => this.active && this._spawn(), delay);
    };

    this.rec = rec;
    try {
      rec.start();
    } catch (err) {
      this.o.onState("error", `Could not start recognition: ${err.message}`);
    }
  }

  // If recognition ends mid-utterance, keep what we had instead of losing it.
  _flushInterim() {
    if (this.interim.trim()) {
      const tFinal = Date.now();
      const tLastWord = this.lastChange ?? tFinal;
      this.o.onFinal(this.interim.trim(), {
        tStart: this.utterStart ?? tLastWord - 1000, tEnd: tLastWord, tLastWord, tFinal,
      });
    }
    this.interim = "";
    this.utterStart = null;
    this.lastChange = null;
  }
}

const PROVIDERS = { webspeech: WebSpeechSTT };

export function sttSupported(kind = "webspeech") {
  return !!PROVIDERS[kind]?.isSupported();
}

export function createSTT(kind, opts) {
  const P = PROVIDERS[kind];
  if (!P) throw new Error(`Unknown STT provider: ${kind}`);
  return new P(opts);
}
