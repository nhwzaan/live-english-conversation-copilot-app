"""Latency benchmark: drives /ws like the browser does, against the real Gemini API.

There is no microphone here, so the speech-to-text stages are SIMULATED:
  a (last spoken word) = t0
  b (Web Speech final) = t0 + --final-delay ms   (Chrome's end-of-speech silence, ~1 s)
  draft (speculative)  = t0 + --stable-ms        (interim stable, only with --spec)
Everything after that is real: WebSocket, server, Gemini streaming. e/f are the times the
translation / first suggestion arrive at this client (rendering is ~instant).

The server prints the per-utterance TIMING line (same format as for the real browser).

    python scripts/bench_latency.py                 # server on http://localhost:8000
    python scripts/bench_latency.py --spec --url ws://localhost:8765/ws
"""

import argparse
import asyncio
import json
import time

import websockets

SENTENCES = [
    "Hey, how was your weekend? Did you do anything fun?",
    "Can you walk me through what you changed in the deployment pipeline?",
    "I'm not sure we should ship this before the demo on Thursday.",
    "So the logs show the agent is timing out when it calls Partner Center, right?",
    "Honestly I think we need more tests before we merge this.",
    "Anyway, what's the weather like in Vietnam right now?",
]


def now() -> float:
    return time.time() * 1000


async def run(url: str, final_delay: int, stable_ms: int, spec: bool, gap_s: float, n: int):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "hello"}))
        hello = json.loads(await ws.recv())
        print(f"session {hello['session_id']} model={hello.get('model')} spec={spec}")
        for i, text in enumerate(SENTENCES[:n]):
            uid = f"bench{i + 1}"
            t0 = now()
            st = {"a": t0}
            if spec:
                await asyncio.sleep(stable_ms / 1000)
                st["draft"] = now()
                await ws.send(json.dumps({"type": "draft", "uid": uid, "text": text,
                                          "t_start": t0 - 2500, "t_last_word": t0}))  # fmt: skip
                await asyncio.sleep((final_delay - stable_ms) / 1000)
            else:
                await asyncio.sleep(final_delay / 1000)
            st["b"] = now()
            await ws.send(json.dumps({"type": "utterance", "uid": uid, "text": text,
                                      "t_start": t0 - 2500, "t_end": t0}))  # fmt: skip
            batch = None
            while True:
                try:
                    m = json.loads(await asyncio.wait_for(ws.recv(), 20))
                except TimeoutError:
                    print(f"  {uid}: timeout")
                    break
                kind = m.get("type")
                if kind == "suggestions_start" and m.get("uid") == uid:
                    batch = m["batch"]
                elif kind == "translation" and not m.get("partial") and "e" not in st:
                    st["e"] = now()
                elif kind == "suggestion" and m.get("batch") == batch and "f" not in st:
                    st["f"] = now()
                elif kind == "rate_limited":
                    print(f"  {uid}: rate limited {m}")
                elif kind == "error":
                    print(f"  {uid}: error {m.get('message')}")
                elif (
                    kind == "suggestions_done"
                    and m.get("batch") == batch
                    and not m.get("cancelled")
                ):
                    break
            await ws.send(json.dumps({"type": "timing", "uid": uid, "a": st["a"], "b": st["b"],
                                      "e": st.get("e"), "f": st.get("f"),
                                      "spec": "bench" if spec else None}))  # fmt: skip
            f = st.get("f")
            print(f"  {uid}: a->f {f - st['a']:.0f} ms" if f else f"  {uid}: no suggestion")
            await asyncio.sleep(gap_s)
        await ws.send(json.dumps({"type": "stop"}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://localhost:8000/ws")
    p.add_argument("--final-delay", type=int, default=1000)
    p.add_argument("--stable-ms", type=int, default=300)
    p.add_argument("--spec", action="store_true", help="send a speculative draft first")
    p.add_argument("--gap", type=float, default=6.0, help="seconds between utterances")
    p.add_argument("-n", type=int, default=len(SENTENCES))
    a = p.parse_args()
    asyncio.run(run(a.url, a.final_delay, a.stable_ms, a.spec, a.gap, a.n))


if __name__ == "__main__":
    main()
