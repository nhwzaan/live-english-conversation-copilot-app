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

# In --spec mode, these drafts differ materially from the final -> exercises cancel + re-fire.
MISS_DRAFTS = {5: "Anyway, what's the weather"}


def now() -> float:
    return time.time() * 1000


async def run(url: str, final_delay: int, stable_ms: int, spec: bool, gap_s: float, n: int):
    async with websockets.connect(url) as ws:
        await ws.send(json.dumps({"type": "hello"}))
        hello = json.loads(await ws.recv())
        print(f"session {hello['session_id']} model={hello.get('model')} spec={spec}")
        stamps: dict[str, dict] = {}
        done: dict[str, asyncio.Event] = {}
        cur = {"uid": None, "batch": None}

        async def reader() -> None:
            # Timestamp messages the moment they arrive, like the browser renders them.
            async for raw in ws:
                m = json.loads(raw)
                kind, t = m.get("type"), now()
                st = stamps.get(cur["uid"] or "")
                if kind == "suggestions_start" and m.get("uid") in stamps:
                    cur["batch"] = m["batch"]
                    st = stamps[m["uid"]]
                    st.pop("e", None), st.pop("f", None)  # re-fire: measure the new call
                elif kind == "translation" and st is not None:
                    st.setdefault("e", t)
                elif kind == "suggestion" and st is not None and m.get("batch") == cur["batch"]:
                    st.setdefault("f", t)
                elif kind == "suggestions_done" and m.get("batch") == cur["batch"]:
                    if not m.get("cancelled") and cur["uid"] in done:
                        done[cur["uid"]].set()
                elif kind in ("rate_limited", "error"):
                    print(f"  {cur['uid']}: {kind} {m.get('message') or m}")

        rtask = asyncio.create_task(reader())
        for i, text in enumerate(SENTENCES[:n]):
            uid = f"bench{i + 1}"
            cur["uid"], cur["batch"] = uid, None
            stamps[uid], done[uid] = {}, asyncio.Event()
            t0 = now()
            st = stamps[uid]
            st["a"] = t0
            msg = {"uid": uid, "text": text, "t_start": t0 - 2500, "t_last_word": t0}
            if spec:
                await asyncio.sleep(stable_ms / 1000)
                draft = {**msg, "text": MISS_DRAFTS.get(i, text)}
                await ws.send(json.dumps({"type": "draft", **draft}))
                await asyncio.sleep((final_delay - stable_ms) / 1000)
            else:
                await asyncio.sleep(final_delay / 1000)
            st["b"] = now()
            await ws.send(json.dumps({"type": "utterance", **msg, "t_end": t0}))
            try:
                await asyncio.wait_for(done[uid].wait(), 25)
            except TimeoutError:
                print(f"  {uid}: timeout")
            await ws.send(json.dumps({"type": "timing", "uid": uid, "a": st["a"], "b": st["b"],
                                      "e": st.get("e"), "f": st.get("f")}))  # fmt: skip
            f = st.get("f")
            print(f"  {uid}: a->f {f - st['a']:.0f} ms" if f else f"  {uid}: no suggestion")
            await asyncio.sleep(gap_s)
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(0.3)
        rtask.cancel()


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
