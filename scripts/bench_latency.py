"""Latency benchmark: drives /ws like the browser does, against the real LLM providers.

There is no microphone here, so the speech-to-text stages are SIMULATED:
  a (last spoken word) = t0
  b (Web Speech final) = t0 + --final-delay ms   (Chrome's end-of-speech silence, ~1 s)
  draft (speculative)  = t0 + --stable-ms        (interim stable, only with --spec)
Everything after that is real: WebSocket, server, Gemini (and Groq, if GROQ_API_KEY is set)
streaming. e/f are the times the translation / first suggestion arrive at this client.

The server logs the per-utterance TIMING line (same format as for the real browser) and
also sends it back, so this script can print the raw lines.

    python scripts/bench_latency.py                       # server on http://localhost:8000
    python scripts/bench_latency.py --spec --url ws://localhost:8765/ws
    python scripts/bench_latency.py --hedge-report --rounds 2   # hedge rate + win rate
"""

import argparse
import asyncio
import json
import re
import statistics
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
# Used for even rounds (--rounds 2+). Repeating the same sentences is unrealistic: a full
# answer from round 1 often bounces the same question back, so the repeat matches a shown
# suggestion and the speaker heuristic (correctly) labels it as the user -> no LLM call.
SENTENCES_ALT = [
    "Did you get a chance to look at the ticket I sent you this morning?",
    "What do you think about working remotely versus going to the office?",
    "Can we push the release to next week, or is that a problem for you?",
    "Where would you recommend going if I visit Vietnam for the first time?",
    "The client says the dashboard is slow again, any idea why?",
    "Are you joining the team lunch on Friday?",
]

# In --spec mode, these drafts differ materially from the final -> exercises cancel + re-fire.
MISS_DRAFTS = {5: "Anyway, what's the weather"}


def now() -> float:
    return time.time() * 1000


async def run(
    url: str, final_delay: int, stable_ms: int, spec: bool, gap_s: float, n: int, rounds: int
) -> list[str]:
    timing_lines: list[str] = []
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
                elif kind == "timing_line":
                    timing_lines.append(m["line"])
                elif kind in ("rate_limited", "error"):
                    print(f"  {cur['uid']}: {kind} {m.get('message') or m}")

        rtask = asyncio.create_task(reader())
        sets = [SENTENCES, SENTENCES_ALT]
        items = [(r, i, s) for r in range(rounds) for i, s in enumerate(sets[r % 2][:n])]
        for k, (r, i, text) in enumerate(items):
            uid = f"b{r + 1}u{i + 1}"
            cur["uid"], cur["batch"] = uid, None
            stamps[uid], done[uid] = {}, asyncio.Event()
            t0 = now()
            st = stamps[uid]
            st["a"] = t0
            msg = {"uid": uid, "text": text, "t_start": t0 - 2500, "t_last_word": t0}
            if spec:
                await asyncio.sleep(stable_ms / 1000)
                draft = {**msg, "text": MISS_DRAFTS.get(i, text) if r % 2 == 0 else text}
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
            if k < len(items) - 1:
                await asyncio.sleep(gap_s)
        await asyncio.sleep(0.5)  # let the last timing_line arrive
        await ws.send(json.dumps({"type": "stop"}))
        await asyncio.sleep(0.3)
        rtask.cancel()
    return timing_lines


_PROV = re.compile(r"prov=(\S+)")
_HEDGE = re.compile(r"hedge=(yes\((\w+)[^)]*\)|no)")
_TOTAL = re.compile(r"total a->f (\d+)ms")


def hedge_report(lines: list[str]) -> None:
    print("\n=== raw TIMING lines ===")
    for line in lines:
        print(line)
    n = len(lines)
    if not n:
        print("no TIMING lines received")
        return
    fired = [ln for ln in lines if (m := _HEDGE.search(ln)) and m.group(1) != "no"]
    reasons: dict[str, int] = {}
    for ln in fired:
        reason = _HEDGE.search(ln).group(2)
        reasons[reason] = reasons.get(reason, 0) + 1
    print("\n=== hedge report ===")
    print(f"utterances: {n}")
    print(f"hedge fired: {len(fired)}/{n} ({100 * len(fired) / n:.0f}%)  by reason: {reasons}")
    by_prov: dict[str, list[int]] = {}
    for ln in lines:
        prov = m.group(1) if (m := _PROV.search(ln)) else "-"
        total = int(m.group(1)) if (m := _TOTAL.search(ln)) else None
        by_prov.setdefault(prov, [])
        if total is not None:
            by_prov[prov].append(total)
    for prov, totals in sorted(by_prov.items()):
        wins = sum(1 for ln in lines if f"prov={prov} " in ln or ln.endswith(f"prov={prov}"))
        med = f"median a->f {statistics.median(totals):.0f}ms" if totals else ""
        print(f"  {prov:8} won {wins}/{n} ({100 * wins / n:.0f}%)  {med}")
    if fired:
        hedged_wins = {}
        for ln in fired:
            prov = _PROV.search(ln).group(1)
            hedged_wins[prov] = hedged_wins.get(prov, 0) + 1
        print(f"  when the hedge fired, winner: {hedged_wins}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://localhost:8000/ws")
    p.add_argument("--final-delay", type=int, default=1000)
    p.add_argument("--stable-ms", type=int, default=300)
    p.add_argument("--spec", action="store_true", help="send a speculative draft first")
    p.add_argument("--gap", type=float, default=6.0, help="seconds between utterances")
    p.add_argument("-n", type=int, default=len(SENTENCES))
    p.add_argument("--rounds", type=int, default=1, help="repeat the sentence list")
    p.add_argument(
        "--hedge-report",
        action="store_true",
        help="print raw TIMING lines + hedge fire rate and win rate per provider",
    )
    a = p.parse_args()
    lines = asyncio.run(run(a.url, a.final_delay, a.stable_ms, a.spec, a.gap, a.n, a.rounds))
    if a.hedge_report:
        hedge_report(lines)


if __name__ == "__main__":
    main()
