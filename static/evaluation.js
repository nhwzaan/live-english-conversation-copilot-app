// Post-session rubric evaluation: run it, show scores + verified evidence, and a per-criterion
// trend over the last 10 evaluated sessions.
import * as clips from "./clips.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const SVG = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};

const CRITERIA = [
  ["fluency", "Fluency"],
  ["vocabulary", "Vocabulary"],
  ["grammar", "Grammar"],
  ["pronunciation", "Pronunciation"],
];
const TARGET = 4;
const MAX_CLIPS_SENT = 10;

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch { /* keep statusText */ }
    throw new Error(detail);
  }
  return r.json();
}

// Pick up to 10 clips spread across the session (not just the first or last few).
function pickClips(list) {
  if (list.length <= MAX_CLIPS_SENT) return list;
  const step = list.length / MAX_CLIPS_SENT;
  return Array.from({ length: MAX_CLIPS_SENT }, (_, i) => list[Math.floor(i * step)]);
}

export async function renderEvaluationBlock(sid, session) {
  const block = el("div", "block eval");
  block.append(el("h3", null, "Speaking evaluation (rubric, target level 4-5)"));

  const meTurnIds = session.turns.filter((t) => t.speaker === "me").map((t) => t.id);
  const myClips = clips.clipsForSession(sid, meTurnIds);
  const row = el("div", "row");
  const btn = el("button", "btn primary", "Evaluate this session");
  const msg = el("span", "muted small");
  row.append(btn, msg);
  const pronNote = el("p", "muted small");
  pronNote.textContent = myClips.length
    ? `Pronunciation: ${myClips.length} clip(s) of your turns are in this tab's memory; up to ` +
      `${MAX_CLIPS_SENT} will be sent as audio.`
    : "Pronunciation: no clips for this session in memory, so it won't be scored. Turn on " +
      "🎙 Clips before a session and evaluate from the same tab (clips are lost on reload).";
  if (!meTurnIds.length) {
    btn.disabled = true;
    msg.textContent = "No turns are marked Me in this session; tap the Them/Me chips first.";
  }
  const body = el("div", "eval-body");
  const trend = el("div", "trend");
  block.append(row, pronNote, body, trend);

  const showTrend = async () => {
    try {
      renderTrend(trend, (await api("/api/evaluations/trend?limit=10")).trend, sid);
    } catch (e) {
      trend.replaceChildren(el("p", "error small", `Trend unavailable: ${e.message}`));
    }
  };

  try {
    const { evaluation } = await api(`/api/sessions/${sid}/evaluation`);
    if (evaluation) {
      renderResult(body, evaluation);
      btn.textContent = "Re-evaluate";
    }
  } catch { /* no stored evaluation */ }
  showTrend();

  btn.onclick = async () => {
    btn.disabled = true;
    msg.classList.remove("error");
    try {
      let payload = {};
      const chosen = pickClips(myClips);
      if (chosen.length) {
        msg.textContent = `Converting ${chosen.length} clip(s)…`;
        const converted = [];
        for (const c of chosen) {
          try {
            converted.push({ text: c.text, wav_b64: await clips.blobToWavBase64(c.blob) });
          } catch { /* undecodable clip: skip it */ }
        }
        payload = { clips: converted };
      }
      msg.textContent = "Evaluating… (10-30 s)";
      const { evaluation } = await api(`/api/sessions/${sid}/evaluation`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderResult(body, evaluation);
      btn.textContent = "Re-evaluate";
      msg.textContent = "";
      showTrend();
    } catch (e) {
      msg.textContent = e.message;
      msg.classList.add("error");
    } finally {
      btn.disabled = false;
    }
  };
  return block;
}

function renderResult(body, ev) {
  body.replaceChildren();
  const unfilled = Object.keys(ev.rubric_unfilled || {});
  if (unfilled.length) {
    body.append(
      el(
        "p",
        "warn small",
        `Rubric descriptors not filled in yet for: ${unfilled.join(", ")}. Scores use the key ` +
          "level-4 markers only. Paste the exact rubric into evaluation/rubric.md.",
      ),
    );
  }
  if (ev.summary_vi) body.append(el("p", null, ev.summary_vi));
  const grid = el("div", "eval-grid");
  for (const [key, label] of CRITERIA) {
    const c = ev[key];
    if (!c) continue;
    grid.append(criterionCard(key, label, c));
  }
  body.append(grid);
}

function scoreBadge(score) {
  const b = el("span", "score", score == null ? "–" : `${score}/5`);
  b.dataset.band = score == null ? "na" : score >= TARGET ? "target" : "below";
  return b;
}

function criterionCard(key, label, c) {
  const card = el("div", "crit");
  const head = el("div", "crit-head");
  head.append(el("strong", null, label), scoreBadge(c.score));
  card.append(head);
  if (key === "fluency" && c.note) card.append(el("p", "muted small", c.note));
  if (key === "pronunciation") {
    if (c.error) card.append(el("p", "error small", `Not scored: ${c.error}`));
    if (c.withheld_reason) card.append(el("p", "warn small", c.withheld_reason));
  }

  if (c.evidence?.length) {
    card.append(el("span", "label", "Evidence (your words)"));
    for (const q of c.evidence) card.append(el("blockquote", null, q));
  }
  if (c.dropped_quotes?.length) {
    card.append(
      el("p", "muted small", `${c.dropped_quotes.length} quote(s) dropped: not found verbatim in your turns.`),
    );
  }
  if (c.issues?.length) {
    card.append(el("span", "label", "Sounds / words that reduced clarity"));
    const ul = el("ul");
    for (const i of c.issues) {
      ul.append(el("li", null, `${i.word_or_sound}${i.clip ? ` (clip ${i.clip})` : ""}: ${i.note || ""}`));
    }
    card.append(ul);
  }
  if (c.gap_to_target) {
    card.append(el("span", "label", "What separates you from level 4-5"), el("p", null, c.gap_to_target));
  }
  if (c.next_steps?.length) {
    card.append(el("span", "label", "Next session"));
    const ol = el("ol");
    for (const s of c.next_steps) ol.append(el("li", null, s));
    card.append(ol);
  }
  if (key === "fluency" && c.proxy) {
    const p = c.proxy;
    const conn = Object.keys(p.connectives_used || {}).join(", ") || "none";
    const d = el("details", "small");
    d.append(
      el("summary", null, "Text-proxy metrics"),
      el(
        "p",
        "muted",
        `${p.my_turns} turns, ${p.words} words (avg ${p.avg_words_per_turn}, longest ${p.longest_turn_words}). ` +
          `Fillers ${p.fillers_per_100_words}/100 words, self-corrections ${p.self_corrections}, ` +
          `repeats ${p.immediate_word_repeats}. Connectives (${p.distinct_connectives}): ${conn}; ` +
          `${Math.round(p.share_and_but_so_because * 100)}% are and/but/so/because. ${p.caveat}`,
      ),
    );
    card.append(d);
  }
  if (key === "pronunciation" && c.transcript_check?.length) {
    const d = el("details", "small");
    d.append(el("summary", null, `Audio check (${c.clips_used} clips, ${c.audio_seconds}s)`));
    const t = el("table", "mini");
    const hr = el("tr");
    for (const h of ["#", "Web Speech heard", "Audio model heard", "Match"]) hr.append(el("th", null, h));
    t.append(hr);
    for (const r of c.transcript_check) {
      const tr = el("tr");
      tr.append(
        el("td", null, String(r.clip)),
        el("td", null, r.web_speech_heard),
        el("td", null, r.gemini_heard || "(nothing)"),
        el("td", null, `${Math.round(r.match * 100)}%${r.verified ? "" : " ✗"}`),
      );
      t.append(tr);
    }
    d.append(t);
    card.append(d);
  }
  return card;
}

// --- trend: small multiples, one per criterion, scores 1-5 over the last 10 sessions ------

function renderTrend(root, rows, currentSid) {
  root.replaceChildren(el("h3", null, "Trend: last 10 evaluated sessions"));
  if (!rows.length) {
    root.append(el("p", "muted small", "No evaluations yet."));
    return;
  }
  const grid = el("div", "trend-grid");
  for (const [key, label] of CRITERIA) grid.append(sparkChart(key, label, rows, currentSid));
  root.append(grid);

  // Table view of the same data (accessibility / exact values).
  const d = el("details", "small");
  d.append(el("summary", null, "Show as table"));
  const t = el("table", "mini");
  const hr = el("tr");
  hr.append(el("th", null, "Session"));
  for (const [, label] of CRITERIA) hr.append(el("th", null, label));
  t.append(hr);
  for (const r of rows) {
    const tr = el("tr");
    tr.append(el("td", null, new Date(r.started_at * 1000).toLocaleDateString()));
    for (const [key] of CRITERIA) tr.append(el("td", null, r[key] == null ? "–" : String(r[key])));
    t.append(tr);
  }
  d.append(t);
  root.append(d);
}

function sparkChart(key, label, rows, currentSid) {
  const W = 240, H = 104, L = 18, R = 26, T = 8, B = 16;
  const n = rows.length;
  const x = (i) => (n === 1 ? (L + W - R) / 2 : L + (i * (W - L - R)) / (n - 1));
  const y = (v) => T + ((5 - v) * (H - T - B)) / 4;

  const fig = el("figure", "spark");
  const vals = rows.map((r) => r[key]);
  const latest = [...vals].reverse().find((v) => v != null);
  fig.append(el("figcaption", null, `${label}${latest != null ? ` · last scored ${latest}/5` : ""}`));

  const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${label} scores` });
  // target band (level 4-5) and recessive gridlines at each level
  s.append(svg("rect", { x: L, y: y(5), width: W - L - R, height: y(TARGET) - y(5), class: "band" }));
  for (let v = 1; v <= 5; v++) {
    s.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: v === TARGET ? "grid target" : "grid" }));
    const t = svg("text", { x: L - 6, y: y(v) + 3, class: "axis", "text-anchor": "end" });
    t.textContent = String(v);
    s.append(t);
  }
  // line through consecutive scored sessions (gaps where a criterion wasn't scored)
  let d = "";
  vals.forEach((v, i) => {
    if (v == null) return;
    d += `${d && vals[i - 1] != null ? "L" : "M"}${x(i)},${y(v)}`;
  });
  if (d) s.append(svg("path", { d, class: "line" }));
  vals.forEach((v, i) => {
    if (v == null) return;
    const date = new Date(rows[i].started_at * 1000).toLocaleDateString();
    const g = svg("g", { class: rows[i].session_id === currentSid ? "pt current" : "pt" });
    const tip = svg("title");
    tip.textContent = `${label}: ${v}/5 · ${date}`;
    g.append(tip, svg("circle", { cx: x(i), cy: y(v), r: 10, class: "hit" }), svg("circle", { cx: x(i), cy: y(v), r: 4, class: "dot" }));
    s.append(g);
  });
  const li = vals.map((v, i) => [v, i]).filter(([v]) => v != null).pop();
  if (li) {
    const t = svg("text", { x: x(li[1]) + 8, y: y(li[0]) + 4, class: "value" });
    t.textContent = String(li[0]);
    s.append(t);
  }
  if (vals.every((v) => v == null)) {
    const t = svg("text", { x: W / 2, y: H / 2, class: "axis", "text-anchor": "middle" });
    t.textContent = "not scored yet";
    s.append(t);
  }
  fig.append(s);
  return fig;
}
