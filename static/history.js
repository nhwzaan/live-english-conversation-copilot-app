import { renderEvaluationBlock } from "./evaluation.js";

// History list + post-session review (transcript, shown suggestions, LLM summary).
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};
const fmtTime = (ts) => new Date(ts * 1000).toLocaleString();
const fmtDur = (a, b) => (b ? `${Math.max(1, Math.round((b - a) / 60))} min` : "not stopped");

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch { /* keep statusText */ }
    throw new Error(detail);
  }
  return r.json();
}

export async function renderHistory(root, hash) {
  root.replaceChildren(el("p", "muted", "Loading…"));
  try {
    const m = hash.match(/^#\/session\/(\w+)/);
    if (m) await renderSession(root, m[1]);
    else await renderList(root);
  } catch (e) {
    root.replaceChildren(el("p", "error", e.message));
  }
}

async function renderList(root) {
  const sessions = await getJSON("/api/sessions");
  root.replaceChildren();
  if (!sessions.length) {
    root.append(el("p", "muted", "No sessions yet. Start one from the Live tab."));
    return;
  }
  for (const s of sessions) {
    const a = el("a", "session-row");
    a.href = `#/session/${s.id}`;
    a.append(
      el("div", "title", s.first_line || "(no speech captured)"),
      el(
        "div",
        "muted small",
        `${fmtTime(s.started_at)} · ${fmtDur(s.started_at, s.ended_at)} · ${s.turn_count} turns` +
          (s.has_summary ? " · summary ✓" : ""),
      ),
    );
    root.append(a);
  }
}

async function renderSession(root, sid) {
  const s = await getJSON(`/api/sessions/${sid}`);
  root.replaceChildren();

  const back = el("a", "muted", "← All sessions");
  back.href = "#/history";
  root.append(back, el("h2", null, `Session · ${fmtTime(s.started_at)}`));

  // Summary block
  const sumBlock = el("div", "block");
  const btnRow = el("div", "row");
  const btn = el("button", "btn primary", s.summary ? "Regenerate summary" : "Generate summary");
  const msg = el("span", "muted small");
  btnRow.append(btn, msg);
  const sumBody = el("div");
  sumBlock.append(el("h3", null, "Review"), btnRow, sumBody);
  root.append(sumBlock);
  if (s.summary) renderSummary(sumBody, s.summary);

  btn.onclick = async () => {
    btn.disabled = true;
    msg.textContent = "Working… (10–20 s)";
    msg.classList.remove("error");
    try {
      const summary = await getJSON(`/api/sessions/${sid}/summary?refresh=${!!s.summary}`, {
        method: "POST",
      });
      s.summary = summary;
      renderSummary(sumBody, summary);
      btn.textContent = "Regenerate summary";
      msg.textContent = "";
    } catch (e) {
      msg.textContent = e.message;
      msg.classList.add("error");
    } finally {
      btn.disabled = false;
    }
  };

  // Rubric evaluation block (scores, evidence, trend)
  root.append(await renderEvaluationBlock(sid, s));

  // Transcript block
  const tBlock = el("div", "block");
  tBlock.append(el("h3", null, "Transcript"));
  if (!s.turns.length) tBlock.append(el("p", "muted", "Nothing was captured."));
  for (const t of s.turns) {
    const row = el("div", "hist-turn");
    row.append(el("div", "who", t.speaker === "me" ? "Me" : "Them"), el("div", null, t.text_en));
    if (t.text_vi) row.append(el("div", "muted small", t.text_vi));
    // Only show the latest batch per turn (earlier batches were superseded mid-turn).
    const last = t.suggestions.at(-1)?.batch_id;
    for (const g of t.suggestions.filter((x) => x.batch_id === last)) {
      row.append(el("div", "hist-sugg", `💡 (${g.tone}) ${g.en} — ${g.vi}`));
    }
    tBlock.append(row);
  }
  root.append(tBlock);
}

function renderSummary(body, sm) {
  body.replaceChildren();
  if (sm.overview) body.append(el("p", null, sm.overview));

  if (sm.vocab?.length) {
    body.append(el("h3", null, "New vocabulary"));
    const grid = el("div", "vocab");
    for (const v of sm.vocab) {
      const item = el("div", "item");
      item.append(el("div", "term", v.term), el("div", "muted small", v.vi));
      if (v.example) item.append(el("div", "small", `“${v.example}”`));
      grid.append(item);
    }
    body.append(grid);
  }

  if (sm.comparisons?.length) {
    body.append(el("h3", null, "What you said vs. suggested"));
    for (const c of sm.comparisons) {
      const box = el("div", "cmp");
      box.append(el("span", "label", "You said"), el("div", null, c.said));
      if (c.suggested) box.append(el("span", "label", "Suggested"), el("div", "muted", c.suggested));
      if (c.better) box.append(el("span", "label", "More natural"), el("div", "better", c.better));
      if (c.note_vi) box.append(el("div", "small", c.note_vi));
      body.append(box);
    }
  }

  if (sm.tips?.length) {
    body.append(el("h3", null, "Tips"));
    const ul = el("ul");
    for (const tip of sm.tips) ul.append(el("li", null, tip));
    body.append(ul);
  }
}
