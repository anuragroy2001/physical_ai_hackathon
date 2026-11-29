// Graph-as-policy live view. Polls /api/trace (gap_watch events) and /api/live (cameras, arm, scene).
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmtS = (s) => (s == null ? "" : s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)}m ${String(Math.round(s % 60)).padStart(2, "0")}s`);

let events = [], tracePath = "";
let serverSkew = 0;
const qs = new URLSearchParams(location.search);
// "/real" on the server, "real.html" on the published static copy (ui/build_site.py, GitHub Pages)
const MODE = (location.pathname.split("/").filter(Boolean).pop() || "").startsWith("real") ? "real" : "sim";
const STATIC = window.STATIC_SITE === true;  // no server: recorded runs from api/*.json, no live mode
const SPEED = 2;  // recorded videos play at 2x (the player's own menu can still change it)
let frameBase = "/run/";  // where a run's harness frames are served from (per episode for recorded runs)
const AT = qs.get("at") ? Number(qs.get("at")) : null;  // ?at=120: show a recorded run 120 s in

// ------------------------------------------------------------------ model

function build() {
  const m = { task: "", graph: null, skills: {}, plan: [], steps: [], result: null, end: null, runDir: null, limits: {},
              gemini: 0, sam: 0, samCalls: 0, pending: null, started: null, exit: null, lastFrame: null, source: "" };
  let cur = null, lastFrame = null;
  const stepFor = (n) => {
    if (!n) return null;
    let s = m.steps.find((x) => x.n === n);
    if (!s) { s = { n, node: null, skill: null, params: {}, acts: [], frames: [], t0: null }; m.steps.push(s); }
    return s;
  };
  for (const e of events) {
    const s = stepFor(e.step);
    switch (e.event) {
      case "start": m.task = e.task; m.started = e.t; m.timing = e.timing; break;
      case "limits": m.limits = e; break;
      case "run_directory": m.runDir = e.path; break;
      case "gemini_request": m.pending = { t: e.t, kind: e.kind }; if (!s) m.plan.push({ req: e }); else s.acts.push({ t: e.t, k: "think", ic: "✦", tx: "asking Gemini…" }); break;
      case "gemini_response": case "gemini_error":
        m.pending = null; m.gemini += e.seconds || 0;
        if (!s) { const p = m.plan[m.plan.length - 1] || {}; p.res = e; if (!m.plan.length) m.plan.push(p); }
        else s.acts.push({ t: e.t, k: "think", ic: "✦", tx: `Gemini answered in ${fmtS(e.seconds)}`, extra: e.thought });
        break;
      case "graph": m.graph = e.graph; m.skills = e.skills || {}; m.source = m.plan.some((p) => p.res && p.res.kind === "plan") ? "Gemini" : "built in"; break;
      case "step_start": Object.assign(s, { node: e.node, skill: e.skill, params: e.params, t0: e.t }); cur = s; break;
      case "step_end": Object.assign(s, { node: e.node, skill: e.skill, outcome: e.outcome, detail: e.detail, seconds: e.seconds, next: e.next, fault: e.fault, t1: e.t }); break;
      case "end": m.end = e; break;
      case "result": m.result = e; break;
      case "exit": m.exit = e; break;
      case "frame":
        lastFrame = { file: e.file, size: e.size, label: e.label, dets: [], servo: null, t: e.t, step: e.step };
        if (s) s.frames.push(lastFrame);
        m.lastFrame = lastFrame;
        break;
      case "detect": {
        m.samCalls += 1; m.sam += e.seconds || 0;
        if (lastFrame) lastFrame.dets.push(e);
        if (e.limits) m.limits = e.limits;
        if (s) s.acts.push({ t: e.t, ...describeDetect(e, m.limits) });
        break;
      }
      case "servo": {
        const d = describeServo(e.text);
        if (d.at && lastFrame) lastFrame.servo = d;
        if (s) s.acts.push({ t: e.t, ...d });
        break;
      }
      case "action": if (e.kind === "open_gripper") break; if (s) s.acts.push({ t: e.t, ...describeAction(e) }); break;
    }
  }
  m.current = cur && !cur.t1 && !m.result ? cur : null;
  return m;
}

function describeAction(e) {
  const icons = { look: "◎", turn: "↻", reach: "↕", lower_to: "⤓", go: "⤒", open_gripper: "✋", gripper: "✊" };
  const k = e.kind === "gripper" || e.kind === "open_gripper" ? "grip" : "move";
  let tx = (e.what || e.kind).replace("heading -0 deg", "heading +0 deg");
  if (e.kind === "go") tx = "move back up (joint move)";
  if (e.kind === "gripper" && e.ok === false) return { k: "warn", ic: "✊", tx: `${tx} — failed: ${e.detail}` };
  return { k, ic: icons[e.kind] || "•", tx: tx + (e.seconds ? ` <small>${fmtS(e.seconds)}</small>` : "") };
}

function describeDetect(e, limits) {
  const tissue = /tissue/i.test(e.prompt);
  const share = tissue ? limits.ball_max_share : null;
  const min = tissue ? limits.ball_score : limits.bin_score;
  const kept = e.found.filter((d) => (share == null || d.share <= share) && (min == null || d.score >= min));
  const dropped = e.found.length - kept.length;
  const what = tissue ? "tissue" : "bowl";
  let tx = e.found.length === 0
    ? `SAM 3 sees no ${what} <small>“${esc(e.prompt)}”</small>`
    : `SAM 3 sees ${e.found.length} ${what}${e.found.length > 1 ? "s" : ""} <small>${e.found.map((d) => `${d.score.toFixed(2)} · ${(d.share * 100).toFixed(1)}%`).join(", ")}</small>`;
  if (dropped && share != null) {
    const big = e.found.filter((d) => d.share > share).length;
    if (big) tx += ` — <b>${big} dropped</b>: bigger than ${(share * 100).toFixed(0)}% of the frame (treated as the finger)`;
  }
  return { k: dropped || (!e.found.length && tissue) ? "warn" : "see", ic: "◉", tx };
}

function describeServo(text) {
  let m = text.match(/'(\w+)' at \[\s*([-\d.]+)\s+([-\d.]+)\s*\], error \[\s*([-\d.]+)\s+([-\d.]+)\s*\] px/);
  if (m) {
    const [x, y, ex, ey] = [m[2], m[3], m[4], m[5]].map(Number);
    const parts = [];
    if (Math.abs(ex) >= 1) parts.push(`${Math.abs(ex)} px ${ex > 0 ? "left of" : "right of"} the target`);
    if (Math.abs(ey) >= 1) parts.push(`${Math.abs(ey)} px ${ey > 0 ? "above" : "below"} it`);
    return { k: "think", ic: "⌖", tx: `the ${m[1] === "pick" ? "tissue" : m[1]} is ${parts.join(", ") || "on target"}`, at: [x, y], target: [x + ex, y + ey] };
  }
  m = text.match(/turned ([-+\d.]+) deg -> ([-+\d.]+) px across/);
  if (m) return { k: "think", ic: "↻", tx: `turning ${m[1]}° moved it ${m[2]} px across — scale learnt` };
  m = text.match(/reached ([-+\d.]+) cm -> ([-+\d.]+) px down/);
  if (m) return { k: "think", ic: "↕", tx: `reaching ${m[1]} cm moved it ${m[2]} px down — scale learnt` };
  return { k: "think", ic: "⌖", tx: esc(text) };
}


// ------------------------------------------------------------------ render

const human = (id) => String(id || "").replace(/_/g, " ");
const visitFrame = (s) => s && ([...s.frames].reverse().find((f) => f.file && f.dets.length) || [...s.frames].reverse().find((f) => f.file));

function render() {
  const m = build();
  const now = clock();
  $("task").textContent = m.task || (events.length ? "(no task text)" : "waiting for a run…");
  document.title = m.task ? `Policy Run Live · ${m.task}` : "Policy Run Live";
  let state = "idle", label = "idle";
  if (m.result) { state = m.result.status === "success" ? "success" : "failure"; label = m.result.status.replace("_", " "); }
  else if (m.exit) { state = "failure"; label = "stopped"; }
  else if (m.graph) { state = "running"; label = playback() ? "recording" : replayAt != null ? "replay" : "running"; }
  else if (events.length) { state = "planning"; label = "planning"; }
  $("pill").className = `pill ${state}`; $("pill").textContent = label;

  // the one-line status under the task, like a log line
  const p = m.plan.filter((x) => x.res), psecs = p.reduce((a, x) => a + (x.res.seconds || 0), 0);
  const parts = [];
  if (!m.graph) parts.push(`planner: Gemini writing the policy graph${m.pending ? ` … ${fmtS(now - m.pending.t)}` : ""}`);
  else parts.push(p.length ? `planner: Gemini wrote ${Object.keys(m.graph.nodes).length} nodes in ${fmtS(psecs)}`
                            : `policy graph: ${Object.keys(m.graph.nodes).length} nodes (planning time not logged)`);
  if (m.current) parts.push(`executor: step ${m.current.n} · ${m.current.node} · ${fmtS(now - m.current.t0)}`);
  else if (m.result) parts.push(`executor: ${m.result.status} after ${m.result.steps} steps · ${m.result.placed ?? 0} placed · ${m.result.attempts ?? 0} grasps`);
  if (m.started) parts.push(`${fmtS(Math.max(0, (m.exit ? m.exit.t : now) - m.started))}${m.samCalls ? ` · SAM 3 ×${m.samCalls}` : ""}`);
  $("logline").textContent = parts.join("  …  ");

  renderRollout(m, now);
  renderFlow(m, now);
}

function renderRollout(m, now) {
  const lastDone = [...m.steps].reverse().find((s) => s.t1);
  const lastView = [...m.steps].reverse().map(visitFrame).find(Boolean);
  let head, view, foot, cls = "card rollout-card";
  if (m.result || m.exit) {
    const ok = m.result?.status === "success";
    cls += ok ? " ok" : " bad";
    head = `<span class="path">${ok ? "done" : "abort"}</span><span class="secs">${m.result?.steps ?? m.steps.length} steps</span>`;
    view = viewHTML(lastView, { tag: true });
    foot = `<span class="chip ${ok ? "good" : "badc"}">${ok ? "success" : "failure"}</span><span class="doing">${esc(m.result?.reason || "the harness exited")}</span>`;
  } else if (!m.graph) {
    head = `<span class="path">planning</span><span class="secs">${m.pending ? fmtS(now - m.pending.t) : ""}</span>`;
    view = `<div class="empty">${events.length ? "Gemini is writing the policy graph…" : "start a run with ui/gap_watch.py"}</div>`;
    foot = "";
  } else {
    const s = m.current || lastDone, live = s === m.current;
    const a = live ? s.acts[s.acts.length - 1] : null;
    head = `<span class="path">step ${s?.n ?? ""} · <b>${esc(s?.node)}</b> <span class="muted">(${esc(s?.skill)})</span></span><span class="secs">${live ? fmtS(now - s.t0) : fmtS(s?.seconds)}</span>`;
    view = viewHTML(visitFrame(s) || lastView, { tag: true });
    foot = live ? `<span class="chip live">running</span><span class="doing">${a ? `${a.ic} ${a.tx}` : esc(m.skills[s.skill]?.description || "starting…")}</span>`
      : `${chip(s?.outcome, s?.next, m)}<span class="doing">${esc(s?.detail || "")}</span>`;
  }
  $("rollout").className = cls;
  setHTML($("now-head"), head);
  const f = visitFrame(m.current) || lastView;
  setHTML($("inset"), f && f.file ? viewHTML(f, { small: true }) : "");
  setHTML($("now-foot"), foot);
}

// ------------------------------------------------------------------ graph: one row per phase, typed nodes, routes

const GOOD = ["found", "picked", "dropped", "confirmed", "holding", "placed", "none_left"];
const BAD = ["missed", "not_found", "gave_up", "rejected", "fault", "unreachable", "exhausted"];
// which row (phase) and which kind a skill belongs to; unknown skills get their own row
const PHASE = { find_bowl: "locate", find_tissue: "perceive", pick_tissue: "grasp", drop_in_bowl: "place", verify_in_bowl: "place",
                locate_bins: "locate", find_item: "perceive", pick_item: "grasp", place_item: "place" };      // sort_table
const KIND = { find_bowl: "perceive", find_tissue: "perceive", verify_in_bowl: "perceive", pick_tissue: "act", drop_in_bowl: "act",
               locate_bins: "perceive", find_item: "perceive", pick_item: "act", place_item: "act" };
const NW = 168, NH = 50, GAP = 44, PADX = 18, PADT = 30, PADB = 16, ROWGAP = 30, MARGIN = 20;
let layout = null, layoutKey = "", seenEnds = 0, flashes = {};

function computeLayout(graph) {
  const nodes = graph.nodes;
  const order = [], seen = new Set(), queue = [graph.start];
  while (queue.length) {
    const n = queue.shift();
    if (seen.has(n) || !nodes[n]) continue;
    seen.add(n); order.push(n);
    queue.push(...Object.values(nodes[n].on || {}));
  }
  Object.keys(nodes).forEach((n) => { if (!seen.has(n)) order.push(n); });
  const rows = [], rowOf = {};
  for (const n of order) {
    const node = nodes[n];
    const phase = node.end ? "__end" : PHASE[node.skill] || node.skill;
    let row = rows.find((r) => r.phase === phase);
    if (!row) { row = { phase, nodes: [] }; rows.push(row); }
    row.nodes.push(n); rowOf[n] = row;
  }
  rows.sort((a, b) => (a.phase === "__end") - (b.phase === "__end"));
  const ends = rows.find((r) => r.phase === "__end");
  if (ends) ends.nodes.sort((a, b) => (nodes[a].end === "success" ? -1 : 0) - (nodes[b].end === "success" ? -1 : 0));
  const pos = {};
  let y = MARGIN, width = 0;
  for (const r of rows) {
    const isEnd = r.phase === "__end";
    const top = isEnd ? y + 6 : y + PADT;
    let x = MARGIN + PADX;
    for (const n of r.nodes) {
      const w = nodes[n].end ? Math.max(110, n.length * 8 + 34) : NW;
      pos[n] = { x, y: top, w, h: nodes[n].end ? 40 : NH };
      x += w + GAP;
    }
    r.box = { x: MARGIN, y, w: x - GAP + PADX - MARGIN, h: (isEnd ? 52 : PADT + NH + PADB) };
    width = Math.max(width, r.box.x + r.box.w + MARGIN);
    y += r.box.h + ROWGAP;
  }
  // routes
  const edges = [];
  const start = { x: pos[graph.start].x - 30, y: pos[graph.start].y + NH / 2 };
  for (const [n, node] of Object.entries(nodes)) {
    for (const [out, to] of Object.entries(node.on || {})) {
      const a = pos[n], b = pos[to];
      if (!a || !b) continue;
      let d;
      if (rowOf[n] === rowOf[to] && b.x > a.x && rowOf[n].nodes.indexOf(to) === rowOf[n].nodes.indexOf(n) + 1) {
        d = `M${a.x + a.w},${a.y + a.h / 2} L${b.x - 3},${b.y + b.h / 2}`;            // next in the row: straight
      } else if (n === to) {
        d = `M${a.x + a.w * 0.65},${a.y} C${a.x + a.w * 0.65},${a.y - 34} ${a.x + a.w * 0.35},${a.y - 34} ${a.x + a.w * 0.35},${a.y - 3}`;
      } else if (rowOf[n] === rowOf[to]) {                                                    // same row, not adjacent: arc under
        const x1 = a.x + a.w / 2, x2 = b.x + b.w / 2, yb = a.y + a.h;
        d = `M${x1},${yb} C${x1},${yb + 40} ${x2},${yb + 40} ${x2},${yb + 3}`;
      } else {
        const down = b.y > a.y;
        const x1 = a.x + a.w * (down ? 0.6 : 0.4), y1 = down ? a.y + a.h : a.y;
        const x2 = b.x + b.w * (down ? 0.4 : 0.6), y2 = down ? b.y - 3 : b.y + b.h + 3;
        const k = Math.max(40, Math.abs(y2 - y1) * 0.45);
        d = `M${x1},${y1} C${x1},${y1 + (down ? k : -k)} ${x2},${y2 - (down ? k : -k)} ${x2},${y2}`;
      }
      const kind = GOOD.includes(out) ? "good" : BAD.includes(out) ? "bad" : "neutral";
      edges.push({ key: `${n}|${out}`, from: n, to, out, d, kind });
    }
  }
  return { pos, rows, edges, start, width, height: y - ROWGAP + MARGIN };
}

function renderFlow(m, now) {
  const flow = $("flow");
  $("graph-path").textContent = src === "ep" && ep ? `media/${MODE === "real" ? "real_video" : "sim_rollout"}/${ep.id}/run/graph.json`
    : m.runDir ? `${m.runDir.split("/").slice(-3).join("/")}/graph.json` : "policy graph";
  if (!m.graph) {
    setHTML($("blocks"), MODE === "real" && !allEvents.length ? `<div class="planning-msg">▸ no real run loaded: add one to media/real_video with ui/add_episode.py</div>`
      : `<div class="planning-msg">▸ waiting for the planner<span class="dots"></span></div>`);
    $("edges").innerHTML = ""; flow.style.height = "360px"; layout = null; layoutKey = ""; return;
  }
  const key = JSON.stringify(m.graph);
  if (key !== layoutKey) { layoutKey = key; layout = computeLayout(m.graph); $("blocks").innerHTML = ""; }
  const L = layout, nodes = m.graph.nodes;
  const visits = {}, last = {}, taken = {};
  for (const s of m.steps) {
    if (!s.node) continue;
    visits[s.node] = (visits[s.node] || 0) + 1; last[s.node] = s;
    if (s.next) taken[`${s.node}|${s.outcome}`] = (taken[`${s.node}|${s.outcome}`] || 0) + 1;
  }
  const cur = m.current?.node, endHit = m.end?.node;
  const lastDone = [...m.steps].reverse().find((s) => s.t1);
  const lastEdge = lastDone?.next && !m.result ? `${lastDone.node}|${lastDone.outcome}` : null;
  const doneCount = m.steps.filter((s) => s.t1).length;
  if (doneCount !== seenEnds) {
    if (doneCount > seenEnds && lastDone && seenEnds > 0) flashes[lastDone.node] = { kind: GOOD.includes(lastDone.outcome) ? "ok" : "bad", until: Date.now() + 1600 };
    seenEnds = doneCount;
  }

  const scale = Math.min(1, (flow.clientWidth - 2) / L.width);
  const inner = $("flow-inner");
  inner.style.transform = `scale(${scale})`; inner.style.width = `${L.width}px`;
  inner.style.left = `${Math.max(0, (flow.clientWidth - L.width * scale) / 2)}px`;
  flow.style.height = `${L.height * scale}px`;

  // phase boxes + routes
  let svg = `<defs>${["good", "bad", "neutral", "start"].map((k) => `<marker id="ah-${k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="ah ${k}"/></marker>`).join("")}</defs>`;
  for (const r of L.rows) if (r.phase !== "__end") svg += `<rect x="${r.box.x}" y="${r.box.y}" width="${r.box.w}" height="${r.box.h}" rx="10" class="phase"/><text x="${r.box.x + 12}" y="${r.box.y + 19}" class="phase-label">${esc(r.phase)}</text>`;
  const s0 = L.pos[m.graph.start];
  svg += `<path d="M${L.start.x - 4},${L.start.y} L${s0.x - 3},${L.start.y}" class="route start ${m.steps.length ? "on" : ""}" marker-end="url(#ah-start)"/><circle cx="${L.start.x - 8}" cy="${L.start.y}" r="6" class="start-dot"/>`;
  for (const e of L.edges) {
    const n = taken[e.key] || 0;
    const cls = `route ${e.kind} ${n ? "on" : ""} ${e.key === lastEdge ? "last" : ""}`;
    svg += `<path d="${e.d}" class="${cls}" style="${n ? `stroke-width:${Math.min(2 + n * 0.5, 6)}px` : ""}" marker-end="url(#ah-${e.kind})"><title>${esc(e.from)} → ${esc(e.out)} → ${esc(e.to)}${n ? ` (×${n})` : ""}</title></path>`;
  }
  $("edges").setAttribute("viewBox", `0 0 ${L.width} ${L.height}`);
  $("edges").setAttribute("width", L.width); $("edges").setAttribute("height", L.height);
  $("edges").innerHTML = svg;

  // nodes
  const tnow = Date.now();
  for (const [n, node] of Object.entries(nodes)) {
    let el = $("blocks").querySelector(`[data-n="${CSS.escape(n)}"]`);
    if (!el) {
      el = document.createElement("div"); el.dataset.n = n; $("blocks").appendChild(el);
      const p = L.pos[n];
      Object.assign(el.style, { left: `${p.x}px`, top: `${p.y}px`, width: `${p.w}px`, height: `${p.h}px` });
    }
    let cls = "nd", html;
    if (node.end) {
      cls += ` end ${node.end === "success" ? "done" : "abort"} ${n === endHit ? "hit" : ""}`;
      html = `<div class="nm">${node.end === "success" ? "✓" : "✕"} ${esc(n)}</div>`;
      el.title = node.reason || "";
    } else {
      cls += ` ${KIND[node.skill] || "act"}`;
      if (n === cur) cls += " cur";
      else if (last[n]?.outcome) cls += GOOD.includes(last[n].outcome) ? " was-ok" : " was-bad";
      if (!visits[n] && n !== cur) cls += " never";
      const params = Object.entries(node.params || {}).map(([k, v]) => `${k}=${v}`).join(",");
      html = `<div class="nm">${esc(n)}</div><div class="sub">(${esc(node.skill)}${params ? ` ${esc(params)}` : ""})</div>${visits[n] ? `<span class="badge">×${visits[n]}</span>` : ""}`;
    }
    const fl = flashes[n] && flashes[n].until > tnow ? flashes[n].kind : null;
    if (fl) cls += ` flash-${fl}`;
    if (el.className !== cls) el.className = cls;
    setHTML(el, html);
  }
}


function viewHTML(f, opts = {}) {
  if (!f || !f.file) return `<div class="empty">${opts.empty || "no view yet"}</div>`;
  const [W, H] = f.size || [640, 480];
  let g = "";
  for (const d of f.dets) {
    const tissue = /tissue/i.test(d.prompt);
    const share = (d.limits || {}).ball_max_share;
    for (const b of d.found) {
      const dropped = tissue && share != null && b.share > share;
      const col = dropped ? "#ef6f6c" : tissue ? "#5cc8b8" : "#b9a3ff";
      const [x0, y0, x1, y1] = b.box;
      g += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="${col}" stroke-width="${opts.small ? 5 : 3}" ${dropped ? 'stroke-dasharray="10 7"' : ""} rx="5"/>`;
      if (!opts.small) g += `<rect x="${x0}" y="${Math.max(0, y0 - 22)}" width="${dropped ? 150 : 92}" height="20" fill="${col}" rx="3"/>
        <text x="${x0 + 6}" y="${Math.max(0, y0 - 22) + 14}" font-size="13" font-family="Inter" font-weight="600" fill="#0e1113">${tissue ? "tissue" : "bowl"} ${b.score.toFixed(2)}${dropped ? ` · ${(b.share * 100).toFixed(1)}% too big` : ""}</text>`;
    }
  }
  if (f.servo?.target) {
    const [tx, ty] = f.servo.target, [ax, ay] = f.servo.at, w = opts.small ? 5 : 3;
    g += `<line x1="${ax}" y1="${ay}" x2="${tx}" y2="${ty}" stroke="#f2b544" stroke-width="${w}" stroke-dasharray="8 6"/>
      <circle cx="${tx}" cy="${ty}" r="18" fill="none" stroke="#f2b544" stroke-width="${w}"/><circle cx="${ax}" cy="${ay}" r="6" fill="#f2b544"/>`;
  }
  return `<img src="${frameBase}${encodeURIComponent(f.file)}" alt=""><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${g}</svg>
    ${opts.tag ? `<span class="tag">${esc(f.file)}</span>` : ""}`;
}

function setHTML(el, html) { if (el.dataset.html !== html) { el.dataset.html = html; el.innerHTML = html; } }

function chip(outcome, node, m) {
  if (!outcome) return `<span class="chip live">running</span>`;
  if (outcome === "fault") return `<span class="chip badc">fault</span>`;
  const end = m.graph?.nodes?.[node];
  const good = ["found", "picked", "dropped", "confirmed"].includes(outcome);
  const bad = end?.end === "failure" || ["missed", "not_found", "gave_up", "rejected"].includes(outcome);
  return `<span class="chip ${good ? "good" : bad ? "badc" : "neutral"}">${esc(outcome)}</span>`;
}

let mainCam = null;  // the camera shown big on the sim page (click a thumbnail to switch)
function renderLive(l) {
  const cams = $("cams");
  if (cams.dataset.rec) { renderLiveState(l); return; }  // the strip shows a recorded run's videos
  if (!mainCam || !l.cameras.includes(mainCam)) mainCam = l.cameras.find((c) => /overview/.test(c)) || l.cameras[0] || null;
  const main = $("live-img");
  if (mainCam && !main.dataset.busy) {
    const next = new Image();
    main.dataset.busy = "1";
    next.onload = () => { main.src = next.src; delete main.dataset.busy; };
    next.onerror = () => delete main.dataset.busy;
    next.src = `/cam/${encodeURIComponent(mainCam)}.jpg?${Date.now()}`;
  }
  const have = [...cams.querySelectorAll("figure")].map((f) => f.dataset.name).join();
  if (have !== l.cameras.join()) {
    cams.innerHTML = l.cameras.map((n) => `<figure class="cam" data-name="${esc(n)}"><img alt="${esc(n)}"><figcaption>${esc(n)}</figcaption></figure>`).join("");
  }
  for (const fig of cams.querySelectorAll("figure")) {
    fig.classList.toggle("main", fig.dataset.name === mainCam);
    const img = fig.querySelector("img");
    if (img.dataset.busy) continue;
    const next = new Image();
    img.dataset.busy = "1";
    next.onload = () => { img.src = next.src; delete img.dataset.busy; };
    next.onerror = () => delete img.dataset.busy;
    next.src = `/cam/${encodeURIComponent(fig.dataset.name)}.jpg?${Date.now()}`;
  }
  renderLiveState(l);
}
function renderLiveState(l) {
  $("station").textContent = l.station || "station…";
  const kv = [];
  if (l.arm && !l.arm.error) {
    kv.push(["tool", `${(l.arm.tool_mm || []).join(", ")} mm`], ["joints", `${(l.arm.joints_deg || []).join(", ")}°`],
      ["gripper", l.arm.gripper != null ? Number(l.arm.gripper).toFixed(2) : "–"]);
  } else if (l.arm?.error) kv.push(["arm", l.arm.error]);
  if (l.scene) {
    kv.push(["score", `${l.scene.score.in_bowl} / ${l.scene.score.balls} in the bowl`], ["bowl", `${l.scene.bowl_mm.slice(0, 2).join(", ")} mm`],
      ["tissues", l.scene.balls_mm.slice(0, l.scene.score.balls).map((b) => `(${b.slice(0, 2).join(", ")})`).join(" ")], ["sim time", `${l.scene.sim_time} s`]);
  }
  $("kv").innerHTML = kv.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}


// ------------------------------------------------------------------ wiring: live polling and replay

let allEvents = [];
let replayAt = AT;            // seconds after the run started that the page shows; null = live
let replayTimer = null;
function clock() { return replayAt != null && allEvents.length ? allEvents[0].t + replayAt : Date.now() / 1000 - serverSkew; }
// The events up to the moment shown. With a video playing, the task and the graph are shown from its first frame
// even when the video starts before the run (a real recording usually does).
function cut() {
  if (replayAt == null || !allEvents.length) { events = allEvents; return; }
  const until = allEvents[0].t + replayAt, always = playback() ? ["start", "graph", "limits"] : [];
  events = allEvents.filter((e) => e.t <= until || always.includes(e.event));
}

async function pollTrace() {
  if (src === "ep") return;
  try {
    const r = await (await fetch(`/api/trace?since=${allEvents.length}`)).json();
    serverSkew = Date.now() / 1000 - r.now;
    if (r.reset || (tracePath && r.path !== tracePath)) { allEvents = []; layoutKey = ""; seenEnds = 0; flashes = {}; }
    tracePath = r.path;
    if (r.reset) return pollTrace();
    allEvents.push(...r.events);
  } catch {}
  cut(); render();
}

function replay() {
  if (!allEvents.length) return;
  clearInterval(replayTimer);
  const end = allEvents[allEvents.length - 1].t - allEvents[0].t;
  const speed = Math.max(4, end / 45);          // a whole run in about 45 s
  replayAt = 0; seenEnds = 0; flashes = {};
  $("replay").textContent = `■ stop (${speed.toFixed(0)}×)`;
  replayTimer = setInterval(() => {
    replayAt += speed * 0.1;
    if (replayAt >= end) stopReplay(); else { cut(); render(); }
  }, 100);
}
function stopReplay() {
  clearInterval(replayTimer); replayTimer = null; replayAt = null;
  $("replay").textContent = "↻ replay"; cut(); render();
}
// ---- sources: what the left video shows and which run the graph is.
//   live  sim only: the live camera and the running trace
//   rec   sim only: this run's recording (sim_robot/tools/recorder.py), once the run has ended
//   ep    a recorded run from media/sim_rollout or media/real_video (ui/add_episode.py), video + its own graph log
// For rec and ep the graph follows the video: video frame i of a camera was taken at times[camera][i] (wall clock);
// a video without frame times (real) maps video time t to t0 + t.
let src = "live", rec = null, ep = null, userPicked = false, epList = [];
function playback() { return src === "rec" ? rec : src === "ep" ? ep : null; }
function camOf(p) { return p.videos[mainCam] ? mainCam : Object.keys(p.videos)[0]; }
function wallAt(p, ct) {
  const times = p.times && p.times[camOf(p)];
  if (times && times.length) return times[Math.min(times.length - 1, Math.max(0, Math.floor(ct * (p.fps || 2))))];
  return p.t0 + ct;
}
function syncThumbs() {
  const v = $("real-video");
  $("cams").querySelectorAll("video").forEach((t) => {
    if (t.playbackRate !== v.playbackRate) t.playbackRate = v.playbackRate;
    if (Math.abs(t.currentTime - v.currentTime) > 0.3 * Math.max(1, v.playbackRate)) t.currentTime = v.currentTime;
    if (v.paused && !t.paused) t.pause();
    if (!v.paused && t.paused) t.play().catch(() => {});
  });
}
function sync() {
  const p = playback();
  if (p) syncThumbs();
  if (!p || !allEvents.length) return;
  replayAt = wallAt(p, $("real-video").currentTime) - allEvents[0].t;
  cut(); render();
}
function resetGraph() { layoutKey = ""; seenEnds = 0; flashes = {}; }
function showSource() {
  const v = $("real-video"), p = playback();
  if (p && !p.videos[mainCam]) mainCam = Object.keys(p.videos).find((c) => /overview/.test(c)) || Object.keys(p.videos)[0];
  $("srcbar").hidden = false;
  $("srcbar").querySelectorAll("button").forEach((b) => {
    b.hidden = MODE === "real" || STATIC;
    b.classList.toggle("on", b.dataset.src === src);
    if (b.dataset.src === "rec") b.disabled = !rec;
  });
  $("ep-select").value = src === "ep" ? ep.id : "";
  v.hidden = !p; $("live-img").hidden = !!p || MODE === "real" || STATIC;
  // a recorded run: the live cameras and live robot state below would show something else, so hide them and
  // switch between this run's own videos with buttons instead
  // A recorded run keeps the three-camera strip, but with that run's own videos, kept in step with the big one
  // (click one to make it the big view); the live robot state below is hidden, it would show something else.
  for (const id of ["kv", "station"]) $(id).hidden = !!p || MODE === "real" || STATIC;
  const strip = $("cams"), cams = p ? Object.keys(p.videos) : [];
  strip.hidden = MODE === "real" || (p && cams.length < 2);
  if (p && cams.length > 1) {
    const key = cams.map((c) => p.videos[c]).join();
    if (strip.dataset.rec !== key) {
      strip.dataset.rec = key;
      strip.innerHTML = cams.map((c) => `<figure class="cam" data-name="${esc(c)}"><video muted playsinline preload="auto" src="${p.videos[c]}"></video><figcaption>${esc(c)}</figcaption></figure>`).join("");
      strip.querySelectorAll("video").forEach((t) => { t.defaultPlaybackRate = SPEED; t.playbackRate = $("real-video").playbackRate; });
    }
    strip.querySelectorAll("figure").forEach((f) => f.classList.toggle("main", f.dataset.name === camOf(p)));
  } else if (strip.dataset.rec) { strip.dataset.rec = ""; strip.innerHTML = ""; }
  frameBase = src === "ep" ? ep.frames : "/run/";
  if (p) {
    const url = p.videos[camOf(p)];
    if (v.dataset.src !== url) {
      const keep = v.dataset.src && v.dataset.ep === (ep?.id || "rec") ? v.currentTime : Number(qs.get("t") || 0);
      v.dataset.src = url; v.dataset.ep = ep?.id || "rec"; v.src = url;
      v.addEventListener("loadedmetadata", () => { v.currentTime = keep; }, { once: true });
    }
  } else { v.pause(); replayAt = null; cut(); render(); }
  $("rec-note").textContent = src === "ep" ? (ep.timing === "exact" ? "timed log" : "timing estimated from step durations")
    : src === "rec" ? `this run: ${rec.folder.split("/").pop()}`
    : MODE === "sim" ? (rec ? "this run's recording is ready" : "recording appears when the run ends (recorder.py running)") : "";
  sync();
}
async function loadEpisode(id) {
  try {
    const r = await fetch(STATIC ? `api/episode-${MODE}-${encodeURIComponent(id)}.json` : `/api/episode?kind=${MODE}&id=${encodeURIComponent(id)}`);
    if (!r.ok) return;
    ep = await r.json(); src = "ep"; userPicked = true;
    allEvents = ep.events; tracePath = `episode:${id}`; resetGraph();
    showSource();
  } catch {}
}
async function loadEpisodeList() {
  try { epList = await (await fetch(STATIC ? `api/episodes-${MODE}.json` : `/api/episodes?kind=${MODE}`)).json(); } catch { return; }
  const folder = MODE === "real" ? "media/real_video" : "media/sim_rollout";
  const opts = [`<option value="">${epList.length ? `▾ recorded runs (${epList.length})` : `no recorded runs in ${folder}`}</option>`]
    .concat(epList.map((e) => `<option value="${esc(e.id)}">${e.featured ? "★ " : ""}${esc(e.start || e.id)} · ${esc((e.result?.status || "") + (e.result?.attempts != null ? `, ${e.result.attempts} grasps` : ""))}${e.timing === "approximate" ? " · ~timing" : ""}</option>`));
  const sel = $("ep-select"), cur = sel.value;
  sel.innerHTML = opts.join(""); sel.value = cur;
  if (MODE === "real") {
    $("real-help").hidden = epList.length > 0;
    $("real-help").textContent = "No real runs yet. Add one (video + its pick_gap run directory, ideally its gap_watch trace):\n\n"
      + "  cd real_robot\n  uv run python ../ui/add_episode.py real --video run.mp4 --run runs/<time> --trace ../ui/runs/<time>.jsonl\n\n"
      + "It lands in media/real_video/<id>/ and shows up here.";
    $("real-view").hidden = !epList.length;
    if (!ep && epList.length) loadEpisode(qs.get("ep") || epList[0].id);
  } else if (!ep && qs.get("ep")) loadEpisode(qs.get("ep"));
  else if (!ep && !userPicked && !liveRunning()) {   // nothing running live: open the featured run (or the newest)
    const f = epList.find((e) => e.featured) || epList[0];
    if (f) loadEpisode(f.id).then(() => { userPicked = false; });
  }
}
// a live run is going: its trace has events, no end yet, and the last one is under a minute old
function liveRunning() {
  if (STATIC || src === "ep" || !allEvents.length) return false;
  const last = allEvents[allEvents.length - 1];
  return !allEvents.some((e) => e.event === "result" || e.event === "exit") && Date.now() / 1000 - serverSkew - last.t < 60;
}
function goLive() {
  if (src === "ep") { allEvents = []; tracePath = ""; resetGraph(); }
  src = "live"; ep = null; userPicked = true; showSource(); pollTrace();
}
function goRec() {
  if (!rec) return;
  if (src === "ep") { allEvents = []; tracePath = ""; resetGraph(); }
  src = "rec"; ep = null; userPicked = true; showSource(); pollTrace();
}
async function pollSimRecording() {
  if (MODE !== "sim" || src === "ep" || !allEvents.length) return;
  try {
    const r = await (await fetch("/api/sim_recording")).json();
    const changed = JSON.stringify(r?.videos) !== JSON.stringify(rec?.videos);
    rec = r && Object.keys(r.videos || {}).length ? r : null;
    const finished = allEvents.some((e) => e.event === "result" || e.event === "exit");
    if (rec && finished && !userPicked && src === "live") { src = "rec"; showSource(); }
    else if (changed) showSource();
  } catch {}
}
$("srcbar").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || b.disabled) return;
  b.dataset.src === "live" ? goLive() : goRec();
});
$("ep-select").addEventListener("change", (e) => { if (e.target.value) loadEpisode(e.target.value); else if (MODE === "sim") goLive(); });

$("replay").addEventListener("click", () => {
  if (playback()) { const v = $("real-video"); v.currentTime = 0; v.play(); return; }
  replayTimer ? stopReplay() : replay();
});
$("cams").addEventListener("click", (e) => { const f = e.target.closest("figure"); if (f) { mainCam = f.dataset.name; if (playback()) showSource(); } });
document.querySelectorAll(".tabs a").forEach((a) => a.classList.toggle("on", a.dataset.page === MODE));

async function pollLive() {
  try { renderLive(await (await fetch("/api/live")).json()); } catch {}
}
$("real-video").defaultPlaybackRate = SPEED;   // kept when the source changes
$("real-video").playbackRate = SPEED;
["timeupdate", "seeked", "play", "pause", "ratechange"].forEach((ev) => $("real-video").addEventListener(ev, sync));
setTimeout(loadEpisodeList, MODE === "sim" ? 900 : 0); setInterval(loadEpisodeList, 10000);
if (MODE === "real") {
  for (const id of ["cams", "kv", "station", "live-img"]) $(id).hidden = true;
  $("replay").textContent = "↻ play from start";
  src = "ep"; $("srcbar").hidden = false;
  $("srcbar").querySelectorAll("button").forEach((b) => (b.hidden = true));
  setInterval(sync, 250);
} else if (STATIC) {   // published copy: recorded runs only
  src = "ep"; $("srcbar").hidden = false;
  $("srcbar").querySelectorAll("button").forEach((b) => (b.hidden = true));
  for (const id of ["kv", "station", "live-img"]) $(id).hidden = true;
  setInterval(sync, 250);
} else {
  pollTrace(); pollLive();
  setInterval(() => { if (src !== "ep") pollTrace(); }, 800);
  setInterval(pollLive, 250);
  setTimeout(() => { if (src !== "ep") showSource(); pollSimRecording(); }, 600);
  setInterval(pollSimRecording, 3000);
}
