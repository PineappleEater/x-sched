/* Scheduler metrics drawer tab, jump-to-latest button, and KPI popover positioning.
   Read-only sources: /api/brief and /api/metrics (scheduler core metrics.db). */
(() => {
  "use strict";
  // This page needs event and chat endpoints that a deployment has to provide itself, so its tab is opt-in.
  const tab = document.querySelector('[data-v8tab="core"]');
  if (tab) tab.hidden = !(window.__DASH_CONFIG || {}).core_page;
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const f = (v, n = 0) => (v == null || !Number.isFinite(+v) ? "–" : Number(v).toFixed(n));
  const RANGES = [["1h", 3600], ["6h", 21600], ["24h", 86400], ["Overnight", -1], ["7d", 604800]];
  const REASON = {
    DEPENDENCY: "Waiting dep", ONE_SATURATED_JOB_PER_CARD: "Card saturated", INSUFFICIENT_GPU_MEMORY: "Low VRAM",
    EXCLUSIVE_OCCUPIED: "Exclusive occupied", SMQ_DISPATCH_BACKLOG: "Dispatch backlog", BLOCKED_PIN_COMPLIANCE: "Pinned elsewhere",
    DATA_UNAVAILABLE: "Missing data", HOST_PAUSED: "Host paused", STALE_OR_UNREACHABLE: "Node unreachable", WAIT_READY_TIME: "Backing off",
    WAIT_EXT_UTIL_100PCT: "External busy", LEASE_NOT_ACTIVE: "Lease inactive", UNSPECIFIED: "Unspecified",
  };
  const STATE = { busy: "Busy", no_work: "No work", gate: "Waiting dep", compliance: "Pinned elsewhere", data_sync_or_soft_pin: "Missing data",
    router: "Runnable unplaced", filler_not_placed: "Filler unplaced", unknown: "Unknown", unattributed: "Unattributed" };
  const PALETTE = ["var(--line-0)", "var(--line-1)", "var(--line-2)", "var(--line-3)", "var(--line-4)", "var(--line-other)"];
  let pane = null, timer = null, busy = false;
  let range = localStorage.dash_sm_range || "6h";
  let open = JSON.parse(localStorage.dash_sm_open || "{}");

  function span() {
    const now = Date.now() / 1000;
    if (range === "Overnight") {
      const d = new Date(); d.setHours(8, 0, 0, 0);
      let e = d.getTime() / 1000; if (e > now) e -= 86400;
      return [e - 36000, e];
    }
    const r = RANGES.find((x) => x[0] === range) || RANGES[1];
    return [now - r[1], now];
  }
  const hhmm = (t) => { const d = new Date(t * 1000); return String(d.getHours()).padStart(2, "0") + ":" + String(d.getMinutes()).padStart(2, "0"); };
  const day = (t) => { const d = new Date(t * 1000); return d.getMonth() + 1 + "-" + d.getDate(); };

  function chart(series, { t0, t1, h = 120, ymax = 0, unit = "", stacked = false } = {}) {
    const W = 400, L = 34, R = 6, T = 6, B = 18;
    let top = ymax;
    for (const s of series) for (const p of s.pts) if (p[1] != null) top = Math.max(top, stacked ? p[2] ?? p[1] : p[1]);
    top = top || 1;
    const X = (t) => L + ((t - t0) / Math.max(1, t1 - t0)) * (W - L - R);
    const Y = (v) => T + (1 - v / top) * (h - T - B);
    let g = `<svg class="sm-chart" viewBox="0 0 ${W} ${h}" preserveAspectRatio="none" style="height:${h}px">`;
    for (let i = 0; i <= 3; i++) {
      const v = (top * i) / 3, y = Y(v);
      g += `<line x1="${L}" x2="${W - R}" y1="${y}" y2="${y}" class="sm-grid"/><text x="${L - 5}" y="${y + 3.5}" class="sm-ax" text-anchor="end">${f(v)}${i === 3 ? unit : ""}</text>`;
    }
    const n = 4;
    for (let i = 0; i <= n; i++) {
      const t = t0 + ((t1 - t0) * i) / n;
      g += `<text x="${X(t)}" y="${h - 4}" class="sm-ax" text-anchor="${i === 0 ? "start" : i === n ? "end" : "middle"}">${t1 - t0 > 86400 * 1.5 ? day(t) + " " : ""}${hhmm(t)}</text>`;
    }
    for (const s of series) {
      if (s.band) {
        let segs = [], cur = [];
        for (const p of s.pts) { if (p[1] == null || p[2] == null) { if (cur.length) segs.push(cur); cur = []; } else cur.push(p); }
        if (cur.length) segs.push(cur);
        for (const c of segs) {
          const d = "M" + c.map((p) => X(p[0]).toFixed(1) + " " + Y(p[2]).toFixed(1)).join("L") + "L" + c.slice().reverse().map((p) => X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join("L") + "Z";
          g += `<path d="${d}" fill="${s.color}" opacity="${s.op ?? 0.9}"/>`;
        }
      } else {
        let d = "", pen = false;
        for (const [t, v] of s.pts) { if (v == null) { pen = false; continue; } d += (pen ? "L" : "M") + X(t).toFixed(1) + " " + Y(v).toFixed(1); pen = true; }
        g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.w || 1.6}" ${s.dash ? 'stroke-dasharray="4 3"' : ""} vector-effect="non-scaling-stroke"/>`;
      }
    }
    return g + "</svg>";
  }
  const legend = (items) => `<div class="sm-legend">${items.map(([n, c, dash]) => `<span><i style="${dash ? `border-top:2px dashed ${c};height:0;background:none` : `background:${c}`}"></i>${esc(n)}</span>`).join("")}</div>`;
  const section = (key, title, body, extra = "") =>
    `<details class="sm-sec" data-sm-key="${key}" ${open[key] === false ? "" : "open"}><summary><span>${title}</span>${extra}</summary><div class="sm-sec-b">${body}</div></details>`;

  function briefBlock(b) {
    if (!b) return section("brief", "Compute Brief", '<div class="sm-empty">Brief unavailable</div>');
    const now = b.now || {}, hosts = Object.keys(now);
    const cards = hosts.reduce((a, h) => a + (now[h].cards || 0), 0), empty = hosts.reduce((a, h) => a + (now[h].empty || 0), 0);
    const own = hosts.reduce((a, h) => a + (now[h].own || 0), 0), ext = hosts.reduce((a, h) => a + (now[h].ext || 0), 0), tot = hosts.reduce((a, h) => a + (now[h].total || 0), 0);
    const queue = b.queue || {};
    let pend = 0, dep = 0;
    for (const c of Object.values(queue)) for (const [k, v] of Object.entries(c)) { if (k === "DEPENDENCY") dep += v; else pend += v; }
    const lw = b.lowwater || {};
    const stat = (k, v, sub, cls = "") => `<div class="sm-stat ${cls}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${sub}</div></div>`;
    let html = `<div class="sm-stats">${stat("Usable GPUs", `${cards - empty}<small>/${cards} busy</small>`, `${empty} idle`)}${stat("VRAM", `${f(own)}<small>/${f(tot)} GiB</small>`, `Ext ${f(ext)} · Free ${f(tot - own - ext)}`)}${stat("Queue", `${pend}<small> blocked</small>`, `Dep ${dep}`)}${stat("In 90m", `${lw.idle_cards_at_lead ?? "–"}<small> idle</small>`, lw.low ? "Below low-water" : `Floor ${lw.threshold_cards ?? 4}`, lw.low ? "warn" : "")}</div>`;
    const fc = b.forecast_free_card_h || {};
    if (Object.keys(fc).length)
      html += `<div class="sm-sub">Forecast free GPU-h (2h / 6h / 12h)</div><div class="sm-kv">${Object.entries(fc).map(([h, v]) => `<div><span>${esc(h)}</span><b>${f(v["2h"], 1)} · ${f(v["6h"], 1)} · ${f(v["12h"], 1)}</b></div>`).join("")}</div>`;
    const walls = (b.data_walls || []).slice(0, 4);
    if (walls.length)
      html += `<div class="sm-sub">Data staging impact</div>${walls.map((w) => `<div class="sm-item"><div><b>${esc(w.host)}</b> missing ${w.labels.map((x) => `<code>${esc(x)}</code>`).join(" ")}</div><div class="sm-meta">${w.jobs} jobs · ~${f(w.gpu_h, 1)} GPU-h · ${esc(Object.keys(w.lines || {}).join(","))}</div></div>`).join("")}`;
    const lowmem = b.saturated_low_memory || [], over = b.over_reserved || [];
    if (lowmem.length || over.length)
      html += `<div class="sm-sub">Highlights</div>${lowmem.slice(0, 4).map((x) => `<div class="sm-item"><div><b>${esc(x.card)}</b> util ${x.util}% · VRAM ${f(x.own_gib, 1)}/${x.total_gib} GiB</div><div class="sm-meta">Batch headroom: ${esc((x.jobs || []).slice(0, 2).join(", "))}</div></div>`).join("")}${over.slice(0, 4).map((o) => `<div class="sm-item"><div><b>${esc(o.job)}</b></div><div class="sm-meta">Req ${o.alloc_gib} / Peak ${o.peak_gib} GiB · ${esc(o.host)}/${esc(o.gpu)}</div></div>`).join("")}`;
    const age = Math.round((Date.now() / 1000 - (b.ts || 0)) / 60);
    return section("brief", "Compute Brief", html, `<em>${age}m ago</em>`);
  }

  // Start the time axis at the first recorded sample so sparse histories do not leave leading blank space.
  const axis = (d, P) => ({ t0: P.length ? Math.max(d.start, P[0][0]) : d.start, t1: d.end });
  function poolBlock(d) {
    const P = d.pool_series || [], o = axis(d, P);
    if (!P.length) return section("pool", "Pool VRAM (Usable GPUs)", '<div class="sm-empty">No records in this window</div>');
    const own = P.map(([t, p]) => [t, 0, p.gib_own]), ext = P.map(([t, p]) => [t, p.gib_own, p.gib_used_usable]), free = P.map(([t, p]) => [t, p.gib_used_usable, p.gib_usable]);
    const last = P[P.length - 1][1];
    const body = chart([{ band: 1, pts: free, color: "var(--track)", op: 1 }, { band: 1, pts: ext, color: "var(--foreign)" }, { band: 1, pts: own, color: "var(--line-0)" }, { pts: P.map(([t, p]) => [t, p.gib_alloc]), color: "var(--text-2)", dash: 1, w: 1.4 }], { ...o, h: 130, stacked: true, unit: "G" }) +
      legend([["Ours (used)", "var(--line-0)"], ["External", "var(--foreign)"], ["Free", "var(--track)"], ["Booked", "var(--text-2)", 1]]);
    return section("pool", "Pool VRAM (Usable GPUs)", body, `<em>Now ${f(last.gib_own)} / ${f(last.gib_usable)} GiB</em>`);
  }

  function queueBlock(d) {
    const P = d.pool_series || [], o = axis(d, P);
    if (!P.length) return "";
    const keys = new Set();
    for (const [, p] of P) for (const k of Object.keys(p)) if (k.startsWith("blocked_") || k === "cards_empty_usable") keys.add(k);
    const avg = (k) => P.reduce((s, [, p]) => s + (p[k] || 0), 0) / P.length;
    const ks = [...keys].sort((a, b) => avg(b) - avg(a)).slice(0, 5);
    const name = (k) => (k === "cards_empty_usable" ? "Idle GPUs" : REASON[k.slice(8)] || k.slice(8));
    const body = chart(ks.map((k, i) => ({ pts: P.map(([t, p]) => [t, p[k] ?? 0]), color: PALETTE[i % PALETTE.length], w: 1.5 })), { ...o, h: 110 }) +
      legend(ks.map((k, i) => [name(k), PALETTE[i % PALETTE.length]]));
    return section("queue", "Idle GPUs & Queue Reasons", body);
  }

  function cardsBlock(d) {
    const cs = d.cards || [];
    if (!cs.length) return section("cards", "Per-GPU Stats", '<div class="sm-empty">No records in this window</div>');
    const rows = cs.map((c) => {
      const t = c.total || 1, own = Math.max(0, c.own || 0), ext = Math.max(0, c.ext || 0);
      const pw = Math.min(100, (own / t) * 100), ew = Math.min(100 - pw, (ext / t) * 100);
      const top = Object.entries(c.states || {}).filter(([k]) => k !== "Busy" && k !== "busy").sort((a, b) => b[1] - a[1])[0];
      const tag = top && top[1] >= 0.2 ? `<span class="sm-tag">${esc(top[0])} ${f(top[1] * 100)}%</span>` : "";
      const u = c.util;
      const ucls = u == null ? "" : u >= 80 ? "hi" : u >= 40 ? "mid" : "lo";
      return `<div class="sm-card" title="Coverage ${f(c.coverage * 100)}% · Booked ${f(c.alloc, 1)} GiB · Avg jobs ${f(c.jobs, 1)}"><div class="sm-card-h"><span class="sm-card-n">${esc(c.host)} <b>GPU${esc(c.gpu)}</b></span>${tag}<span class="sm-util ${ucls}">${f(u)}%</span></div><div class="sm-bar"><i class="own" style="width:${pw}%"></i><i class="ext" style="width:${ew}%"></i>${c.alloc ? `<s style="left:${Math.min(100, (c.alloc / t) * 100)}%"></s>` : ""}</div><div class="sm-card-f"><span>Ours ${f(own, 1)} · Ext ${f(ext, 1)}</span><span>Free ${f(c.free, 1)} / ${f(t)} GiB</span></div></div>`;
    }).join("");
    return section("cards", "Per-GPU (Window Mean)", rows + legend([["Ours", "var(--line-0)"], ["External", "var(--foreign)"], ["Booked", "var(--text-2)", 1]]));
  }

  function linesBlock(d) {
    const L = d.line_series || {};
    const rows = Object.entries(L).map(([k, v]) => { const n = v.length || 1, m = (i) => v.reduce((s, r) => s + r[i], 0) / n; return [k, m(1), m(2), m(3)]; }).sort((a, b) => b[2] - a[2]);
    if (!rows.length) return "";
    return section("lines", "Per-Line Usage", `<table class="sm-table"><tr><th>Line</th><th>Running</th><th>Booked GiB</th><th>Queued</th></tr>${rows.map((r) => `<tr><td>${esc(r[0])}</td><td>${f(r[1], 1)}</td><td>${f(r[2])}</td><td>${f(r[3])}</td></tr>`).join("")}</table>`);
  }

  async function load() {
    if (!pane || busy) return;
    busy = true;
    const [a, b] = span();
    try {
      const [m, br] = await Promise.all([
        fetch(`/api/metrics?start=${a}&end=${b}`).then((r) => r.json()).catch(() => ({ error: "Failed to load metrics" })),
        fetch("/api/brief").then((r) => r.json()).catch(() => ({})),
      ]);
      const scroll = pane.scrollTop;
      const head = `<div class="sm-top"><div class="sm-seg">${RANGES.map(([n]) => `<button data-sm-range="${n}" aria-pressed="${n === range}">${n}</button>`).join("")}</div><span class="sm-res">${m.error ? esc(m.error) : `${Math.round((m.step || 60) / 60)}m / pt`}</span></div>`;
      pane.innerHTML = head + briefBlock(br.brief) + (m.error ? "" : poolBlock(m) + queueBlock(m) + cardsBlock(m) + linesBlock(m)) +
        (br.text ? `<details class="sm-sec" data-sm-key="full" ${open.full ? "open" : ""}><summary><span>Full Brief (Text)</span></summary><pre class="sm-pre">${esc(br.text)}</pre></details>` : "") +
        `<div class="sm-foot">Sources: scheduler metrics.db (sampled every 2.5s, aggregated per minute) and compute brief. Missing telemetry is left blank, not counted as 0.</div>`;
      pane.scrollTop = scroll;
    } finally {
      busy = false;
      updateJump();
    }
  }

  function bind(p) {
    if (p.dataset.smBound) return;
    p.dataset.smBound = "1";
    p.addEventListener("click", (e) => {
      const r = e.target.closest("[data-sm-range]");
      if (r) { range = r.dataset.smRange; localStorage.dash_sm_range = range; load(); }
    });
    p.addEventListener("toggle", (e) => {
      const d = e.target.closest?.("[data-sm-key]");
      if (d) { open[d.dataset.smKey] = d.open; localStorage.dash_sm_open = JSON.stringify(open); }
    }, true);
  }

  /* ---- Drawer: jump to latest (bottom) ---- */
  let jumpBtn = null, drawerEl = null;
  function activeScroller() {
    if (!drawerEl) return null;
    const panes = [drawerEl.querySelector("#core-alert-body, .body"), document.getElementById("core-side-journal"), document.getElementById("core-side-metrics")].filter((x) => x && !x.hidden);
    const p = panes[0];
    if (!p) return null;
    const inner = [...p.querySelectorAll(".core-feed")].find((x) => x.scrollHeight > x.clientHeight + 4);
    if (inner) return inner;
    return p.scrollHeight > p.clientHeight + 4 ? p : null;
  }
  function updateJump() {
    if (!jumpBtn) return;
    const s = activeScroller();
    const far = s && s.scrollHeight - s.scrollTop - s.clientHeight > 80;
    jumpBtn.hidden = !far;
  }
  function mountJump(drawer) {
    drawerEl = drawer;
    drawer.querySelector(".side-jump")?.remove();
    jumpBtn = document.createElement("button");
    jumpBtn.className = "side-jump";
    jumpBtn.type = "button";
    jumpBtn.hidden = true;
    jumpBtn.setAttribute("aria-label", "Jump to latest");
    jumpBtn.innerHTML = '<svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v9M3.5 8.5 8 13l4.5-4.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>Latest';
    jumpBtn.onclick = () => { const s = activeScroller(); if (s) s.scrollTo({ top: s.scrollHeight, behavior: "smooth" }); };
    drawer.append(jumpBtn);
    drawer.addEventListener("scroll", updateJump, true);
    setInterval(() => { if (!drawer.hidden) updateJump(); }, 1000);
  }

  /* ---- Top KPI hover popovers: flip right-edge cards left so they stay in viewport ---- */
  function fixPops() {
    for (const k of document.querySelectorAll(".kpi2:hover, .kpi2:focus-within")) {
      const p = k.querySelector(".kpi-pop");
      if (!p) continue;
      const kr = k.getBoundingClientRect();
      const want = Math.min(400, window.innerWidth - 32);
      p.classList.toggle("pop-flip", kr.left + want > window.innerWidth - 16);
    }
  }
  document.addEventListener("mouseover", (e) => { if (e.target.closest?.(".kpi2")) fixPops(); }, true);
  document.addEventListener("focusin", (e) => { if (e.target.closest?.(".kpi2")) fixPops(); }, true);
  setInterval(fixPops, 400);

  window.__schedMetrics = {
    show(p) { pane = p; bind(p); load(); clearInterval(timer); timer = setInterval(() => { if (pane && !pane.hidden && !document.hidden) load(); }, 60000); },
    hide() { clearInterval(timer); timer = null; },
    mountJump, updateJump,
  };
})();
(() => {
  "use strict";
  const $ = (id) =>
      document.getElementById(id) || window.__dashboardMorph?.get?.(id),
    esc = (v) =>
      String(v ?? "").replace(
        /[&<>"']/g,
        (c) =>
          ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;",
          })[c],
      ),
    labels = {
      user: "Me (User)",
      nlp: "NLP Lead",
      vision: "Vision Lead",
      systems: "Systems Lead",
      bio: "Bio Lead",
      system: "System Alerts",
      agent: "Scheduler Agent",
    },
    state = {
      participant: "all",
      mode: "conversation",
      thread: "all",
      events: new Map(),
      cursor: 0,
      data: null,
      threads: [],
      messages: new Map(),
      source: null,
      follow: true,
      newCount: 0,
      types: new Set(),
      line: "",
      machine: "",
      query: "",
      critical: false,
      polling: false,
      stream: null,
      chatCursor: 0,
      chatKey: "",
      raw: false,
      sideFilter: "All",
      error: "",
    };
  async function get(path) {
    const r = await fetch(path, {
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    const d = await r.json();
    if (!r.ok || d.error) throw Error(d.error || `HTTP ${r.status}`);
    return d;
  }
  let writing = Promise.resolve();
  function post(path, body) {
    const work = writing
      .catch(() => {})
      .then(async () => {
        const { token } = await get("/api/write-token");
        const r = await fetch(path, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Policy-Token": token,
          },
          body: JSON.stringify(body),
        });
        const d = await r.json();
        if (!r.ok || d.error) throw Error(d.error || "Action rejected");
        return d;
      });
    writing = work;
    return work;
  }
  function filter(e, side = false) {
    if (state.critical && !e.critical) return false;
    if (state.types.size && !state.types.has(e.kind)) return false;
    if (state.line && e.line !== state.line) return false;
    if (state.machine && e.machine !== state.machine) return false;
    if (
      state.query &&
      !JSON.stringify(e).toLowerCase().includes(state.query.toLowerCase())
    )
      return false;
    if (side && state.sideFilter !== "All") {
      const kinds = { Placed: ["placed"], Failed: ["failed"], Operator: ["operator"] };
      if (!kinds[state.sideFilter]?.includes(e.kind)) return false;
    }
    return true;
  }
  const time = (t) =>
    new Date(t * 1000).toLocaleTimeString("zh-CN", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    });
  function chips(e) {
    return (
      '<div class="core-chips">' +
      [
        ["line", e.line],
        ["machine", e.machine],
        ["GPU", e.gpu],
        ["job", e.job],
        ["version", e.version],
      ]
        .filter(([, v]) => v !== undefined && v !== null && v !== "")
        .map(([k, v]) =>
          k === "job"
            ? `<button class="core-chip" data-core-job="${esc(v)}" title="Inspect job wait reason">${esc(v)}</button>`
            : `<span class="core-chip ${k === "line" ? "core-line" : ""}" ${k === "line" ? `data-line="${esc(v)}"` : ""}>${k === "GPU" ? "GPU " : k === "version" ? "v" : ""}${esc(v)}</span>`,
        )
        .join("") +
      "</div>"
    );
  }
  function text(v) {
    return esc(v).replace(
      /(\b\d+(?:\.\d+)?\s*(?:GiB|GB|%|min|hr|s|h)\b)/g,
      '<span class="core-number">$1</span>',
    );
  }
  function event(e, inline = false) {
    let raw = String(e.text || "").replace(/:\s*ETA\s*unknown/gi, ": still waiting"),
      blob = "";
    const jm = raw.match(/\s*·?\s*(\{[\s\S]*\})\s*$/);
    if (jm && jm.index > 0) {
      blob = jm[1];
      raw = raw.slice(0, jm.index);
    }
    const jobInText = e.job && raw.includes(String(e.job)),
      meta = chips({ ...e, job: jobInText ? undefined : e.job });
    return `<article class="${inline ? "core-inline" : "core-event"} core-ev ${e.critical ? "critical" : ""}" style="--event-color:var(--c-${esc(e.color)})" data-event-id="${esc(e.id)}" data-key="core-event-${esc(e.id)}"><time class="core-time">${time(e.ts)}</time><div class="core-ev-main"><span class="core-event-type">${esc(e.icon)} ${esc(e.label)}</span> <span class="core-event-text" title="${esc(raw.length > 90 ? raw : "")}">${text(raw)}</span> ${meta}${e.raw || blob ? `<details class="core-evidence"><summary title="Raw evidence">Evidence</summary><pre>${esc([blob, e.raw].filter(Boolean).join("\n"))}</pre></details>` : ""}</div></article>`;
  }
  function grouped(events) {
    const groups = [];
    for (const e of events) {
      const key = [e.kind, e.machine, e.line, Math.floor(e.ts / 60)].join("|");
      let g = groups[groups.length - 1];
      if (!e.critical && g && g.key === key && !g.critical) g.rows.push(e);
      else groups.push({ key, rows: [e], critical: e.critical });
    }
    state.groupRows = state.groupRows || new Map();
    state.openGroups = state.openGroups || new Set();
    return groups
      .map((g) => {
        if (g.critical || g.rows.length === 1) return event(g.rows[0]);
        const key = g.key + "|" + g.rows[0].id;
        state.groupRows.set(key, g.rows);
        const open = state.openGroups.has(key);
        return `<details class="core-event" data-core-group="${esc(key)}" style="--event-color:var(--c-${esc(g.rows[0].color)})" ${open ? "open" : ""}><summary class="core-ev"><time class="core-time">${time(g.rows[0].ts)}</time><div class="core-ev-main"><span class="core-event-type">${esc(g.rows[0].icon)} ${esc(g.rows[0].label)} ×${g.rows.length}</span> <span class="core-event-text">${(() => { const jobs = [...new Set(g.rows.map((e) => e.job).filter(Boolean))], head = esc(g.rows[0].machine || g.rows[0].line || "All"); return jobs.length ? head + " · " + esc(jobs.slice(0, 2).join(", ")) + (jobs.length > 2 ? " + " + (jobs.length - 2) + " more" : "") : head + " · " + esc(String(g.rows[0].text || "").replace(/\s*·?\s*\{[\s\S]*\}\s*$/, "").slice(0, 60)); })()}</span><small class="core-ev-more">Expand</small></div></summary><div data-core-group-body>${open ? g.rows.map((e) => event(e, true)).join("") : ""}</div></details>`;
      })
      .join("");
  }
  document.addEventListener(
    "toggle",
    (e) => {
      const node = e.target;
      if (!node.matches?.("details[data-core-group]")) return;
      state.openGroups = state.openGroups || new Set();
      node.open
        ? state.openGroups.add(node.dataset.coreGroup)
        : state.openGroups.delete(node.dataset.coreGroup);
      setHTML(
        node.querySelector("[data-core-group-body]"),
        node.open
          ? (state.groupRows?.get(node.dataset.coreGroup) || [])
              .map((e) => event(e))
              .join("")
          : "",
      );
    },
    true,
  );
  // Stable keyed reconciliation. Templates are detached; live panels are never replaced wholesale.
  function nodeKey(n) {
    if (n.nodeType !== 1) return null;
    for (const a of [
      "id",
      "data-event-id",
      "data-core-group",
      "data-message-id",
      "data-job",
      "data-core-thread",
      "data-resource-machine",
    ])
      if (n.hasAttribute(a)) return a + ":" + n.getAttribute(a);
    return null;
  }
  function sameNode(a, b) {
    return (
      a &&
      a.nodeType === b.nodeType &&
      (a.nodeType !== 1 || a.tagName === b.tagName)
    );
  }
  function patchNode(old, fresh) {
    if (old.nodeType === 3) {
      if (old.nodeValue !== fresh.nodeValue) old.nodeValue = fresh.nodeValue;
      return;
    }
    if (old.nodeType !== 1) return;
    for (const a of [...old.attributes]) {
      if (a.name === "open" && old.tagName === "DETAILS") continue;
      if (!fresh.hasAttribute(a.name)) old.removeAttribute(a.name);
    }
    for (const a of [...fresh.attributes]) {
      if (a.name === "open" && old.tagName === "DETAILS") continue;
      if (old.getAttribute(a.name) !== a.value)
        old.setAttribute(a.name, a.value);
    }
    patchChildren(old, fresh);
  }
  let nextListMutationAt = 0;
  function limitedList(parent) {
    return (
      ["core-journal-feed", "core-priority"].includes(parent.id) &&
      parent.__coreFirstPaint &&
      performance.now() > (state.userActionUntil || 0)
    );
  }
  function listMutation(parent) {
    if (!limitedList(parent)) return true;
    const now = performance.now();
    if (now < nextListMutationAt) return false;
    nextListMutationAt = now + 300;
    return true;
  }
  function patchChildren(parent, fresh) {
    const limited = limitedList(parent),
      desiredKeys = new Set([...fresh.childNodes].map(nodeKey).filter(Boolean));
    for (const child of [...parent.childNodes]) {
      const key = nodeKey(child);
      if (
        (key && !desiredKeys.has(key)) ||
        (!key &&
          child.nodeType === 1 &&
          child.classList.contains("core-empty") &&
          desiredKeys.size)
      ) {
        if (!listMutation(parent)) return false;
        child.remove();
      }
    }
    const old = [...parent.childNodes],
      keys = new Map(old.map((n) => [nodeKey(n), n]).filter(([k]) => k)),
      used = new Set();
    let pos = 0;
    for (const desired of [...fresh.childNodes]) {
      const key = nodeKey(desired);
      let node = key ? keys.get(key) : null;
      if (node && (!sameNode(node, desired) || used.has(node))) node = null;
      if (!node) {
        const candidate = parent.childNodes[pos];
        if (
          candidate &&
          !used.has(candidate) &&
          !nodeKey(candidate) &&
          !key &&
          sameNode(candidate, desired)
        )
          node = candidate;
      }
      if (node) {
        used.add(node);
        if (parent.childNodes[pos] !== node) {
          if (!listMutation(parent)) return false;
          parent.insertBefore(node, parent.childNodes[pos] || null);
        }
        patchNode(node, desired);
      } else {
        if (!listMutation(parent)) return false;
        node = desired.cloneNode(true);
        parent.insertBefore(node, parent.childNodes[pos] || null);
        used.add(node);
      }
      pos++;
    }
    for (const node of old)
      if (!used.has(node) && node.parentNode === parent) {
        if (!listMutation(parent)) return false;
        node.remove();
      }
    return true;
  }
  function setHTML(el, html) {
    if (!el || (el.__coreHTML === html && !el.__corePending)) return;
    const journal = el.id === "core-journal-feed",
      follow = state.follow,
      top = el.scrollTop,
      rect = journal ? el.getBoundingClientRect() : null,
      anchor = journal
        ? [...el.children].find(
            (n) => n.getBoundingClientRect().bottom > rect.top,
          )
        : null,
      anchorY = anchor?.getBoundingClientRect().top;
    el.__corePending = html;
    const template = document.createElement("template");
    template.innerHTML = html;
    if (patchChildren(el, template.content)) {
      el.__coreHTML = html;
      el.__corePending = null;
      el.__coreFirstPaint =
        el.__coreFirstPaint ||
        !!template.content.querySelector(
          "[data-event-id],[data-core-group],[data-job]",
        );
    } else el.__coreHTML = null;
    if (journal) {
      state.ignoreScrollUntil = performance.now() + 100;
      if (follow) el.scrollTop = el.scrollHeight;
      else if (anchor?.parentNode === el)
        el.scrollTop = top + anchor.getBoundingClientRect().top - anchorY;
    }
  }

  setInterval(() => {
    if (document.hidden || !coreVisible()) return;
    for (const id of ["core-journal-feed", "core-priority"]) {
      const n = $(id);
      if (n?.__corePending) setHTML(n, n.__corePending);
    }
    const n = $("core-incremental-status");
    if (n) {
      const pending = ["core-journal-feed", "core-priority"].some(
        (id) => $(id)?.__corePending,
      );
      if (n.textContent !== (pending ? "Syncing..." : ""))
        n.textContent = pending ? "Syncing..." : "";
    }
  }, 310);

  function sorted() {
    return [...state.events.values()].sort(
      (a, b) => a.ts - b.ts || a.seq - b.seq,
    );
  }
  function renderJournal() {
    const feed = $("core-journal-feed");
    if (!feed || (!state.events.size && feed.__coreFirstPaint)) return;
    const near = state.follow,
      scroll = feed.scrollTop;
    setHTML(
      feed,
      grouped(
        sorted()
          .filter((e) => filter(e))
          .slice(-(state.journalLimit || 300)),
      ) || '<div class="core-empty">No matching events today</div>',
    );
    if (near) feed.scrollTop = feed.scrollHeight;
    else feed.scrollTop = scroll;
    const btn = $("core-new-events");
    const hidden = state.follow || !state.newCount;
    if (btn.hidden !== hidden) btn.hidden = hidden;
    const title = `${state.newCount} new events ↓`;
    if (btn.textContent !== title) btn.textContent = title;
    renderSide();
  }
  function renderSide() {
    const feed = $("core-side-feed");
    if (!feed || $("alerts-drawer")?.hidden || $("core-side-journal")?.hidden)
      return;
    const near = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 50;
    const rows = sorted()
      .filter((e) => filter(e, true))
      .slice(-180);
    setHTML(
      feed,
      state.raw
        ? `<pre>${esc(rows.map((e) => e.raw || e.text).join("\n"))}</pre>`
        : grouped(rows) || '<div class="core-empty">No events</div>',
    );
    if (near) feed.scrollTop = feed.scrollHeight;
  }
  function threadButtons() {
    const entries = [
      { thread: "all", last: { body: "All threads across user, scheduler agent, and line leads" } },
      ...state.threads,
    ];
    setHTML(
      $("core-threads-list"),
      entries
        .map(
          (t) =>
            `<button class="core-thread ${state.participant === t.thread ? "core-selected" : ""}" data-core-thread="${esc(t.thread)}" aria-pressed="${state.participant === t.thread}"><span>${t.thread === "all" ? "All Participants" : esc(labels[t.thread] || t.thread)} <span class="core-unread">${t.thread === "system" ? noticeRows().filter((n) => !n.handled).length || "" : t.unread || ""}</span></span><small>${esc(previewText(t.last?.body) || "No messages")}</small></button>`,
        )
        .join(""),
    );
    setHTML(
      $("core-participants"),
      entries
        .map(
          (t) =>
            `<button data-core-thread="${esc(t.thread)}" aria-pressed="${state.participant === t.thread}">${t.thread === "all" ? "All" : esc(labels[t.thread] || t.thread)}</button>`,
        )
        .join(""),
    );
  }
  function deadlineLabel(value) {
    if (!value) return "No deadline";
    let at = Number(value);
    if (!Number.isFinite(at)) at = Date.parse(value) / 1000;
    else if (at > 1e12) at /= 1000;
    if (!Number.isFinite(at)) return "Deadline unavailable";
    const seconds = at - Date.now() / 1000;
    return (
      '<span class="' +
      (seconds < 0 ? "core-rank-down" : "core-deadline") +
      '">Due T' +
      (seconds < 0 ? "+" : "−") +
      Math.ceil(Math.abs(seconds) / 60) +
      "m</span>"
    );
  }
  function renderAttention(rows) {
    const pending = rows.filter((a) => !a.handled),
      handled = rows.filter((a) => a.handled),
      render = (a) =>
        `<details class="core-attention" data-key="attention-${esc(a.kind + "|" + a.name)}"><summary><span class="core-chip core-line" data-line="${esc(a.line || "")}">${esc(a.line || "Other")}</span> <span class="core-job">${esc(a.name)}</span><br><b>${esc(a.status || "Action needed")}</b> · ${esc(a.reason)}</summary><pre>${esc(JSON.stringify(a.evidence || {}, null, 2))}</pre></details>`;
    setHTML(
      $("core-attention"),
      pending.map(render).join("") ||
        '<p class="core-empty">No scheduler issues requiring manual attention</p>',
    );
    setHTML(
      $("core-handled"),
      "<summary>Handled (" +
        handled.length +
        ")</summary>" +
        handled.map(render).join(""),
    );
    const h = $("core-attention-title"),
      title = "Needs Attention · " + pending.length;
    if (h && h.textContent !== title) h.textContent = title;
  }
  function renderExtraSidebar(d) {
    setHTML(
      $("core-next-plan"),
      "<summary>Upcoming Schedule</summary><div>" +
        ((d.next_plan || [])
          .map(
            (j) =>
              `<p class="core-plan-line"><b class="core-job">${esc(j.name)}</b><br>${esc(j.target_machine || "Unassigned")}${j.target_gpu != null ? " GPU" + esc(j.target_gpu) : ""} · ${j.est_start ? time(j.est_start) : "Start ETA pending"}${j.est_dur_s ? " · ~" + Math.ceil(j.est_dur_s / 60) + "m" : ""}</p>`,
          )
          .join("") || "<p>No scheduled items</p>") +
        "</div>",
    );
    const source = String(d.brief || "No daily brief yet"),
      parts = [...source.matchAll(/\*\*(.+?)\*\*:\s*([\s\S]*?)(?=\n\s*\*\*|$)/g)],
      html = parts.length
        ? "<dl>" +
          parts
            .map(
              ([, k, v]) =>
                "<dt>" +
                esc(k) +
                "</dt><dd>" +
                esc(v.trim()).replace(/;\s*/g, "<br>") +
                "</dd>",
            )
            .join("") +
          "</dl>"
        : "<p>" + esc(source).replace(/\n/g, "<br>") + "</p>";
    setHTML($("core-today-brief"), "<summary>Daily Brief</summary>" + html);
  }
  function pruneLegacyCore(root) {
    for (const node of [...root.children])
      if (node.id !== "core-page") node.remove();
  }

  const statusCounts = new Map();
  function stableStatusCount(key, value) {
    return value ?? "—";
    /* design21: live discrete counts */ if (value == null) return "—";
    const now = Date.now(),
      old = statusCounts.get(key);
    if (!old) {
      statusCounts.set(key, { shown: value, candidate: value, since: now });
      return value;
    }
    if (old.shown === value) {
      old.candidate = value;
      old.since = now;
      return value;
    }
    if (old.candidate !== value) {
      old.candidate = value;
      old.since = now;
    }
    if (now - old.since >= 15000) old.shown = value;
    return old.shown;
  }
  function renderStatus19(d) {
    if (!d) return;
    const st = d.status || {},
      wallet = state.model || {},
      needs = state.escalations
        ? state.escalations.filter(
            (n) =>
              n.needs_user_decision &&
              !["resolved", "false_alarm"].includes(n.state),
          )
        : d.needs_user || [],
      fresh = st.ts && Date.now() / 1000 - st.ts < 120;
    setHTML(
      $("core-kpi-line"),
      `<span>Scheduler <b class="${fresh ? "core-status-good" : "core-status-warn"}">${fresh ? "Healthy" : "Updating"}</b></span><span>Queued <b>${stableStatusCount("pending", st.pending)}</b> (runnable ${stableStatusCount("runnable", st.runnable)})</span><span>Running <b>${stableStatusCount("running", st.running)}</b></span><span>On-call Agent <b class="core-money">$${Number(wallet.monthly_usd || 0).toFixed(2)} / $${Number(wallet.monthly_limit || 10).toFixed(0)}</b></span><span>Needs You <b class="${needs.length ? "core-status-warn" : ""}">${stableStatusCount("needs-user", needs.length)}</b></span>`,
    );
  }
  function persistCoreFilters() {
    const filters = {
      query: state.query,
      line: state.line,
      machine: state.machine,
      critical: state.critical,
      audit: state.audit,
      types: [...state.types],
      sidebar: state.sidebar,
      actions: $("core-actions-only")?.checked,
      resolved: $("core-show-resolved")?.checked,
    };
    localStorage.dash_core_filters = JSON.stringify(filters);
    window.__dashboardNavigation?.update({ cf: JSON.stringify(filters) });
  }
  function restoreCoreFilters() {
    let f = {};
    try {
      const nav = window.__dashboardNavigation;
      f = JSON.parse(
        nav?.boot.get("cf") || localStorage.dash_core_filters || "{}",
      );
    } catch {}
    Object.assign(state, {
      query: f.query || "",
      line: f.line || "",
      machine: f.machine || "",
      critical: !!f.critical,
      audit: !!f.audit,
    });
    state.types = new Set(f.types || []);
    for (const [id, v] of [
      ["core-critical", f.critical],
      ["core-audit", f.audit],
      ["core-actions-only", f.actions],
      ["core-show-resolved", f.resolved],
    ])
      if ($(id)) $(id).checked = !!v;
    if ($("core-search")) $("core-search").value = f.query || "";
    for (const [id, k] of [
      ["core-line-filter", "line"],
      ["core-machine-filter", "machine"],
    ])
      if ($(id)) $(id).value = f[k] || "";
    showCoreSidebar(f.sidebar || localStorage.dash_core_sidebar || "priority");
  }
  function showCoreSidebar(tab) {
    state.sidebar = tab;
    localStorage.dash_core_sidebar = tab;
    for (const b of document.querySelectorAll("[data-core-sidebar]"))
      b.setAttribute("aria-selected", String(b.dataset.coreSidebar === tab));
    $("core-priority-pane").hidden = tab !== "priority";
    $("core-resources-pane").hidden = tab !== "resources";
  }
  function pinnedBrief() {
    return state.thread === "system" && state.data?.brief
      ? `<article class="core-message core-pinned" data-key="system-daily-brief"><header>System · Daily Brief</header><div class="core-body">${esc(state.data.brief).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")}</div></article>`
      : "";
  }
  function noticeRows() {
    return state.escalations
      ? state.escalations.map((n) => ({
          ...n,
          notice_id: n.id,
          reason: n.text,
          handled: ["resolved", "false_alarm"].includes(n.state),
          status: {
            delivered: "Delivered",
            replied: "Replied",
            resolved: "Resolved",
            false_alarm: "False alarm",
          }[n.state],
          evidence: n.resolution_evidence,
        }))
      : state.data?.notices || [];
  }
  async function loadEscalations() {
    try {
      const d = await get("/api/core/escalations?state=all");
      state.escalations = d.escalations;
      renderStatus19(state.data);
      renderMessages();
    } catch (e) {
      state.lifecyclePartial = true;
    }
  }
  function sourceNotice(m) {
    if (!state.noticeById || state.noticeCacheSource !== state.escalations) {
      state.noticeCacheSource = state.escalations;
      state.noticeById = new Map();
      state.noticeByBody = new Map();
      for (const n of noticeRows()) {
        state.noticeById.set(n.notice_id, n);
        state.noticeByBody.set(n.reason, n);
      }
    }
    const source = (m.source || "")
      .split("/")
      .at(-1)
      ?.replace(/\.json$/, "");
    return (
      state.noticeById.get(m.reply_to) ||
      state.noticeById.get(source) ||
      state.noticeByBody.get(m.body)
    );
  }
  function noticeStatus(n) {
    return n.status === "False alarm"
      ? "False alarm"
      : n.handled
        ? "Resolved"
        : n.status || "Delivered";
  }
  function noticeCards() {
    const show = $("core-show-resolved")?.checked;
    return noticeRows()
      .filter((n) => state.thread === "all" || n.line === state.thread)
      .filter((n) => show || !["Resolved", "False alarm"].includes(noticeStatus(n)))
      .map(
        (n) =>
          `<article class="core-message core-notice" data-key="notice-${esc(n.notice_id)}"><header><span><b class="core-who" data-who="agent">On-call Agent</b> → <b class="core-who" data-who="${esc(n.line)}">${esc(labels[n.line] || n.line)}</b></span><span class="core-notice-status">${noticeStatus(n)}</span></header><div class="core-body">${esc(n.reason)}</div><details><summary>Notice & resolution evidence</summary><pre>${esc(JSON.stringify(n.evidence || {}, null, 2))}</pre></details></article>`,
      )
      .join("");
  }
  function resolvedNoticeMessage(m) {
    const show = $("core-show-resolved")?.checked;
    if (show) return false;
    const n = sourceNotice(m);
    return n && ["Resolved", "False alarm"].includes(noticeStatus(n));
  }

  function renderSidebar() {
    const d = state.data;
    if (!d) return;
    const pt = Date.now();
    state.perfSamples = (state.perfSamples || []).filter(
      (p) => p.ts > pt - 30000,
    );
    state.perfSamples.push({ ts: pt, ms: d.poll_ms });
    if (!state.perfAt || pt - state.perfAt >= 5000) {
      state.perfAt = pt;
      state.perfMs =
        state.perfSamples.reduce((n, p) => n + p.ms, 0) /
        state.perfSamples.length;
    }
    renderStatus19(d);
    const priority = $("core-priority");
    setHTML(
      priority,
      ((d.queue||[]).some(q=>q.runnable)?'':'<div class="core-empty">No runnable jobs right now; latest block reason: '+esc((d.queue||[]).find(q=>q.reason_human||q.reason)?.reason_human||(d.queue||[]).find(q=>q.reason_human||q.reason)?.reason||((d.queue||[]).length?'Waiting for scheduler reason':'No queued jobs'))+'</div>')+(d.queue||[])
        .map(
          (q) =>
            `<details class="core-priority" data-job="${esc(q.name)}" data-key="priority-${esc(q.name)}"><summary><span class="core-rank">${q.rank}</span><span class="core-job" title="${esc(q.name)}">${esc(q.name)}<span class="core-wait-reason">${q.runnable?"Runnable now · ":q.waiting_dependency?"Waiting dep · ":""}${esc(q.reason_human || q.reason || (q.dependencies?.length ? "Waiting dep " + q.dependencies.join(", ") : "Waiting resource"))}</span></span><span class="core-rank-delta ${q.delta < 0 ? "core-rank-down" : ""}">${q.delta > 0 ? "↑" + q.delta : q.delta < 0 ? "↓" + Math.abs(q.delta) : ""}</span></summary><div class="core-rank-basis">${q.share_known === false ? "" : q.share_eligible ? "Within base share" : "Over base share"}${q.deadline ? " · " + deadlineLabel(q.deadline) : ""} · waited ${Math.round((q.wait_s || 0) / 60)}m</div><details><summary>Full wait reasons</summary><pre>${esc(JSON.stringify(q.reasons || [], null, 2))}</pre></details></details>`,
        )
        .join("") || '<div class="core-empty">No waiting jobs</div>',
    );
    const now = Date.now() / 1000;
    const curveMinute = Math.floor(now / 60);
    if (state.curveMinute !== curveMinute) {
      state.curveMinute = curveMinute;
      const points = d.resources.filter((p) => p.ts >= now - 7200),
        machines = [...new Set(points.flatMap((p) => Object.keys(p.machines)))];
      setHTML(
        $("core-resource-curves"),
        machines
          .map((machine) => {
            const rows = points.filter((p) => p.machines[machine]?.known);
            const maxG = Math.max(
                1,
                ...rows.map((p) => p.machines[machine].gib),
              ),
              maxC = Math.max(1, ...rows.map((p) => p.machines[machine].cards));
            const xy = (p, k, max) =>
              `${Math.max(0, Math.min(260, ((p.ts - (now - 7200)) / 7200) * 260)).toFixed(1)},${(41 - (p.machines[machine][k] / max) * 36).toFixed(1)}`;
            const last = rows.at(-1)?.machines[machine];
            const markers = sorted().filter(
              (e) =>
                e.kind === "resource" &&
                e.machine === machine &&
                e.ts > now - 7200,
            );
            return `<div class="core-spark-row" data-resource-machine="${esc(machine)}"><header><b>${esc(machine)}</b><span>${last ? `${last.cards} GPUs · ${last.gib.toFixed(1)} GiB` : "No telemetry"}</span></header><svg class="core-spark" viewBox="0 0 260 46" role="img" aria-label="${esc(machine)} 2h available GPUs and VRAM"><title>Green: available GPUs; Blue: available VRAM; ${rows.length} samples over ${rows.length ? Math.round((now - rows[0].ts) / 60) : 0} min (retained up to 2h)</title><polyline class="cards" fill="none" stroke-width="1.7" points="${rows.map((p) => xy(p, "cards", maxC)).join(" ")}"/><polyline class="gib" fill="none" stroke-width="1.3" points="${rows.map((p) => xy(p, "gib", maxG)).join(" ")}"/>${markers
              .map((e) => {
                const x = ((e.ts - (now - 7200)) / 7200) * 260;
                return `<line x1="${x}" x2="${x}" y1="2" y2="44"><title>${esc(e.text)}</title></line>`;
              })
              .join("")}</svg></div>`;
          })
          .join(""),
      );
    }
    renderStatus19(d);
  }
  function coreVisible() {
    return $("v8-core")?.getClientRects().length > 0;
  }
  async function poll() {
    if (
      state.polling ||
      document.hidden ||
      (!coreVisible() && $("alerts-drawer")?.hidden)
    )
      return;
    state.polling = true;
    try {
      let more = true,
        pages = 0;
      while (
        more &&
        pages++ < 2 &&
        !document.hidden &&
        (coreVisible() || !$("alerts-drawer")?.hidden)
      ) {
        const d = await get(
          "/api/core/events?after=" +
            state.cursor +
            "&audit=" +
            (state.audit ? "1" : "0") +
            "&resource_version=" +
            encodeURIComponent(state.data?.resource_version || ""),
        );
        for (const [id, correction] of Object.entries(d.corrections || {})) {
          const previous = state.events.get(id);
          if (!state.audit) state.events.delete(id);
          else if (previous)
            state.events.set(id, {
              ...previous,
              corrected: true,
              correction,
              label: previous.label.includes("(corrected)")
                ? previous.label
                : previous.label + " (corrected)",
              color: "muted",
              critical: false,
            });
        }
        if (state.native !== undefined && state.native !== d.native) {
          state.events.clear();
          state.cursor = 0;
          state.native = d.native;
          continue;
        }
        state.native = d.native;
        let count = 0;
        for (const e of d.events)
          if (!state.events.has(e.id)) {
            state.events.set(e.id, e);
            count++;
          }
        state.cursor = d.cursor;
        more = d.has_more;
        state.data = { ...(state.data || {}), ...d };
        if (!state.follow) state.newCount += count;
        if (state.events.size > 50000) {
          const rows = sorted();
          for (const e of rows.slice(0, rows.length - 40000))
            state.events.delete(e.id);
        }
      }
      if (document.hidden || !coreVisible()) return;
      state.error = "";
      renderSidebar();
      if (state.thread === "journal") renderJournal();
      else {
        renderMessages();
        renderSide();
      }
    } catch (e) {
      state.error = e.message;
      showError(e.message);
    } finally {
      state.polling = false;
    }
  }
  function showError(msg) {
    const el = $("core-chat-error");
    if (el) el.textContent = msg;
    const s = $("core-live-status");
    if (s) s.textContent = msg ? "Connection error · " + msg : "Live";
  }
  async function threads() {
    if (document.hidden || !coreVisible()) return;
    try {
      const d = await get("/api/core/threads");
      state.threads = d.threads;
      state.model = d;
      threadButtons();
      renderStatus19(state.data);
      const m = $("core-model");
      if (m)
        setHTML(
          m,
          `${esc(d.model)} · thinking on · MTD <span class="core-money">$${Number(d.monthly_usd).toFixed(4)} / $${Number(d.monthly_limit).toFixed(2)}</span>`,
        );
    } catch (e) {
      showError(e.message);
    }
  }
  function renderMessages() {
    if (state.thread === "journal") return;
    const feed = $("core-chat-feed-v2");
    if (!feed) return;
    const key = [
      state.participant,
      state.timelineCursor,
      state.messages.size,
      state.messageLimit,
      $("core-actions-only")?.checked,
      $("core-show-resolved")?.checked,
      JSON.stringify((state.escalations || []).map((n) => [n.id, n.state])),
      state.data?.brief,
    ].join("|");
    if (state.chatRenderedKey === key) return;
    state.chatRenderedKey = key;
    let rows = [...state.messages.values()]
      .filter(
        (m) =>
          state.participant === "all" ||
          m.thread === state.participant ||
          m.sender === state.participant ||
          m.recipient === state.participant,
      )
      .filter((m) => !resolvedNoticeMessage(m));
    const latest = new Map();
    for (const m of rows) if (m.operation?.id) latest.set(m.operation.id, m.id);
    rows = rows.filter(
      (m) => !m.operation?.id || latest.get(m.operation.id) === m.id,
    );
    if ($("core-actions-only")?.checked)
      rows = rows.filter((m) => m.tool || m.operation);
    rows.sort((a, b) => a.ts - b.ts || a.seq - b.seq);
    const routine = rows.filter((m) => (m.source_kind || m.kind) === "patrol"),
      normal = rows.filter((m) => (m.source_kind || m.kind) !== "patrol"),
      issues = routine.filter(
        (m) =>
          m.critical || m.severity === "critical" || m.severity === "warning",
      ),
      patrolHtml = routine.length
        ? '<details class="core-patrol-summary" data-key="routine-summary"><summary>Patrols ' +
          routine.length +
          " · " +
          (issues.length ? issues.length + " issues" : "clean") +
          " (expand)</summary>" +
          routine.slice(-80).map(message).join("") +
          "</details>"
        : "",
      html =
        patrolHtml +
        normal
          .slice(-(state.messageLimit || 80))
          .map(message)
          .join("");
    const near = feed.scrollHeight - feed.scrollTop - feed.clientHeight < 70;
    setHTML(
      feed,
      pinnedBrief() +
        html +
        (rows.length
          ? ""
          : '<div class="core-empty">Ask the scheduler agent for status, or use @line-name to preview forwarding.</div>'),
    );
    if (near) feed.scrollTop = feed.scrollHeight;
  }
  const EVT_LABEL = {
      retry_exhausted: "Retry exhausted",
      placed: "Placed",
      failed: "Failed",
      cancelled: "Cancelled",
      preempted: "Preempted",
      done: "Completed",
      idle: "Idle GPU",
      delivery_failed: "Delivery failed",
    },
    ACT_LABEL = {
      escalate: "Escalated",
      retry: "Auto-retry",
      cancel: "Cancel",
      requeue: "Requeue",
      ignore: "Ignore",
      notify: "Notify",
      hold: "Hold",
    };
  function splitJson(body) {
    const s = String(body || ""),
      i = s.indexOf("{");
    if (i < 0) return null;
    let depth = 0,
      j = -1,
      inStr = false,
      esc1 = false;
    for (let k = i; k < s.length; k++) {
      const c = s[k];
      if (inStr) {
        if (esc1) esc1 = false;
        else if (c === "\\") esc1 = true;
        else if (c === '"') inStr = false;
        continue;
      }
      if (c === '"') inStr = true;
      else if (c === "{") depth++;
      else if (c === "}" && !--depth) {
        j = k;
        break;
      }
    }
    if (j < 0) return null;
    try {
      const obj = JSON.parse(s.slice(i, j + 1));
      if (!obj || typeof obj !== "object") return null;
      return { head: s.slice(0, i).trim(), obj, tail: s.slice(j + 1).trim() };
    } catch {
      return null;
    }
  }
  function previewText(body) {
    const p = splitJson(body);
    if (!p) return String(body || "").replace(/\s+/g, " ").slice(0, 90);
    const o = p.obj,
      d = o.decision || {};
    return (
      (p.head.replace(/^\[[^\]]*\]/, "").trim() || o.name || "") +
      (o.event_type ? " · " + (EVT_LABEL[o.event_type] || o.event_type) : "") +
      (d.action ? " → " + (ACT_LABEL[d.action] || d.action) : "")
    );
  }
  function conversationBody(m) {
    const body = String(m.body || ""),
      p = splitJson(body);
    if (p && (p.obj.name || p.obj.event_type || p.obj.decision)) {
      const o = p.obj,
        d = o.decision || {},
        facts = [
          ["Job", o.name],
          ["Event", o.event_type && (EVT_LABEL[o.event_type] || o.event_type)],
          [
            "Action",
            d.action &&
              (ACT_LABEL[d.action] || d.action) + (d.reason ? " (" + d.reason + ")" : ""),
          ],
          ["Line", o.line],
          ["GPU", o.card],
        ].filter((f) => f[1]);
      return (
        (p.head ? '<div class="core-body">' + esc(p.head) + "</div>" : "") +
        '<div class="core-facts">' +
        facts
          .map(([k, v]) => "<span><i>" + k + "</i>" + esc(String(v)) + "</span>")
          .join("") +
        '<details class="core-message-full"><summary>Raw payload</summary><pre>' +
        esc(JSON.stringify(o, null, 2)) +
        "</pre></details>" +
        "</div>" +
        (p.tail ? '<div class="core-body">' + esc(p.tail) + "</div>" : "")
      );
    }
    return conversationBodyPlain(m);
  }
  function conversationBodyPlain(m) {
    const body = String(m.body || ""),
      long = body.length > 1000 || body.split("\n").length > 14;
    if (!long) return '<div class="core-body">' + esc(body) + "</div>";
    const intro = body.split("\n").find((v) => v.trim()) || body.slice(0, 200);
    return (
      '<div class="core-body">' +
      esc(intro.slice(0, 280)) +
      '</div><details class="core-message-full"><summary>Expand full text · ' +
      body.length +
      ' chars</summary><div class="core-body">' +
      esc(body) +
      "</div></details>"
    );
  }
  function message(m) {
    const op = m.operation?.id ? m.operation : null,
      tool =
        m.tool ||
        (op
          ? {
              command: op.action,
              preview: op.preview,
              result: op.result,
              elapsed_s: op.elapsed_s,
            }
          : null),
      notice = sourceNotice(m),
      status = notice ? noticeStatus(notice) : null,
      inbound = m.recipient === "agent" || m.direction === "in",
      recipient = m.recipient || (inbound ? "agent" : m.thread),
      thinking = m.thinking_duration_s,
      wall = m.model_wall_s;
    return `<article class="core-message ${inbound ? "in" : ""} ${tool ? "core-action" : ""}" data-message-id="${esc(m.id)}" data-key="core-message-${esc(m.id)}" data-sender="${esc(m.sender)}"><header><span><b class="core-who" data-who="${esc(m.sender)}">${esc(labels[m.sender] || m.sender)}</b> → <b class="core-who" data-who="${esc(recipient)}">${esc(labels[recipient] || recipient)}</b>${status ? ` <b class="core-notice-status">${status}</b>` : ""}</span><span class="core-head-r">${m.jobs?.[0] ? chips({ job: m.jobs[0] }) : ""}<time>${time(m.ts)}</time></span></header>${conversationBody(m)}${thinking != null || wall != null ? `<details class="core-thinking"><summary>${thinking != null ? "Thinking " + Number(thinking).toFixed(1) + " s" : "Thinking duration N/A"}${wall != null ? " · Wall " + Number(wall).toFixed(1) + " s" : ""}</summary><p>Backend-recorded timings only.</p></details>` : ""}${tool ? `<details class="core-tool"><summary>Action · ${esc(tool.command?.tool || m.source_kind || "tool")} · ${esc(op?.status || m.status)} · ${tool.elapsed_s != null ? Number(tool.elapsed_s).toFixed(1) + " s" : "N/A"}</summary><h4>Command</h4><pre>${esc(JSON.stringify(tool.command, null, 2))}</pre><h4>Preview</h4><pre>${esc(JSON.stringify(tool.preview || "No preview", null, 2))}</pre><h4>Result</h4><pre>${esc(JSON.stringify(tool.result || op?.error || "Not executed", null, 2))}</pre></details>` : ""}${op?.status === "pending" ? `<div class="core-confirm"><button data-core-confirm="${esc(op.id)}" data-decision="confirm" ${op.sender !== "user" ? 'disabled title="Only original sender can confirm"' : ""}>Confirm</button><button data-core-confirm="${esc(op.id)}" data-decision="cancel" ${op.sender !== "user" ? "disabled" : ""}>Cancel</button></div>` : ""}</article>`;
  }
  async function loadMessages() {
    if (state.loadingMessages || state.thread === "journal") return;
    state.loadingMessages = true;
    try {
      let more = true;
      // Initial load fetches the latest 600 timeline messages; older entries load on demand.
      if (!state.timelineCursor && coreVisible()) {
        try {
          const d = await get("/api/core/timeline?tail=600");
          for (const m of d.messages) state.messages.set(m.id, m);
          state.timelineCursor = d.cursor;
          state.timelineOldest = d.oldest;
          state.timelineHasOlder = d.has_older;
          state.timelinePartial = false;
          renderMessages();
        } catch (err) {}
      }
      while (more && !document.hidden && coreVisible()) {
        let d;
        try {
          d = await get(
            "/api/core/timeline?after=" +
              (state.timelineCursor || 0) +
              "&limit=500",
          );
          state.timelinePartial = false;
        } catch (err) {
          state.timelinePartial = true;
          for (const t of state.threads) {
            const page = await get(
              "/api/core/messages?thread=" +
                encodeURIComponent(t.thread) +
                "&after=" +
                Math.max(0, (t.last?.seq || 0) - 160) +
                "&limit=500",
            );
            for (const m of page.messages) state.messages.set(m.id, m);
          }
          break;
        }
        for (const m of d.messages) {
          const old = state.messages.get(m.id);
          state.messages.set(m.id, {
            ...old,
            ...m,
            operation: m.operation || old?.operation,
          });
        }
        state.timelineCursor = d.cursor;
        more = d.messages.length === 500;
        if (!more) break;
      }
      const pages = await Promise.all(
        state.threads
          .filter((t) => t.thread !== "system" && !document.hidden && coreVisible())
          .map((t) =>
            get(
              "/api/core/messages?thread=" +
                encodeURIComponent(t.thread) +
                "&after=" +
                Math.max(0, (t.last?.seq || 0) - 160) +
                "&limit=500",
            ).catch(() => ({ messages: [] })),
          ),
      );
      for (const d of pages) {
        for (const m of d.messages) {
          const old = state.messages.get(m.id);
          if (old)
            state.messages.set(m.id, {
              ...old,
              operation: m.operation,
              source: m.source,
              kind: m.kind,
            });
        }
      }
      const marker = $("core-timeline-coverage");
      if (marker)
        marker.textContent = state.timelinePartial
          ? "Partial · merged from history"
          : "Unified timeline";
      renderMessages();
    } finally {
      state.loadingMessages = false;
      if (state.streamPending) {
        state.streamPending = false;
        openStream();
      }
    }
  }
  function openStream() {
    if (state.loadingMessages) {
      state.streamPending = true;
      return;
    }
    state.stream?.close();
    state.stream = null;
    if (state.thread === "journal" || document.hidden || !coreVisible()) return;
    const es = new EventSource(
      "/api/core/stream?thread=timeline&after=" + (state.timelineCursor || 0),
    );
    state.stream = es;
    const receive = (e) => {
      try {
        const m = JSON.parse(e.data),
          old = state.messages.get(m.id);
        state.messages.set(m.id, { ...old, ...m });
        state.timelineCursor = Math.max(
          state.timelineCursor || 0,
          Number(e.lastEventId) || m.seq || 0,
        );
        if (!state.streamRenderTimer)
          state.streamRenderTimer = setTimeout(() => {
            state.streamRenderTimer = 0;
            renderMessages();
            showError("");
            if (state.pendingToolLoad) {
              state.pendingToolLoad = false;
              loadMessages().catch((e) => showError(e.message));
            }
          }, 150);
        if (m.tool) state.pendingToolLoad = true;
      } catch (err) {
        showError(err.message);
      }
    };
    es.addEventListener("timeline", receive);
    es.addEventListener("escalation", () => loadEscalations());
    es.onopen = () => {
      steadyCoreStatus("Live");
      loadMessages().catch((e) => showError(e.message));
    };
    es.onerror = () => steadyCoreStatus("Reconnecting · resuming cursor");
  }
  function steadyCoreStatus(value) {
    const n = $("core-live-status");
    if (n && n.textContent !== value) n.textContent = value;
  }
  function mainMode(mode) {
    state.mode = mode;
    localStorage.dash_core_mode = mode;
    select(mode === "journal" ? "journal" : state.participant || "all");
  }

  async function select(thread) {
    state.stream?.close();
    state.stream = null;
    const journal = thread === "journal";
    if (!journal) state.participant = thread;
    state.thread = thread;
    state.mode = journal ? "journal" : "conversation";
    localStorage.dash_core_mode = state.mode;
    window.__dashboardNavigation?.update({
      thread: state.participant,
      view: state.mode,
    });
    threadButtons();
    for (const b of $("core-page").querySelectorAll("[data-core-mode]"))
      b.setAttribute(
        "aria-selected",
        String(b.dataset.coreMode === state.mode),
      );
    $("core-view-title").textContent = journal
      ? "All Scheduler Logs"
      : state.participant === "all"
        ? "All Threads"
        : labels[state.participant] || state.participant;
    $("core-journal-filters").hidden = !journal;
    $("core-journal-feed").hidden = !journal;
    $("core-new-events").hidden = true;
    $("core-chat-feed-v2").hidden = journal;
    $("core-composer").hidden = journal;
    $("core-chat-view-options").hidden = journal;
    $("core-chat-line").hidden = true;
    if (journal) {
      renderJournal();
      return;
    }
    if (!coreVisible()) return;
    try {
      await loadMessages();
      renderMessages();
      openStream();
      loadEscalations();
    } catch (e) {
      showError(e.message);
    }
  }
  async function send() {
    const input = $("core-chat-input-v2"),
      button = $("core-send"),
      value = input.value.trim();
    if (!value || state.thread === "journal") return;
    const match = value.match(/^@([A-Za-z][A-Za-z0-9-]*)\s+([\s\S]+)$/),
      body = { thread: "user", text: value };
    if (value.startsWith("@") && !match) {
      showError("Use @<line> <message> to forward");
      return;
    }
    if (match) {
      if (
        !state.threads.some(
          (t) =>
            t.thread === match[1] && !["user", "system"].includes(t.thread),
        )
      ) {
        showError("Unknown forwarding target: " + match[1]);
        return;
      }
      body.action = { tool: "forward", line: match[1], text: match[2] };
    }
    button.disabled = true;
    try {
      await post("/api/core/send", body);
      input.value = "";
      showError("");
      await loadMessages();
      threads();
    } catch (e) {
      showError(e.message);
    } finally {
      button.disabled = false;
    }
  }
  function installSide() {
    const drawer = $("alerts-drawer");
    if (!drawer) return;
    const body = drawer.querySelector(".body");
    if (!body) return;
    body.id = "core-alert-body";
    let old = $("side-scheduler-pane");
    if (old) old.hidden = true;
    $("core-side-tabs")?.remove();
    drawer.querySelector(".sidepanel-tabs")?.remove();
    const tabs = document.createElement("div");
    tabs.id = "core-side-tabs";
    tabs.innerHTML =
      '<button class="btn" data-core-side="alerts" aria-pressed="true">Alerts</button><button class="btn" data-core-side="scheduler" aria-pressed="false">Scheduler</button><button class="btn" data-core-side="metrics" aria-pressed="false">Metrics</button>';
    const header = drawer.querySelector("header"),
      close = $("alerts-close");
    header.replaceChildren(tabs, close);
    close.textContent = "×";
    close.setAttribute("aria-label", "Close drawer");
    const pane = document.createElement("div");
    pane.id = "core-side-journal";
    pane.hidden = true;
    pane.innerHTML =
      '<div class="core-filters">' +
      ["All", "Placed", "Failed", "Operator"]
        .map(
          (t) =>
            `<button data-core-side-filter="${t}" aria-pressed="${t === "All"}">${t}</button>`,
        )
        .join("") +
      '<label><input id="core-side-raw" type="checkbox">Raw logs</label></div><div class="core-feed" id="core-side-feed"></div>';
    drawer.append(pane);
    // Third drawer tab: scheduler metrics.
    $("core-side-metrics")?.remove();
    const metricsPane = document.createElement("div");
    metricsPane.id = "core-side-metrics";
    metricsPane.className = "sm-pane";
    metricsPane.hidden = true;
    drawer.append(metricsPane);
    window.__schedMetrics?.mountJump?.(drawer);
    drawer.setAttribute("aria-label", "Alerts, scheduler logs, and metrics");
    tabs.onclick = (e) => {
      const b = e.target.closest("[data-core-side]");
      if (!b) return;
      const which = b.dataset.coreSide;
      body.hidden = which !== "alerts";
      pane.hidden = which !== "scheduler";
      metricsPane.hidden = which !== "metrics";
      localStorage.dash_side_tab = which;
      for (const el of tabs.querySelectorAll("button"))
        el.setAttribute("aria-pressed", String(el === b));
      if (which === "metrics") window.__schedMetrics?.show?.(metricsPane);
      else window.__schedMetrics?.hide?.();
      renderSide();
      window.__schedMetrics?.updateJump?.();
    };
    if (localStorage.dash_side_tab && localStorage.dash_side_tab !== "alerts")
      setTimeout(() => tabs.querySelector(`[data-core-side="${localStorage.dash_side_tab}"]`)?.click(), 0);
    pane.onclick = (e) => {
      const b = e.target.closest("[data-core-side-filter]");
      if (b) {
        state.sideFilter = b.dataset.coreSideFilter;
        for (const el of pane.querySelectorAll("[data-core-side-filter]"))
          el.setAttribute("aria-pressed", String(el === b));
        renderSide();
      }
    };
    $("core-side-raw").onchange = (e) => {
      state.raw = e.target.checked;
      renderSide();
    };
    const blocked = (t) =>
      t?.closest?.(
        ".tltrack,.tlaxis,.scroll-x,[data-core-horizontal],.core-threads,canvas,[role=grid]",
      );
    let sum = 0,
      last = 0;
    document.addEventListener(
      "wheel",
      (e) => {
        if (
          e.ctrlKey ||
          blocked(e.target) ||
          Math.abs(e.deltaX) <= Math.abs(e.deltaY)
        )
          return;
        const now = performance.now();
        if (now - last > 300) sum = 0;
        last = now;
        sum += e.deltaX;
        if (sum > 120) {
          $("alerts-open")?.click();
          sum = 0;
        } else if (sum < -120) {
          $("alerts-close")?.click();
          sum = 0;
        }
      },
      { passive: true },
    );
    let touch = null;
    document.addEventListener(
      "touchstart",
      (e) => {
        const t = e.touches[0];
        touch =
          e.touches.length === 1 &&
          t.clientX > innerWidth - 35 &&
          !blocked(e.target)
            ? { x: t.clientX, y: t.clientY }
            : null;
      },
      { passive: true },
    );
    document.addEventListener(
      "touchend",
      (e) => {
        if (!touch) return;
        const t = e.changedTouches[0];
        if (touch.x - t.clientX > 80 && Math.abs(touch.y - t.clientY) < 60)
          $("alerts-open")?.click();
        touch = null;
      },
      { passive: true },
    );
  }
  async function showJob(name) {
    let dialog = $("core-job-dialog");
    if (!dialog) {
      dialog = document.createElement("dialog");
      dialog.id = "core-job-dialog";
      dialog.className = "core-job-dialog";
      document.body.append(dialog);
    }
    dialog.innerHTML =
      '<button class="btn" data-core-dialog-close>Close</button><h3>' +
      esc(name) +
      "</h3><p>Loading scheduler diagnostics...</p>";
    dialog.showModal();
    dialog.querySelector("button").onclick = () => dialog.close();
    try {
      const { job } = await get(
        "/api/core/job?name=" + encodeURIComponent(name),
      );
      const body = document.createElement("pre");
      body.textContent = JSON.stringify(job, null, 2);
      dialog.querySelector("p").replaceWith(body);
    } catch (e) {
      dialog.querySelector("p").textContent = e.message;
    }
  }
  function mount() {
    const root = $("v8-core");
    if (!root) return;
    for (const el of [...root.children]) el.hidden = true;
    const page = document.createElement("div");
    page.id = "core-page";
    page.innerHTML = `<div class="core-status" id="core-kpi-line">Loading scheduler log...</div><div class="core-layout"><nav class="core-threads core-box" aria-label="Scheduler logs and threads"><h3>Participants</h3><div id="core-threads-list"></div></nav><section class="core-main core-box"><header class="core-head"><div class="core-main-tabs" role="tablist"><button data-core-mode="conversation" aria-selected="true">Threads</button><button data-core-mode="journal" aria-selected="false">Journal</button></div><span id="core-incremental-status" class="core-coverage"></span><strong id="core-view-title">All Scheduler Logs</strong><div id="core-model" class="core-model">Scheduler agent · loading model and monthly budget</div><div class="core-filters" id="core-journal-filters"><label><input id="core-critical" type="checkbox">Critical only</label><label><input id="core-audit" type="checkbox">Audit view</label><select id="core-line-filter" aria-label="Line"><option value="">All lines</option></select><select id="core-machine-filter" aria-label="Host"><option value="">All hosts</option></select><input id="core-search" type="search" placeholder="Search jobs / events" aria-label="Search events"><div class="core-filters" id="core-type-filters"></div><button id="core-load-earlier">Load earlier today</button></div><div id="core-chat-view-options" hidden><div id="core-participants" class="core-participants"></div><button id="core-chat-earlier">Load earlier</button><span id="core-timeline-coverage" class="core-coverage">Syncing</span> <select id="core-chat-line" aria-label="Filter thread line"><option value="">All lines</option>${["user", "nlp", "vision", "systems", "bio", "system"].map((v) => `<option value="${v}">${labels[v] || v}</option>`).join("")}</select> <label><input id="core-actions-only" type="checkbox">Actions only</label> <label><input id="core-show-resolved" type="checkbox">Show resolved / false alarms</label> · <span id="core-live-status" class="core-connection">Live</span></div></header><div id="core-journal-feed" class="core-feed" role="log" aria-label="Scheduler events"></div><button class="core-new" id="core-new-events" hidden></button><div id="core-chat-feed-v2" class="core-feed" role="log" aria-label="Scheduler threads" hidden></div><footer id="core-composer" class="core-composer" hidden><div class="core-input"><textarea id="core-chat-input-v2" maxlength="4000" placeholder="Message scheduler agent; @line-a to preview forward (Enter to send)" aria-label="Message"></textarea><button id="core-send">Send</button></div><div id="core-chat-error" class="core-error" role="status"></div></footer></section><aside class="core-side"><div class="core-side-tabs" role="tablist"><button data-core-sidebar="priority" aria-selected="true">Priority Queue</button><button data-core-sidebar="resources" aria-selected="false">Resources</button></div><section class="core-box core-side-pane" id="core-priority-pane"><h3>Priority Queue · Top 10</h3><small>Share → Deadline → Priority → Wait · Δ10m</small><div id="core-priority"></div></section><section class="core-box core-side-pane" id="core-resources-pane" hidden><h3>Available Resources · 2 h</h3><small>Green: free GPUs · Blue: free VRAM</small><div id="core-resource-curves"></div></section></aside></div>`;
    root.append(page);
    for (const kind of [
      "click",
      "input",
      "change",
      "wheel",
      "pointerdown",
      "keydown",
    ])
      page.addEventListener(
        kind,
        () => (state.userActionUntil = performance.now() + 1000),
        true,
      );
    showCoreSidebar(localStorage.dash_core_sidebar || "priority");
    pruneLegacyCore(root);
    new MutationObserver(() => pruneLegacyCore(root)).observe(root, {
      childList: true,
    });
    threadButtons();
    restoreCoreFilters();
    page.addEventListener("change", persistCoreFilters);
    page.addEventListener("input", persistCoreFilters);
    const feed = $("core-journal-feed");
    feed.onscroll = () => {
      if (
        performance.now() < (state.ignoreScrollUntil || 0) ||
        performance.now() > (state.userActionUntil || 0)
      )
        return;
      state.follow =
        feed.scrollHeight - feed.scrollTop - feed.clientHeight < 45;
      if (state.follow) {
        state.newCount = 0;
        $("core-new-events").hidden = true;
      }
    };
    $("core-new-events").onclick = () => {
      state.follow = true;
      state.newCount = 0;
      renderJournal();
    };
    $("core-load-earlier").onclick = async () => {
      const button = $("core-load-earlier");
      button.disabled = true;
      try {
        const first = sorted()[0],
          before = state.historyBefore ?? first?.ts,
          beforeId = state.historyBeforeId ?? first?.id;
        if (before === undefined) return;
        const d = await get(
          "/api/core/history?before=" +
            before +
            "&before_id=" +
            encodeURIComponent(beforeId) +
            "&audit=" +
            (state.audit ? "1" : "0") +
            "&resource_version=" +
            encodeURIComponent(state.data?.resource_version || ""),
        );
        for (const e of d.events) state.events.set(e.id, e);
        state.historyBefore = d.before;
        state.historyBeforeId = d.before_id;
        state.follow = false;
        state.journalLimit = (state.journalLimit || 300) + 300;
        renderJournal();
        feed.scrollTop = 0;
        button.textContent = d.has_more
          ? "Load more earlier events"
          : "All events today loaded";
        button.disabled = !d.has_more;
      } catch (e) {
        showError(e.message);
        button.disabled = false;
      }
    };
    $("core-audit").onchange = async (e) => {
      state.audit = e.target.checked;
      state.events.clear();
      state.cursor = 0;
      state.historyBefore = null;
      state.historyBeforeId = null;
      await poll();
    };
    $("core-critical").onchange = (e) => {
      state.critical = e.target.checked;
      renderJournal();
    };
    $("core-search").oninput = (e) => {
      state.query = e.target.value;
      renderJournal();
    };
    $("core-line-filter").onchange = (e) => {
      state.line = e.target.value;
      renderJournal();
    };
    $("core-machine-filter").onchange = (e) => {
      state.machine = e.target.value;
      renderJournal();
    };
    $("core-chat-earlier").onclick = async () => {
      state.messageLimit = (state.messageLimit || 80) + 60;
      if (state.timelineHasOlder && state.timelineOldest && state.messageLimit > state.messages.size - 100) {
        try {
          const d = await get("/api/core/timeline?tail=500&before=" + state.timelineOldest);
          for (const m of d.messages) if (!state.messages.has(m.id)) state.messages.set(m.id, m);
          state.timelineOldest = d.oldest || state.timelineOldest;
          state.timelineHasOlder = d.has_older;
        } catch (err) {}
      }
      renderMessages();
    };
    $("core-actions-only").onchange = renderMessages;
    $("core-show-resolved").onchange = renderMessages;
    $("core-chat-line").onchange = (e) => {
      state.chatLine = e.target.value;
      renderMessages();
    };
    $("core-send").onclick = send;
    $("core-chat-input-v2").onkeydown = (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        send();
      }
    };
    page.onclick = async (e) => {
      const mode = e.target.closest("[data-core-mode]");
      if (mode) {
        mainMode(mode.dataset.coreMode);
        return;
      }
      const sidebar = e.target.closest("[data-core-sidebar]");
      if (sidebar) {
        showCoreSidebar(sidebar.dataset.coreSidebar);
        persistCoreFilters();
        return;
      }
      const thread = e.target.closest("[data-core-thread]");
      if (thread) {
        select(thread.dataset.coreThread);
        return;
      }
      const quick = e.target.closest("[data-core-quick]");
      if (quick) {
        $("core-chat-input-v2").value = quick.dataset.coreQuick;
        $("core-chat-input-v2").focus();
        return;
      }
      const conf = e.target.closest("[data-core-confirm]");
      if (conf) {
        conf.disabled = true;
        try {
          await post("/api/core/confirm", {
            id: conf.dataset.coreConfirm,
            decision: conf.dataset.decision,
          });
          await loadMessages();
        } catch (err) {
          showError(err.message);
        } finally {
          conf.disabled = false;
        }
        return;
      }
      const type = e.target.closest("[data-core-type]");
      if (type) {
        const k = type.dataset.coreType;
        state.types.has(k) ? state.types.delete(k) : state.types.add(k);
        type.setAttribute("aria-pressed", String(state.types.has(k)));
        persistCoreFilters();
        renderJournal();
      }
    };
    document.addEventListener("click", (e) => {
      const b = e.target.closest("[data-core-job]");
      if (b) {
        showJob(b.dataset.coreJob);
      }
    });
    installSide();
    poll().then(() => {
      if (state.data) {
        setHTML(
          $("core-type-filters"),
          Object.entries(state.data.kinds)
            .map(
              ([k, v]) =>
                `<button data-core-type="${k}" aria-pressed="false" style="color:var(--c-${v.color})">${esc(v.icon)} ${esc(v.label)}</button>`,
            )
            .join(""),
        );
        const es = sorted();
        for (const [id, key] of [
          ["core-line-filter", "line"],
          ["core-machine-filter", "machine"],
        ])
          for (const v of [
            ...new Set([
              ...(key === "line"
                ? [...((window.__DASH_CONFIG||{}).lines||[]).map(l=>l.id).filter(x=>x!=="other"), "system"]
                : [
                    "hub-host",
                    "cloud-node",
                    "gpu-node-a",
                    "gpu-node-b",
                    "gpu-node-c",
                    "cloud-pool",
                  ]),
              ...es.map((e) => e[key]).filter(Boolean),
            ]),
          ].sort())
            $(id).add(new Option(v, v));
        restoreCoreFilters();
      }
    });
    {
      const nav = window.__dashboardNavigation;
      state.participant = nav?.boot.get("thread") || nav?.saved.thread || "all";
      mainMode(
        (nav?.boot.get("view") ||
          nav?.saved.view ||
          localStorage.dash_core_mode) === "journal"
          ? "journal"
          : "conversation",
      );
      if (coreVisible()) threads();
    }
    setInterval(poll, 1000);
    setInterval(() => {
      if (!document.hidden && (coreVisible() || !$("alerts-drawer")?.hidden)) {
        threads();
        if (state.thread !== "journal")
          loadMessages().catch((e) => showError(e.message));
        loadEscalations();
      }
    }, 15000);
    $("alerts-open")?.addEventListener("click", () => {
      poll();
      renderSide();
    });
    new MutationObserver(() => {
      if (coreVisible()) {
        threads();
        loadEscalations();
        poll();
        loadMessages()
          .then(openStream)
          .catch((e) => showError(e.message));
      } else {
        state.stream?.close();
        state.stream = null;
      }
    }).observe(root, {
      attributes: true,
      attributeFilter: ["hidden", "style", "class"],
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        state.stream?.close();
        state.stream = null;
      } else {
        poll();
        threads();
        openStream();
      }
    });
    window.__corePage = {
      state,
      poll,
      select,
      event,
      grouped,
      setHTML,
      renderJournal,
      renderSidebar,
    };
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
