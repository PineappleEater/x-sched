/* DPR-aware historical trends: one combined chart, user-selectable granularity (1s/10s/1m/auto). sm commander 2026-11-14. */
(() => {
  "use strict";
  const active = new Map(),
    states = new WeakMap();
  if (!document.querySelector('link[href*="trend-chart.css"]')) {
    const css = document.createElement("link");
    css.rel = "stylesheet";
    css.href = "/api/trends?asset=trend-chart.css";
    document.head.append(css);
  }
  const text = (name, fallback) =>
    getComputedStyle(document.documentElement).getPropertyValue(name).trim() ||
    fallback;
  const esc = (s) =>
    String(s).replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  const GRANS = [
    ["1s", "1s"],
    ["10s", "10s"],
    ["60s", "1m"],
    ["600s", "10m"],
    ["1800s", "30m"],
    ["3600s", "1h"],
    ["auto", "Auto"],
  ];
  let GRAN = "auto";
  try {
    GRAN = localStorage.getItem("trendGran") || "auto";
  } catch {}
  const SPAN_1S_MAX = 3700;
  function effectiveSec(span) {
    const g = GRAN === "1s" && span > SPAN_1S_MAX ? "auto" : GRAN;
    if (g === "1s") return 0;
    const fixed = { "10s": 10, "60s": 60, "600s": 600, "1800s": 1800, "3600s": 3600 }[g];
    if (fixed) return fixed;
    // Auto bucket size by time span (~200-400 points per series, up to 4h buckets for 30d)
    return span <= SPAN_1S_MAX ? 10 : span <= 6.5 * 3600 ? 60 : span <= 25 * 3600 ? 300 : span <= 7.5 * 86400 ? 1800 : 14400;
  }
  const bucketCache = new WeakMap();
  function bucket(series, sec) {
    if (!sec || !series?.ts?.length) return series;
    let c = bucketCache.get(series);
    if (c && c.sec === sec && c.n === series.ts.length) return c.out;
    const ts = [], values = [];
    let k0 = null, sum = 0, n = 0, tsum = 0;
    const flush = () => {
      if (n) {
        ts.push(tsum / n);
        values.push(sum / n);
      }
      sum = n = tsum = 0;
    };
    for (let i = 0; i < series.ts.length; i++) {
      const t = series.ts[i], v = series.values[i];
      const k = Math.floor(t / sec);
      if (k !== k0) {
        flush();
        k0 = k;
      }
      if (Number.isFinite(v)) {
        sum += v;
        n++;
        tsum += t;
      }
    }
    flush();
    const out = { ...series, ts, values };
    bucketCache.set(series, { sec, n: series.ts.length, out });
    return out;
  }
  function ensureGranControl() {
    const range = document.querySelector("#range");
    if (!range || document.querySelector("#trend-gran")) return;
    const box = document.createElement("div");
    box.className = "seg trend-gran";
    box.id = "trend-gran";
    box.setAttribute("role", "group");
    box.setAttribute("aria-label", "Chart granularity");
    box.innerHTML = GRANS.map(
      ([k, l]) => '<button type="button" data-gran="' + k + '">' + l + "</button>",
    ).join("");
    range.insertAdjacentElement("afterend", box);
    box.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-gran]");
      if (!b || b.disabled) return;
      GRAN = b.dataset.gran;
      try {
        localStorage.setItem("trendGran", GRAN);
      } catch {}
      for (const [canvas, s] of active) {
        s.needHistory = true;
        if (s.o) draw(s.o);
      }
      refreshHistory(true);
    });
  }
  function syncGranControl(span) {
    const box = document.querySelector("#trend-gran");
    if (!box) return;
    const eff = GRAN === "1s" && span > SPAN_1S_MAX ? "auto" : GRAN;
    for (const b of box.querySelectorAll("button[data-gran]")) {
      const on = b.dataset.gran === eff;
      if (b.classList.contains("on") !== on) b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
      const secOf = { "10s": 10, "60s": 60, "600s": 600, "1800s": 1800, "3600s": 3600 }[b.dataset.gran];
      const dis = (b.dataset.gran === "1s" && span > SPAN_1S_MAX) || (secOf && secOf > span / 6);   // Disable buckets coarser than 1/6 of the window
      if (b.disabled !== dis) {
        b.disabled = dis;
        b.title = dis ? "1s granularity is only available for <=1h windows; drag-zoom to enable" : "";
      }
    }
  }
  function closest(series, t) {
    const times = series.ts || [];
    let l = 0,
      r = times.length;
    while (l < r) {
      const m = (l + r) >> 1;
      if (times[m] < t) l = m + 1;
      else r = m;
    }
    let i = l;
    if (i > 0 && (i === times.length || t - times[i - 1] < times[i] - t)) i--;
    return i >= 0 && i < times.length ? series.values[i] : null;
  }
  function draw(options) {
    const canvas = options.canvas;
    if (!canvas) return;
    let s = states.get(canvas);
    if (!s) {
      s = { zoom: null, hover: null, drag: null, frame: 0 };
      states.set(canvas, s);
      active.set(canvas, s);
      bind(canvas, s);
    }
    if (s.metric !== options.metric) {
      s.needHistory = true;
      s.metric = options.metric;
    }
    if (
      s.livePayload &&
      s.livePayload.range === options.payload?.range &&
      s.livePayload.hosts.pool?.series?.[options.metric] &&
      s.livePayload.end > options.payload.end
    )
      options = { ...options, payload: s.livePayload };
    if (
      s.o &&
      s.o.payload !== options.payload &&
      s.o.payload?.range === options.payload?.range &&
      !s.zoom &&
      Math.abs((options.payload?.end || 0) - (s.o.payload.end || 0)) < 30 &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches
    )
      s.shift = {
        at: performance.now(),
        begin: s.o.payload.begin,
        end: s.o.payload.end,
      };
    s.o = options;
    if (s.handlers) Object.assign(canvas, s.handlers);
    if (!s.frame)
      s.frame = requestAnimationFrame(() => {
        s.frame = 0;
        paint(canvas, s);
      });
  }
  function paint(canvas, s) {
    const o = s.o,
      { payload, metric, hidden = {} } = o,
      highlight = s.labelHover || o.highlight || s.hover?.key;
    if (!payload) return;
    ensureGranControl();
    const rect = canvas.getBoundingClientRect(),
      W = rect.width,
      H = rect.height,
      dpr = devicePixelRatio || 1;
    if (W < 10 || H < 10) return;
    if (s.range !== payload.range) {
      s.zoom = null;
      s.range = payload.range;
      s.needHistory = true;
    }
    let begin = s.zoom?.[0] ?? payload.begin,
      end = s.zoom?.[1] ?? payload.end;
    if (s.shift && !s.zoom) {
      const u = Math.min(1, (performance.now() - s.shift.at) / 300),
        ease = 1 - (1 - u) ** 3;
      begin = s.shift.begin + (payload.begin - s.shift.begin) * ease;
      end = s.shift.end + (payload.end - s.shift.end) * ease;
      if (u === 1) s.shift = null;
      else if (!s.frame)
        s.frame = requestAnimationFrame(() => {
          s.frame = 0;
          paint(canvas, s);
        });
    }
    // Trim leading empty window when history starts after the requested begin timestamp.
    if (!s.zoom) {
      let first = Infinity;
      for (const h of Object.values(payload.hosts || {}))
        for (const se of Object.values(h.series || {}))
          if (se.ts?.length && se.ts[0] < first) first = se.ts[0];
      if (Number.isFinite(first) && first - begin > 0.02 * (end - begin))
        begin = first;
    }
    const L = 46,
      R = W < 600 ? 64 : 100,
      T = 16,
      B = 28,
      pw = W - L - R,
      ph = H - T - B,
      x = (t) => L + ((t - begin) / (end - begin)) * pw;
    const cw = Math.round(W * dpr),
      ch = Math.round(H * dpr);
    if (canvas.width !== cw) canvas.width = cw;
    if (canvas.height !== ch) canvas.height = ch;
    const c = canvas.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const sec = effectiveSec(end - begin);
    syncGranControl(end - begin);
    canvas.dataset.granularity = sec ? sec + "s" : "1s-or-lttb";
    const entries = Object.entries(payload.hosts).map(([key, v]) => ({
      key,
      label: o.labels[key] || key,
      color: o.colors[key] || text("--text", "#888"),
      series: bucket(v.series?.[metric], sec) || {
        ts: v.columns?.ts || [],
        values: v.columns?.[metric] || [],
        gaps: v.gaps?.[metric] || [],
      },
    }));
    const visible = entries.filter((e) => !hidden[e.key]);
    const nowMs = performance.now(),
      dtMs = Math.min(200, nowMs - (s.lastPaint || nowMs));
    s.lastPaint = nowMs;
    s.alpha = s.alpha || {};
    let fading = false;
    for (const e of entries) {
      const target = hidden[e.key] ? 0 : highlight ? (e.key === String(highlight) ? 1 : 0.1) : (e.key === "pool" ? 0.8 : 0.68),
        cur = s.alpha[e.key] ?? target,
        next = dtMs > 0 ? cur + (target - cur) * Math.min(1, dtMs / 90) : cur;
      s.alpha[e.key] = Math.abs(next - target) < 0.02 ? target : next;
      if (s.alpha[e.key] !== target) fading = true;
    }
    if (fading && !s.frame)
      s.frame = requestAnimationFrame(() => {
        s.frame = 0;
        paint(canvas, s);
      });
    const drawn = entries
      .filter((e) => (s.alpha[e.key] ?? 1) > 0.01)
      .sort(
        (a, b) =>
          (String(highlight) === a.key ? 1 : 0) - (String(highlight) === b.key ? 1 : 0),
      );
    let max = 1;
    for (const e of visible)
      for (let i = 0; i < e.series.ts.length; i++)
        if (
          e.series.ts[i] >= begin &&
          e.series.ts[i] <= end &&
          Number.isFinite(e.series.values[i])
        )
          max = Math.max(max, e.series.values[i]);
    const ymax = ["gpu", "mem", "cpu", "memory"].includes(metric)
        ? 100
        : Math.max(1, Math.ceil(max / 5) * 5),
      y = (v) => T + (1 - v / ymax) * ph;
    s.bounds = { L, R, T, B, W, H, begin, end, pw, ph, x, y };
    c.font = '12px "JetBrains Mono",monospace';
    c.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const v = (ymax * i) / 4,
        py = y(v);
      c.strokeStyle = text("--border", "#555");
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(L, py);
      c.lineTo(L + pw, py);
      c.stroke();
      c.fillStyle = text("--text-3", "#999");
      c.textAlign = "right";
      c.fillText(v.toFixed(ymax <= 4 ? 1 : 0), L - 7, py);
    }
    const ticks = W < 600 ? 3 : 6;
    c.fillStyle = text("--text-3", "#999");
    for (let i = 0; i <= ticks; i++) {
      const t = begin + ((end - begin) * i) / ticks;
      c.textAlign = i === 0 ? "left" : i === ticks ? "right" : "center";
      c.fillText(
        new Date(t * 1000).toLocaleString(
          "zh-CN",
          end - begin > 86400
            ? { month: "numeric", day: "numeric", hour: "2-digit" }
            : { hour: "2-digit", minute: "2-digit", hour12: false },
        ),
        x(t),
        H - 10,
      );
    }
    c.save();
    c.beginPath();
    c.rect(L, T, pw, ph);
    c.clip();
    // Shade real gaps below lines. Overlapping machines are merged for readability.
    const gaps = visible
      .filter((e) => e.series.ts.length)
      .flatMap((e) => (e.series.gaps || []).map((g) => ({ ...e, g })))
      .filter((e) => e.g[1] > begin && e.g[0] < end);
    const intervals = gaps
      .map((e) => [Math.max(L, x(e.g[0])), Math.min(L + pw, x(e.g[1]))])
      .sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const g of intervals) {
      const p = merged.at(-1);
      if (p && g[0] <= p[1]) p[1] = Math.max(p[1], g[1]);
      else merged.push(g.slice());
    }
    for (const [a, b] of merged) {
      c.save();
      c.beginPath();
      c.rect(a, T, b - a, ph);
      c.clip();
      c.fillStyle = text("--text-3", "#888");
      c.globalAlpha = 0.035;
      c.fillRect(a, T, b - a, ph);
      c.globalAlpha = 0.12;
      c.strokeStyle = text("--text-3", "#888");
      c.lineWidth = 1;
      for (let k = a - ph; k < b; k += 9) {
        c.beginPath();
        c.moveTo(k, T + ph);
        c.lineTo(k + ph, T);
        c.stroke();
      }
      c.restore();
    }
    for (const e of drawn) {
      const { ts, values, gaps = [] } = e.series;
      c.strokeStyle = e.color;
      c.lineWidth = highlight && e.key === String(highlight) ? 2.2 : 1.4;
      c.lineJoin = "round";
      c.lineCap = "round";
      c.globalAlpha = s.alpha[e.key] ?? 1;
      c.beginPath();
      let prev = null;
      let gapidx = 0;
      for (let i = 0; i < ts.length; i++) {
        const t = ts[i],
          v = values[i];
        if (t < begin || t > end) continue;
        if (!Number.isFinite(v)) {
          prev = null;
          continue;
        }
        while (gapidx < gaps.length && gaps[gapidx][1] <= t) gapidx++;
        const separated =
          prev !== null && gaps.some((g) => g[0] < t && g[1] > prev);
        if (prev === null || separated) c.moveTo(x(t), y(v));
        else c.lineTo(x(t), y(v));
        prev = t;
      }
      c.stroke();
    }
    c.globalAlpha = 1;
    if (s.drag) {
      c.fillStyle = text("--text-3", "#888");
      c.globalAlpha = 0.15;
      c.fillRect(
        Math.min(s.drag.start, s.drag.end),
        T,
        Math.abs(s.drag.end - s.drag.start),
        ph,
      );
      c.globalAlpha = 1;
    }
    if (s.hover) {
      const px = Math.max(L, Math.min(L + pw, s.hover.x));
      c.strokeStyle = text("--text-3", "#888");
      c.lineWidth = 1;
      c.beginPath();
      c.moveTo(px, T);
      c.lineTo(px, T + ph);
      c.stroke();
    }
    c.restore();
    c.textAlign = "left";
    const labels = [];
    for (const e of visible) {
      const ts = e.series.ts;
      let i = ts.length - 1;
      while (i >= 0 && (ts[i] > end || !Number.isFinite(e.series.values[i])))
        i--;
      if (i < 0 || ts[i] < begin) continue;
      labels.push({ e, y: Math.max(T, Math.min(T + ph, y(e.series.values[i]))) });
    }
    labels.sort((a, b) => a.y - b.y);
    const GAP = 15;
    for (let k = 1; k < labels.length; k++)
      labels[k].y = Math.max(labels[k].y, labels[k - 1].y + GAP);
    if (labels.length && labels.at(-1).y > T + ph) {
      labels.at(-1).y = T + ph;
      for (let k = labels.length - 2; k >= 0; k--)
        labels[k].y = Math.min(labels[k].y, labels[k + 1].y - GAP);
    }
    if (labels.length && labels[0].y < T) {
      labels[0].y = T;
      for (let k = 1; k < labels.length; k++)
        labels[k].y = Math.max(labels[k].y, labels[k - 1].y + GAP);
    }
    s.labelBoxes = [];
    const labelBg = text("--surface", "#14161b");
    for (const { e, y: py } of labels) {
      s.labelBoxes.push({ key: e.key, y: py });
      c.globalAlpha = highlight ? (e.key === String(highlight) ? 1 : 0.28) : 0.9;
      c.font = (e.key === "pool" ? "600 " : "500 ") + "11.5px Inter,sans-serif";
      c.lineJoin = "round";
      c.lineWidth = 3;
      c.strokeStyle = labelBg;
      c.strokeText(e.label, L + pw + 8, py, R - 10);
      c.fillStyle = e.color;
      c.fillText(e.label, L + pw + 8, py, R - 10);
    }
    c.globalAlpha = 1;
    const tip = document.querySelector("#trend-tip");
    if (tip) {
      tip.hidden = !s.hover;
      if (s.hover) {
        const t =
          begin +
          ((Math.max(L, Math.min(L + pw, s.hover.x)) - L) / pw) * (end - begin);
        let html =
          '<div class="t3">' +
          esc(new Date(t * 1000).toLocaleString("zh-CN")) +
          "</div>";
        const ordered = entries
          .slice()
          .sort(
            (a, b) =>
              (a.key === String(highlight)
                ? -1
                : b.key === String(highlight)
                  ? 1
                  : 0) ||
              (closest(b.series, t) ?? -Infinity) -
                (closest(a.series, t) ?? -Infinity),
          );
        for (const e of ordered) {
          const gap = e.series.gaps?.find((g) => g[0] <= t && g[1] >= t),
            value = gap ? null : closest(e.series, t);
          html +=
            '<div class="trend-tip-row"><i style="background:' +
            e.color +
            '"></i><span>' +
            esc(e.label) +
            (hidden[e.key] ? " · hidden" : "") +
            '</span><b class="num">' +
            (gap
              ? "No data"
              : Number.isFinite(value)
                ? value.toFixed(["idle", "running"].includes(metric) ? 0 : 1)
                : "—") +
            "</b></div>";
          if (gap)
            html +=
              '<div class="trend-gap-reason">No data · ' +
              esc(gap[2]) +
              " · " +
              Math.round((gap[1] - gap[0]) / 60) +
              " min</div>";
        }
        tip.innerHTML = html;
        tip.style.left = Math.max(0, Math.min(W - 260, s.hover.x + 12)) + "px";
        tip.style.top = "12px";
      }
    }
    canvas.dataset.historyRenderer = "dpr-lttb-v1";
    canvas.dataset.zoom = s.zoom ? "true" : "false";
    window.__trendHistoryPaints = (window.__trendHistoryPaints || 0) + 1;
  }
  function bind(canvas, s) {
    canvas.style.touchAction = "pan-y";
    canvas.onpointermove = (e) => {
      const r = canvas.getBoundingClientRect();
      if (s.bounds && e.clientX - r.left > s.bounds.L + s.bounds.pw + 2 && !s.drag) {
        const yy = e.clientY - r.top,
          hit = (s.labelBoxes || []).find((b) => Math.abs(b.y - yy) <= 7);
        const key = hit ? hit.key : null;
        canvas.style.cursor = hit ? "pointer" : "";
        if (s.labelHover !== key || s.hover) {
          s.labelHover = key;
          s.hover = null;
          draw(s.o);
        }
        return;
      }
      if (s.labelHover) {
        s.labelHover = null;
        canvas.style.cursor = "";
      }
      s.hover = { x: e.clientX - r.left, y: e.clientY - r.top };
      if (s.bounds) {
        const b = s.bounds,
          t = b.begin + ((s.hover.x - b.L) / b.pw) * (b.end - b.begin);
        let distance = 10;
        for (const [key, v] of Object.entries(s.o.payload.hosts)) {
          if (s.o.hidden?.[key]) continue;
          const series = v.series?.[s.o.metric];
          if (!series || series.gaps?.some((g) => g[0] <= t && g[1] >= t))
            continue;
          const value = closest(series, t);
          if (!Number.isFinite(value)) continue;
          const delta = Math.abs(b.y(value) - s.hover.y);
          if (delta < distance) {
            distance = delta;
            s.hover.key = key;
          }
        }
      }
      if (s.drag) s.drag.end = s.hover.x;
      draw(s.o);
    };
    canvas.onpointerleave = () => {
      s.labelHover = null;
      if (!s.drag) {
        s.hover = null;
        draw(s.o);
      }
    };
    canvas.onpointerdown = (e) => {
      if (e.button !== 0 || !s.bounds) return;
      const r = canvas.getBoundingClientRect(),
        x = e.clientX - r.left;
      if (x < s.bounds.L || x > s.bounds.L + s.bounds.pw) return;
      s.drag = { start: x, end: x };
      canvas.setPointerCapture(e.pointerId);
    };
    canvas.onpointerup = (e) => {
      if (!s.drag) return;
      const { start, end } = s.drag,
        b = s.bounds;
      s.drag = null;
      if (Math.abs(end - start) > 12) {
        const t = (x) =>
          b.begin +
          ((Math.max(b.L, Math.min(b.L + b.pw, x)) - b.L) / b.pw) *
            (b.end - b.begin);
        s.zoom = [t(Math.min(start, end)), t(Math.max(start, end))];
      }
      if (canvas.hasPointerCapture(e.pointerId))
        canvas.releasePointerCapture(e.pointerId);
      draw(s.o);
    };
    canvas.onpointercancel = () => {
      s.drag = null;
      draw(s.o);
    };
    canvas.ondblclick = () => {
      s.zoom = null;
      s.hover = null;
      draw(s.o);
    };
    s.handlers = Object.fromEntries(
      [
        "onpointermove",
        "onpointerleave",
        "onpointerdown",
        "onpointerup",
        "onpointercancel",
        "ondblclick",
      ].map((k) => [k, canvas[k]]),
    );
    new ResizeObserver(() => draw(s.o)).observe(canvas);
    new MutationObserver(() => draw(s.o)).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-theme"],
    });
  }
  let polling = false,
    lastHistory = 0,
    historySeq = 0;
  function refreshHistory(force) {
    if (!force && Date.now() - lastHistory < 2000) return;
    lastHistory = Date.now();
    const jobs = [];
    for (const [canvas, s] of active) {
      if (!canvas.isConnected || !s.o?.payload) continue;
      s.needHistory = false;
      const range = s.o.payload.range,
        width = Math.round(canvas.getBoundingClientRect().width),
        metric = s.o.metric,
        res = range === "30m" || (range === "1h" && GRAN === "1s") ? "&res=1s" : "",
        seq = ++historySeq;
      s.historySeq = seq;
      s.histBusy = Date.now();
      const job = fetch(
        "/api/trends?range=" +
          encodeURIComponent(range) +
          "&width=" +
          width +
          "&metric=" +
          encodeURIComponent(metric) +
          res,
      )
        .then((r) => r.json())
        .then((p) => {
          if (s.historySeq !== seq) return;
          if (s.o?.payload.range === range && s.o.metric === metric) {
            s.livePayload = p;
            draw({ ...s.o, payload: p });
          }
        })
        .catch(() => {})
        .finally(() => {
          if (s.historySeq === seq) s.histBusy = 0;
        });
      jobs.push(job);
    }
    return Promise.all(jobs);
  }
  async function pollLive(supplied) {
    if (document.hidden || polling || !active.size) return;
    polling = true;
    try {
      const live = supplied;
      if (!live || live.stale) return;
      for (const [canvas, s] of active) {
        if (!canvas.isConnected) {
          active.delete(canvas);
          continue;
        }
        if (!s.o?.payload) continue;
        let payload = s.o.payload;
        const now = live.ts,
          span = payload.end - payload.begin,
          begin = now - span;
        // If live gap exceeds 15s (e.g. tab resumed or stream hiccup), refetch full history instead of extrapolating a gap;
        // avoid duplicate in-flight requests and fall back to per-second append after 10s so the chart never stalls.
        if (now - payload.end > 15) {
          s.gapSince ||= Date.now();
          if (Date.now() - s.gapSince < 10000) {
            if (!s.histBusy || Date.now() - s.histBusy > 8000) refreshHistory(true);
            continue;
          }
        }
        s.gapSince = 0;
        const copy = {
          ...payload,
          begin,
          end: now,
          ts: now,
          current: { ...payload.current },
          hosts: { ...payload.hosts },
        };
        for (const [host, row] of Object.entries(live.machines || {})) {
          const previous = payload.hosts[host];
          if (!previous) continue;
          const item = { ...previous, series: { ...previous.series } };
          copy.hosts[host] = item;
          copy.current[host] = { ...row };
          for (const [field, old] of Object.entries(previous.series || {})) {
            const series = {
              ...old,
              ts: old.ts.slice(),
              values: old.values.slice(),
              gaps: (old.gaps || [])
                .filter((g) => g[1] > begin)
                .map((g) => g.slice()),
            };
            item.series[field] = series;
            const ts = row.stream_ts || row.ts,
              value = row[field],
              last = series.ts.at(-1);
            if (last != null && ts <= last) continue;
            if (Number.isFinite(value)) {
              series.ts.push(ts);
              series.values.push(value);
              const gap = series.gaps.at(-1);
              if (gap?.[3] === "live") {
                gap[1] = ts;
                if (gap[1] - gap[0] <= 10) series.gaps.pop();   // Match recorder BRIDGE_S threshold
                else gap.length = 3;
              }
            } else {
              const reason = row.reasons?.[field] || "No telemetry reading",
                gap = series.gaps.at(-1);
              if (gap?.[3] === "live") gap[1] = ts;
              else series.gaps.push([last ?? ts, ts, reason, "live"]);
            }
            let index = 0;
            while (index < series.ts.length && series.ts[index] < begin)
              index++;
            if (index) {
              series.ts.splice(0, index);
              series.values.splice(0, index);
            }
          }
        }
        // Pool is computed from machines actually observed in this second.
        const pool = copy.hosts.pool;
        if (pool) {
          const ps = { ...pool, series: { ...pool.series } };
          copy.hosts.pool = ps;
          for (const [field, old] of Object.entries(ps.series || {})) {
            const rows = Object.values(live.machines || {}).filter((r) =>
              Number.isFinite(r[field]),
            );
            if (!rows.length) continue;
            const weight = { gpu: "n", mem: "gib", cpu: "cores" }[field];
            const v = weight
              ? rows.reduce((a, r) => a + r[field] * (r[weight] || 1), 0) /
                rows.reduce((a, r) => a + (r[weight] || 1), 0)
              : rows.reduce((a, r) => a + r[field], 0);
            ps.series[field] = {
              ...old,
              ts: old.ts.concat(now),
              values: old.values.concat(v),
            };
            while (ps.series[field].ts[0] < begin) {
              ps.series[field].ts.shift();
              ps.series[field].values.shift();
            }
          }
        }
        s.livePayload = copy;
        canvas.dataset.liveTs = String(now);
        draw({ ...s.o, payload: copy });
        if (s.needHistory || Date.now() - lastHistory > 60000) refreshHistory(false);
      }
    } catch (e) {
      console.debug("GPU stream", e.message);
    } finally {
      polling = false;
    }
  }
  addEventListener("dashboard-live-gpu", (event) => {
    if (!document.hidden) pollLive(event.detail);
  });

  window.DashboardTrend = { draw, catchUp: () => refreshHistory(true) };
})();
