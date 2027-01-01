/* The timeline: what ran on each GPU, and when. Dragging moves it, dragging over the ruler or the wheel with Ctrl zooms. */
import { getJson } from "./api.js";
import { timeTicks } from "./axis.js";
import { machineColor, machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml, setText } from "./dom.js";
import { onDrag } from "./drag.js";
import { dayTime, gib, now, span } from "./format.js";
import { t } from "./i18n.js";
import { lineColor, lineName, lines, lineTag } from "./lines.js";
import { finishIn } from "./queue.js";
import { state } from "./state.js";
import { slideTo } from "./switches.js";
import { chosenRange, followClock, isFollowing, KEPT, move, RANGES, showRange, showTime, windowNow, zoom } from "./timeline-window.js";
import { hideTip, showTip } from "./tip.js";

const HOUR = 3600;
const MANY = 400; // in a lane with more jobs than this, the shortest are left out

const chart = byId("timeline");
const ruler = byId("ruler");
const shown = new Map(); // the key of a bar → its job
let only = null; // the line that the visitor wants to see
let busyOnly = localStorage.dash_timeline_busy === "yes";

/* ---------- loading ---------- */

let question = 0;

/** More than the window is loaded, so that it can be moved without waiting. */
export async function refreshTimeline() {
  const mine = ++question;
  const [from, to] = windowNow();
  const begin = Math.max(now() - KEPT, 2 * from - to);
  const query = new URLSearchParams({ begin: Math.floor(begin), end: Math.ceil(2 * to - from) });
  const answer = await getJson("/api/timeline?" + query, 20000);
  if (mine !== question) return; // the visitor wants to see another time meanwhile
  const order = machineNames();
  answer.machines.sort((a, b) => order.indexOf(a.name) - order.indexOf(b.name));
  state.timeline = answer;
  drawTimeline();
}

let waiting = 0;

/** Load again soon if the window has left what is loaded, or shows so little of it that there is more to see. */
function loadIfNeeded() {
  const { begin, end } = state.timeline;
  const [from, to] = windowNow();
  const missing = from < begin - 1 && begin > now() - KEPT + 60;
  if (!missing && to <= end + 1 && end - begin < 8 * (to - from)) return;
  clearTimeout(waiting);
  waiting = setTimeout(() => refreshTimeline().catch(() => {}), 150);
}

/* ---------- the lanes ---------- */

/** Where a moment is in the strip of a lane, in percent of everything that is loaded. */
const place = (ts) => (100 * (ts - state.timeline.begin)) / (state.timeline.end - state.timeline.begin);

/** The parts of the time that were used, as an area below `top`. */
function area(name, shares, base) {
  const steps = shares.map((share, k) => (share ? `M${k},${1 - (base?.[k] || 0)}h1v${-share.toFixed(3)}h-1z` : ""));
  return `<path class="${name}" d="${steps.join("")}"/>`;
}

function bar(job, key, left) {
  shown.set(key, job);
  const look = `--c:${lineColor(job.line)};--row:${job.row}`;
  const faint = only && only !== job.line ? " faint" : "";
  const width = Math.max(0, place(job.end) - place(job.start));
  const rest = left ? `<i class="rest${faint}" style="left:${place(job.end)}%;width:${place(job.end + left) - place(job.end)}%;${look}"></i>` : "";
  return `<i class="job${faint}" data-job="${esc(key)}" style="left:${place(job.start).toFixed(4)}%;width:${width.toFixed(4)}%;${look}"></i>${rest}`;
}

function laneHtml(name, lane, running) {
  const { begin, end, step, ts } = state.timeline;
  const key = `${name}/${lane.gpu ?? "cpu"}`;
  const few = lane.jobs.length < MANY;
  const jobs = lane.jobs.filter((job) => few || job.end - job.start > (end - begin) / 2000);
  const rows = Math.max(1, ...lane.jobs.map((job) => job.row + 1));
  const total = lane.total == null ? "" : lane.gpu == null ? t("{0} cores", lane.total) : gib(lane.total, 0);
  const use = `<svg viewBox="0 0 ${lane.ours.length} 1" preserveAspectRatio="none" style="width:${(100 * lane.ours.length * step) / (end - begin)}%">
    ${lane.gpu == null ? area("ours", lane.ours) : ""}${area("others", lane.others, lane.gpu == null ? lane.ours : null)}</svg>`;
  return `<div class="lane" data-key="${esc(key)}"><button type="button" data-machine="${esc(name)}" data-gpu="${lane.gpu ?? ""}">${lane.gpu == null ? "CPU" : `GPU${lane.gpu}`}<small>${total}</small></button>
    <div class="track" data-lane="${esc(key)}" style="--rows:${rows}"><div class="strip">${use}<i class="future" style="left:${place(ts)}%"></i>
      ${jobs.map((job) => bar(job, `${key}/${job.attempt}`, job.running && finishIn(running.get(job.attempt)))).join("")}</div></div></div>`;
}

function drawTimeline() {
  if (state.tab !== "timeline") return;
  const [from, to] = windowNow();
  const running = new Map(Object.values(state.live.machines).flatMap(({ jobs }) => jobs.map((job) => [job.attempt, job])));
  const isBusy = (lane) => lane.jobs.some((job) => job.end >= from && job.start <= to && (!only || job.line === only));
  shown.clear();
  const machines = state.timeline.machines.map(({ name, lanes }) => {
    const visible = busyOnly ? lanes.filter(isBusy) : lanes;
    return `<section id="lanes-${esc(name)}"><header><b style="--c:${machineColor(name)}">${esc(machineLabel(name))}</b><span data-key="sum" data-sum="${esc(name)}" data-keep></span></header>
      ${visible.map((lane) => laneHtml(name, lane, running)).join("") || `<div class="empty">${t("No job ran here in this time")}</div>`}</section>`;
  });
  setHtml(byId("lanes"), machines.join(""));
  drawWindow();
}

/* ---------- the window ---------- */

/** For how many hours the GPUs of a machine were watched, used by us or by others, or idle. */
function usage(lanes, from, to) {
  const { begin, step } = state.timeline;
  const sum = { ours: 0, others: 0, idle: 0, known: 0 };
  for (const lane of lanes.filter(({ gpu }) => gpu != null)) {
    for (let k = Math.max(0, Math.floor((from - begin) / step)); k < lane.ours.length && begin + k * step < to; k += 1) {
      if (lane.ours[k] == null) continue;
      sum.ours += (lane.ours[k] * step) / HOUR;
      sum.others += (lane.others[k] * step) / HOUR;
      sum.idle += (lane.idle[k] * step) / HOUR;
      sum.known += step / HOUR;
    }
  }
  return sum;
}

/** The hours of GPUs that the jobs of each line had in the window. */
function lineHours(from, to) {
  const hours = new Map();
  for (const lane of state.timeline.machines.flatMap(({ lanes }) => lanes)) {
    for (const { line, start, end } of lane.gpu == null ? [] : lane.jobs) {
      const time = Math.min(end, to) - Math.max(start, from);
      if (time > 0) hours.set(line, (hours.get(line) || 0) + time / HOUR);
    }
  }
  return [...lines.keys()].filter((line) => hours.has(line)).map((line) => [line, hours.get(line)]);
}

function drawTools(from, to) {
  const button = (data, on, text) => `<button type="button" ${data} aria-pressed="${on}">${text}</button>`;
  const ranges = Object.keys(RANGES).map((name) => button(`data-range="${name}"`, name === chosenRange(), name));
  const filters = lineHours(from, to).map(([line, hours]) => button(`class="btn" data-key="line-${esc(line)}" data-line="${esc(line)}"`, line === only, `${lineTag(line)} <span class="num">${hours.toFixed(1)} h</span>`));
  setHtml(
    byId("timeline-tools"),
    `<div class="seg" data-key="ranges">${ranges.join("")}</div>
    <div class="moves" data-key="moves"><button type="button" class="btn" data-move="-1" aria-label="${t("Earlier")}">‹</button><button type="button" class="btn" data-move="0"${isFollowing() ? " disabled" : ""}>${t("Now")}</button><button type="button" class="btn" data-move="1" aria-label="${t("Later")}">›</button></div><span class="count">${dayTime(from)} – ${dayTime(to)}</span>
    ${button('class="btn" data-key="busy" data-busy', busyOnly, t("Hide empty lanes"))}<div data-key="lines">${filters.join("")}</div>`,
  );
  slideTo(byId("timeline-tools").querySelector(".seg"));
}

/** Move the strips to the window. They are not drawn again for that. */
function drawWindow() {
  const { begin, end, machines } = state.timeline;
  const [from, to] = windowNow();
  chart.style.setProperty("--zoom", (end - begin) / (to - from));
  chart.style.setProperty("--shift", place(from));
  const x = (ts) => (100 * (ts - from)) / (to - from);
  const nowAt = x(now());
  const room = 4500 / ruler.clientWidth; // for a word, in percent
  const fits = (at) => Math.abs(at - nowAt) > room && at > room / 2 && at < 100 - room / 2;
  const ticks = timeTicks(from, to, chart.clientWidth / 110).filter(({ ts }) => fits(x(ts))).map(({ ts, text }) => `<span style="left:${x(ts)}%">${text}</span>`);
  setHtml(ruler, `${ticks.join("")}${nowAt < 100 && nowAt > 0 ? `<b style="left:${nowAt}%">${t("Now")}</b>` : ""}<i id="ruler-selection" data-keep hidden></i>`);
  for (const { name, lanes } of machines) {
    const { ours, others, idle, known } = usage(lanes, from, to);
    const text = t("ours {0}% · others {1}% · {2} GPU·h idle", Math.round((100 * ours) / known), Math.round((100 * others) / known), idle.toFixed(1));
    setText(chart.querySelector(`[data-sum="${CSS.escape(name)}"]`), known ? text : t("nothing recorded"));
  }
  drawTools(from, to);
}

function changeWindow(change) {
  change();
  hideTip();
  if (!state.timeline) return;
  drawWindow();
  loadIfNeeded();
}

/* ---------- what the visitor does ---------- */

byId("timeline-tools").addEventListener("click", ({ target }) => {
  const { range, move: by, line, busy } = target.closest("button")?.dataset || {};
  const [from, to] = windowNow();
  if (range) changeWindow(() => showRange(range));
  else if (by === "0") changeWindow(followClock);
  else if (by) changeWindow(() => move((by * (to - from)) / 2));
  else if (line) only = only === line ? null : line;
  else if (busy !== undefined) localStorage.dash_timeline_busy = (busyOnly = !busyOnly) ? "yes" : "no";
  else return;
  if (state.timeline) drawTimeline();
});

/** The moment at a place in the window. */
function timeAt(clientX) {
  const { left, width } = ruler.getBoundingClientRect();
  const [from, to] = windowNow();
  return from + ((clientX - left) / width) * (to - from);
}

onDrag(chart, ({ target, clientX }) => {
  const [from, to] = windowNow();
  const start = timeAt(clientX);
  if (target.closest(".track")) return { move: (distance) => changeWindow(() => showTime(...[from, to].map((ts) => ts - (distance * (to - from)) / ruler.clientWidth))), end() {} };
  if (!target.closest("#ruler")) return null;
  const selection = byId("ruler-selection");
  let other = start;
  return {
    move(_, event) {
      other = timeAt(event.clientX);
      const [a, b] = [start, other].sort((x, y) => x - y).map((ts) => (100 * (ts - from)) / (to - from));
      Object.assign(selection.style, { left: a + "%", width: b - a + "%" });
      selection.hidden = false;
    },
    end(finished) {
      selection.hidden = true;
      if (finished) changeWindow(() => showTime(Math.min(start, other), Math.max(start, other)));
    },
  };
});

chart.addEventListener(
  "wheel",
  (event) => {
    const [from, to] = windowNow();
    const sideways = Math.abs(event.deltaX) > Math.abs(event.deltaY);
    if (!event.ctrlKey && !sideways) return; // the page scrolls
    event.preventDefault();
    if (event.ctrlKey) changeWindow(() => zoom(Math.exp(event.deltaY / 200), timeAt(event.clientX)));
    else changeWindow(() => move((event.deltaX * (to - from)) / ruler.clientWidth));
  },
  { passive: false },
);
chart.addEventListener("click", ({ target, clientX: x, clientY: y }) => {
  const job = shown.get(target.dataset.job);
  if (!job) return;
  const margin = 0.3 * (job.end - job.start);
  changeWindow(() => showTime(job.start - margin, job.end + margin));
  showTip(jobTip(job), { x, y }); // a finger cannot hover
});
chart.addEventListener("dblclick", () => changeWindow(followClock));

/* ---------- what is under the pointer ---------- */

function jobTip(job) {
  const row = (name, value) => `<div class="pop-row"><span>${name}</span><b>${value}</b></div>`;
  return `<div class="pop-head mono">${esc(job.name)}</div>${row(t("Line"), esc(lineName(job.line)))}${job.card ? row(t("Card"), esc(job.card)) : ""}
    ${row(t("Needs"), `${job.gib ? gib(job.gib) + " · " : ""}${job.cpu || 1} CPU`)}${row(job.running ? t("Since") : t("Ran"), dayTime(job.start) + (job.running ? "" : ` – ${dayTime(job.end)}`))}
    ${row(t("Duration"), span((job.running ? now() : job.end) - job.start))}`;
}

function laneTip(key, ts) {
  const { begin, step, machines } = state.timeline;
  const lane = machines.flatMap(({ name, lanes }) => lanes.filter(({ gpu }) => key === `${name}/${gpu ?? "cpu"}`))[0];
  const k = Math.floor((ts - begin) / step);
  const [ours, others] = [lane?.ours[k], lane?.others[k]];
  if (ours == null || ts > now()) return "";
  const share = (value) => Math.round(100 * value) + "%";
  if (lane.gpu == null) return `${dayTime(ts)} · ${t("ours {0}, others {1}", share(ours), share(others))}`;
  const text = others >= 0.5 ? t("In use by others") : lane.idle[k] >= 0.5 ? t("Idle") : ours < 0.5 && t("Not in use");
  return text && `${dayTime(ts)} · ${text}`;
}

chart.addEventListener("pointermove", ({ target, buttons, clientX: x, clientY: y }) => {
  const job = shown.get(target.dataset.job);
  const lane = target.closest(".track")?.dataset.lane;
  const html = buttons || !state.timeline ? "" : job ? jobTip(job) : lane ? laneTip(lane, timeAt(x)) : "";
  if (html) showTip(html, { x, y });
  else hideTip();
});
chart.addEventListener("pointerleave", hideTip);
new ResizeObserver(() => state.timeline && state.tab === "timeline" && drawWindow()).observe(chart);
