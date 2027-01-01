/* The trends: how a number went on each machine, and on all of them together. Dragging over the chart zooms in. */
import { getJson } from "./api.js";
import { timeTicks, valueTicks } from "./axis.js";
import { machineColor, machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml } from "./dom.js";
import { onDrag } from "./drag.js";
import { clockTime, dayTime, now } from "./format.js";
import { t } from "./i18n.js";
import { curve, pieces } from "./sparkline.js";
import { state } from "./state.js";
import { slideTo } from "./switches.js";
import { hideTip, showTip } from "./tip.js";

const share = { write: (value) => value.toFixed(1) + "%", top: 100 };
const count = { write: (value) => String(+value.toFixed(1)), least: 1 };
const METRICS = {
  gpu: { title: t("GPU util"), ...share },
  mem: { title: t("VRAM used"), ...share },
  own: { title: t("Our VRAM"), write: (value) => Math.round(value) + " GiB" },
  cpu: { title: "CPU", ...share },
  running: { title: t("Running jobs"), ...count },
  idle: { title: t("Idle GPUs"), ...count },
};
const RANGES = { "30m": 1800, "1h": 3600, "6h": 6 * 3600, "24h": 86400, "7d": 7 * 86400, "30d": 30 * 86400 };
const STEPS = { [t("Auto")]: 0, "10s": 10, "1m": 60, "10m": 600, "30m": 1800, "1h": 3600 };
const AUTO = [10, 60, 300, 1800, 14400];
const FINE = 7200; // the server keeps a sample every ten seconds for this long, and then one for each minute

const settings = {
  metric: localStorage.dash_trend_metric in METRICS ? localStorage.dash_trend_metric : "gpu",
  range: localStorage.dash_range in RANGES ? localStorage.dash_range : "6h",
  step: 0, // 0: as fits the range
  zoom: null, // [begin, end] instead of the range
};
const hidden = new Set(); // the series that the visitor has switched off
let strong = null; // the series under the pointer

/* ---------- what to ask for ---------- */

const windowNow = () => settings.zoom || [now() - RANGES[settings.range], now()];

function canStep(step) {
  const [begin, end] = windowNow();
  const span = end - begin;
  return !step || (step <= span / 6 && span / step <= 1500 && (step >= 60 || begin >= now() - FINE - 60));
}

function stepNow() {
  const [begin, end] = windowNow();
  return canStep(settings.step) && settings.step ? settings.step : AUTO.find((step) => canStep(step) && (end - begin) / step <= 400) || AUTO.at(-1);
}

/** How many seconds later the numbers are worth another question. */
export const trendPause = () => (RANGES[settings.range] <= FINE ? 10 : 60);

let question = 0;

export async function refreshTrends() {
  const mine = ++question;
  const [begin, end] = windowNow();
  const { metric } = settings;
  const query = new URLSearchParams({ metric, begin: Math.floor(begin), end: Math.ceil(end), step: stepNow() });
  const answer = await getJson("/api/trends?" + query, 15000);
  if (mine !== question) return; // the visitor has chosen something else meanwhile
  state.trends = { ...answer, end, metric };
  drawTrends();
}

/* ---------- the chart ---------- */

const HEIGHT = 300;
const EDGE = { left: 48, right: 128, top: 12, bottom: 26 };

const label = (name) => (name === "all" ? t("All") : machineLabel(name));
const color = (name) => (name === "all" ? "var(--text-2)" : machineColor(name));
const names = () => ["all", ...machineNames()].filter((name) => name in state.trends.values);

/** Where things are in the chart: { width, x(time), y(value), time(x), ticks, begin, end } */
function layout() {
  const { values, step, metric, end } = state.trends;
  const width = Math.max(280, byId("trend-chart").clientWidth);
  const right = width < 560 ? 8 : EDGE.right;
  const shown = names().filter((name) => !hidden.has(name));
  const known = (k) => shown.some((name) => values[name][k] != null);
  const first = values.all.findIndex((_, k) => known(k));
  const begin = Math.max(state.trends.begin, state.trends.begin + (first - 1) * step); // the history may have started later
  const { top, least } = METRICS[metric];
  const ticks = valueTicks(top || Math.max(1, ...shown.flatMap((name) => values[name])), least);
  const scale = (width - EDGE.left - right) / (end - begin);
  return {
    shown,
    empty: first < 0,
    width,
    right,
    begin,
    end,
    ticks,
    x: (ts) => EDGE.left + (ts - begin) * scale,
    y: (value) => HEIGHT - EDGE.bottom - (value / ticks.at(-1)) * (HEIGHT - EDGE.top - EDGE.bottom),
    time: (x) => Math.max(begin, Math.min(end, begin + (x - EDGE.left) / scale)),
  };
}

/** The known values of a series: [time, value] */
const pointsOf = (name) =>
  state.trends.values[name].map((value, k) => [Math.min(state.trends.end, state.trends.begin + (k + 0.5) * state.trends.step), value]).filter(([, value]) => value != null);

function line(name, { x, y }) {
  const gap = Math.max(45, 2.5 * state.trends.step);
  const path = pieces(pointsOf(name), gap)
    .map((piece) => piece.map(([ts, value]) => [x(ts), y(value)]))
    .map((points) => (points.length > 1 ? curve(points) : `M${points[0].map((value) => value.toFixed(1))}h0`));
  const look = strong && strong !== name ? "weak" : strong === name ? "strong" : "";
  return `<path class="trend-line ${look}" data-key="line-${esc(name)}" style="--c:${color(name)}" d="${path.join("")}"/>`;
}

/** The names at the right end of the lines, moved apart where they would cover each other. */
function endLabels({ shown, width, right, y }) {
  if (right < EDGE.right) return "";
  const ends = shown.map((name) => ({ name, at: pointsOf(name).at(-1) })).filter(({ at }) => at);
  const places = ends.map(({ name, at }) => ({ name, y: y(at[1]) })).sort((a, b) => a.y - b.y);
  places.forEach((place, i) => (place.y = Math.max(place.y, i ? places[i - 1].y + 15 : EDGE.top)));
  let floor = HEIGHT - EDGE.bottom;
  for (const place of places.toReversed()) floor = (place.y = Math.min(place.y, floor)) - 15;
  return places.map((place) => `<text class="trend-name" x="${width - right + 10}" y="${place.y + 4}" style="--c:${color(place.name)}">${esc(label(place.name))}</text>`).join("");
}

function drawChart() {
  const at = layout();
  const { width, right, x, y, ticks } = at;
  const { write } = METRICS[state.trends.metric];
  const rows = ticks.map((tick) => `<line x1="${EDGE.left}" x2="${width - right}" y1="${y(tick)}" y2="${y(tick)}"/><text x="${EDGE.left - 8}" y="${y(tick) + 4}" text-anchor="end">${write(tick).replace(/\.0%$|%$| GiB$/, "")}</text>`);
  const times = timeTicks(at.begin, at.end, (width - EDGE.left - right) / 90).map(({ ts, text }) => `<text x="${x(ts)}" y="${HEIGHT - 6}" text-anchor="middle">${text}</text>`);
  setHtml(
    byId("trend-chart"),
    at.empty
      ? `<div class="empty">${t("Nothing was recorded in this time")}</div>`
      : `<svg width="${width}" height="${HEIGHT}" role="img" aria-label="${esc(METRICS[state.trends.metric].title)}"><g class="axis">${rows.join("")}${times.join("")}</g>
          ${at.shown.map((name) => line(name, at)).join("")}${endLabels(at)}
          <rect class="trend-selection" data-key="selection" data-keep hidden y="${EDGE.top}" height="${HEIGHT - EDGE.top - EDGE.bottom}"/>
          <line class="trend-cursor" data-key="cursor" data-keep hidden y1="${EDGE.top}" y2="${HEIGHT - EDGE.bottom}"/></svg>`,
  );
}

/* ---------- the table and the controls ---------- */

function drawTable() {
  const { metric, idle_h } = state.trends;
  const { write } = METRICS[metric];
  const cell = (value) => `<td class="num">${value == null ? "—" : write(value)}</td>`;
  const rows = names().map((name) => {
    const values = pointsOf(name).map(([, value]) => value);
    const mean = values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
    return `<tr data-series="${esc(name)}" data-key="${esc(name)}" class="${hidden.has(name) ? "off" : ""}"><th><button type="button" class="line" style="--c:${color(name)}" aria-pressed="${!hidden.has(name)}">${esc(label(name))}</button></th>
      ${cell(values.at(-1))}${cell(mean)}${cell(values.length ? values.reduce((a, b) => Math.max(a, b)) : null)}<td class="num">${(idle_h[name] || 0).toFixed(1)} h</td></tr>`;
  });
  setHtml(
    byId("trend-table"),
    `<table><thead><tr><th>${t("Machine")}</th><th>${t("Latest")}</th><th>${t("Mean")}</th><th>${t("Peak")}</th>
      <th title="${t("Counted while the machines were watched")}">${t("Idle GPU·h")}</th></tr></thead><tbody>${rows.join("")}</tbody></table>`,
  );
}

const button = (name, value, text, on, enabled = true) => `<button type="button" data-${name}="${value}" aria-pressed="${on}"${enabled ? "" : " disabled"}>${text}</button>`;

function drawControls() {
  const { metric, range, zoom } = settings;
  setHtml(byId("trend-metrics"), Object.entries(METRICS).map(([name, { title }]) => button("metric", name, title, name === metric)).join(""));
  const step = canStep(settings.step) ? settings.step : 0;
  setHtml(
    byId("trend-tools"),
    `${zoom ? `<button type="button" class="btn" data-key="reset" data-range="${range}">${t("Reset zoom")}</button>` : ""}
    <div class="seg" data-key="ranges">${Object.keys(RANGES).map((name) => button("range", name, name, name === range && !zoom)).join("")}</div>
    <div class="seg" data-key="steps" title="${t("How much time a point stands for")}">${Object.entries(STEPS).map(([name, seconds]) => button("step", seconds, name, seconds === step, canStep(seconds))).join("")}</div>`,
  );
  for (const seg of document.querySelectorAll("#section-trends .seg")) slideTo(seg);
}

export function drawTrends() {
  drawControls();
  if (!state.trends || !state.live) return;
  drawChart();
  drawTable();
}

/* ---------- what the visitor does ---------- */

function choose(change) {
  Object.assign(settings, change);
  localStorage.dash_trend_metric = settings.metric;
  localStorage.dash_range = settings.range;
  drawControls();
  refreshTrends().catch(() => {}); // the old chart stays
}

const section = byId("section-trends");
section.addEventListener("click", ({ target }) => {
  const { metric, range, step } = target.closest("button")?.dataset || {};
  const series = target.closest("[data-series]")?.dataset.series;
  if (metric) choose({ metric });
  else if (range) choose({ range, zoom: null });
  else if (step) choose({ step: +step });
  else if (series) {
    if (!hidden.delete(series)) hidden.add(series);
    drawTrends();
  }
});
section.addEventListener("pointerover", ({ target }) => {
  const series = target.closest("[data-series]")?.dataset.series || null;
  if (series === strong) return;
  strong = series;
  if (state.trends) drawChart();
});

const chart = byId("trend-chart");
const part = (name) => chart.querySelector(".trend-" + name);
const offset = (event) => event.clientX - chart.getBoundingClientRect().left;

/** The values at the time under the pointer, the largest first. */
function showValues(event) {
  const { begin, step, metric } = state.trends;
  const at = layout();
  const x = offset(event);
  if (at.empty || x < EDGE.left || x > at.width - at.right) return hideValues();
  const k = Math.floor((at.time(x) - begin) / step);
  const rows = at.shown.map((name) => ({ name, value: state.trends.values[name][k] })).filter(({ value }) => value != null);
  rows.sort((a, b) => b.value - a.value);
  const middle = Math.min(at.end, begin + (k + 0.5) * step);
  const cursor = part("cursor");
  for (const end of ["x1", "x2"]) cursor.setAttribute(end, at.x(middle));
  cursor.removeAttribute("hidden");
  const title = `<div class="pop-head">${(step < 60 ? clockTime : dayTime)(middle)}</div>`;
  const list = rows.map(({ name, value }) => `<div class="pop-row"><span class="line" style="--c:${color(name)}">${esc(label(name))}</span><b>${METRICS[metric].write(value)}</b></div>`);
  showTip(title + (list.join("") || t("Not recorded")), { x: event.clientX, y: event.clientY });
}
function hideValues() {
  part("cursor")?.setAttribute("hidden", "");
  hideTip();
}
chart.addEventListener("pointermove", (event) => state.trends && !event.buttons && showValues(event));
chart.addEventListener("pointerleave", hideValues);
chart.addEventListener("dblclick", () => settings.zoom && choose({ zoom: null }));

onDrag(chart, (press) => {
  if (!state.trends || layout().empty) return null;
  const at = layout();
  const from = at.time(offset(press));
  let to = from;
  return {
    move(_, event) {
      hideValues();
      to = at.time(offset(event));
      const selection = part("selection");
      selection.removeAttribute("hidden");
      selection.setAttribute("x", at.x(Math.min(from, to)));
      selection.setAttribute("width", at.x(Math.max(from, to)) - at.x(Math.min(from, to)));
    },
    end(finished) {
      part("selection").setAttribute("hidden", "");
      if (finished && Math.abs(to - from) >= 60) choose({ zoom: [Math.min(from, to), Math.max(from, to)] });
    },
  };
});

new ResizeObserver(() => state.trends && state.live && drawChart()).observe(chart);
