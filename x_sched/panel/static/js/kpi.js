/* The tiles at the top of the overview: what goes on now, and how that went over the last half hour. */
import { unread } from "./alerts.js";
import { getJson } from "./api.js";
import { machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml } from "./dom.js";
import { now, percent, span } from "./format.js";
import { memoryOf, utilOf } from "./gpu.js";
import { t } from "./i18n.js";
import { lines, lineTag } from "./lines.js";
import { historyOf } from "./live.js";
import { memoryBar, popRow } from "./parts.js";
import { areaUnder, curve, pieces } from "./sparkline.js";
import { state } from "./state.js";

const hours = (value) => (value || 0).toFixed(1);

/* ---------- the small charts ---------- */

const WINDOW = 1800;
const WIDTH = 220;
const HEIGHT = 32;

const minutes = new Map(); // minute → what the tiles showed in it: { ts, own_gib, pool_util, idle_cards, running, alerts }

/** The minutes before the page was opened. */
export async function loadKpiHistory() {
  const { ts: times, ...columns } = await getJson("/api/kpi-history", 8000);
  times.forEach((ts, i) => {
    if (!minutes.has(Math.floor(ts / 60))) minutes.set(Math.floor(ts / 60), { ts, ...Object.fromEntries(Object.entries(columns).map(([name, values]) => [name, values[i]])) });
  });
}

/** `least` is the smallest range of the vertical axis, so that noise looks small. */
function chart(name, least, most = Infinity) {
  const start = now() - WINDOW;
  const points = [...minutes.values()].filter((minute) => minute.ts >= start && minute[name] != null).map((minute) => [minute.ts, minute[name]]);
  points.sort(([a], [b]) => a - b);
  if (points.length < 3 || points.at(-1)[0] - points[0][0] < 300) return "";
  const values = points.map(([, value]) => value);
  let low = Math.min(...values);
  let high = Math.max(...values);
  const range = Math.max(high - low, least, 0.12 * (most === Infinity ? high : 0));
  low = Math.max(0, Math.min((low + high - range) / 2, most - range));
  high = low + range;
  const place = ([ts, value]) => [((ts - start) / WINDOW) * (WIDTH - 4), HEIGHT - 4 - ((value - low) / (high - low)) * (HEIGHT - 8)];
  const parts = pieces(points, 180)
    .filter((piece) => piece.length > 1)
    .map((piece) => piece.map(place));
  const paths = parts.map(curve);
  const [x, y] = place(points.at(-1));
  return `<svg class="tile-chart" viewBox="0 0 ${WIDTH} ${HEIGHT}" preserveAspectRatio="none" aria-hidden="true">
    <linearGradient id="fade-${name}" x2="0" y2="1"><stop stop-color="currentColor" stop-opacity=".3"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient>
    <path fill="url(#fade-${name})" d="${paths.map((path, i) => areaUnder(path, parts[i], HEIGHT)).join("")}"/><path class="stroke" d="${paths.join("")}"/>
    ${now() - points.at(-1)[0] < 150 ? `<path class="end" d="M${x.toFixed(1)},${y.toFixed(1)}h0"/>` : ""}</svg>`;
}

/* ---------- the tiles ---------- */

const tile = (name, { title, value, unit, note, bar = "", more, chart = "", tone = "" }) =>
  `<div class="tile panel" data-key="tile-${name}" tabindex="0"><div class="tile-title">${title}</div>
    <div class="tile-value"><b class="num ${tone}">${value}</b><small>${unit}</small></div><div class="tile-note clip">${note}</div>${bar}
    <div class="tile-more" role="tooltip">${more.join("")}</div>${chart}</div>`;

const popHead = (text) => `<div class="pop-head">${text}</div>`;
const popNote = (text) => `<div class="pop-note">${text}</div>`;
const byLine = (counts, write) => [...lines.keys()].filter((line) => counts.get(line)).map((line) => popRow(lineTag(line), write(counts.get(line))));

function memoryTile(gpus) {
  const memory = memoryOf(gpus.map(({ gpu }) => gpu));
  const whole = (value) => Math.round(value) + " GiB";
  return {
    title: t("VRAM · Ours"),
    value: Math.round(memory.own),
    unit: `/ ${whole(memory.total)}`,
    note: t("Others {0} · free {1} GiB", Math.round(memory.other), Math.round(memory.free)),
    bar: memoryBar(memory),
    more: [
      popHead(t("Ours, by line")),
      ...byLine(memory.lines, whole),
      popRow(t("Others"), whole(memory.other)),
      popRow(t("Free"), whole(memory.free)),
      popNote(
        t("All GPUs, also those that are lent or off, and the rented ones that are on. Who uses the memory is measured per process, or estimated from what the jobs asked for."),
      ),
    ],
    chart: chart("own_gib", 40),
  };
}

function utilTile(gpus) {
  const known = gpus.map(({ gpu }) => gpu).filter((gpu) => gpu.util != null);
  const mean = utilOf(known);
  const busy = known.filter((gpu) => gpu.util >= 50).length;
  const machines = Object.values(state.live.machines).filter((machine) => machine.ok && machine.cpu_cores && machine.cpu_busy_pct != null);
  const cores = machines.reduce((sum, machine) => sum + machine.cpu_cores, 0);
  const used = machines.reduce((sum, machine) => sum + (machine.cpu_busy_pct / 100) * machine.cpu_cores, 0);
  const cpu = cores ? used / cores : null;
  return {
    title: t("GPU Utilization"),
    value: mean == null ? "—" : mean.toFixed(1),
    unit: "%",
    note: t("≥50%: {0} / {1} · CPU {2}", busy, known.length, percent(cpu)),
    more: [
      popRow(t("GPU, mean of 10 seconds"), mean == null ? "—" : mean.toFixed(1) + "%"),
      popRow(t("GPUs at 50% or more"), `${busy} / ${known.length}`),
      popRow(t("CPU, weighted by cores"), percent(cpu, 1)),
      popRow(t("CPU cores used / total"), `${Math.round(used)} / ${Math.round(cores)}`),
      popNote(t("Includes what others run.")),
    ],
    chart: chart("pool_util", 25, 100),
  };
}

/** How long a GPU has been idle, as far as the last hour tells. */
function idleFor({ name, gpu }) {
  const steps = historyOf(name, gpu.i);
  const busy = steps.findLastIndex((step) => step.util >= 15 || step.own >= 0.5);
  return (busy < 0 ? "≥ " : "") + span(now() - (steps[busy + 1]?.ts ?? now()));
}

function idleTile(gpus) {
  const owned = gpus.filter(({ machine }) => !machine.cloud);
  const usable = owned.filter(({ gpu }) => gpu.access === "use");
  const idle = owned.filter(({ gpu }) => gpu.idle);
  const free = (gpu) => Math.max(0, Math.round(gpu.total - gpu.used));
  const rows = idle.map((row) =>
    popRow(`${esc(machineLabel(row.name))} GPU${row.gpu.i}`, t("{0} GiB free · {1}", free(row.gpu), idleFor(row))),
  );
  return {
    title: t("Idle GPUs"),
    value: idle.length,
    unit: t("/ {0} GPUs", owned.length),
    note: t("Largest free block {0} GiB", Math.max(0, ...usable.map(({ gpu }) => free(gpu)))),
    more: [
      popRow(t("All / usable by us"), `${owned.length} / ${usable.length}`),
      popHead(t("Idle GPUs")),
      ...(rows.length ? rows : [popRow(t("No GPU is idle now"), "")]),
      popNote(t("Idle: x-sched may use it, nobody does, and at least 8 GiB or half of its memory is free.")),
    ],
    chart: chart("idle_cards", 4),
  };
}

function jobsTile() {
  const jobs = Object.values(state.live.machines).flatMap((machine) => machine.jobs);
  const counts = new Map();
  for (const { line } of jobs) counts.set(line, (counts.get(line) || 0) + 1);
  const { resource = 0, dependency = 0 } = state.snapshot?.waiting || {};
  return {
    title: t("Jobs"),
    value: jobs.length,
    unit: t("running"),
    note: t("{0} wait for resources · {1} for a job", resource, dependency),
    more: [
      popHead(t("Running, by line")),
      ...byLine(counts, String),
      popRow(t("Waiting for a GPU or CPU"), resource),
      popRow(t("Waiting for another job"), dependency),
    ],
    chart: chart("running", 8),
  };
}

function alertsTile() {
  const count = state.snapshot?.alerts.length ?? 0;
  const fresh = unread().length;
  return {
    title: t("Alerts"),
    value: count,
    tone: count ? "amber" : "",
    unit: t("in 24 hours"),
    note: fresh ? t("{0} unread · see Alerts at the top right", fresh) : count ? t("All of them read") : t("Nothing needs attention"),
    more: [popNote(t("What the scheduler and its guards found, such as jobs that fail again and again or leave their GPU idle."))],
    chart: chart("alerts", 8),
  };
}

function wasteTile() {
  const title = t("Wasted GPU·h (today)");
  const waste = state.snapshot?.waste;
  const idle = state.snapshot?.idle_today_h || 0;
  if (!waste) return { title, value: "—", unit: "h", note: t("Not counted yet"), more: [popRow(t("Idle GPUs"), hours(idle) + " h")] };
  const { fail_h, cancel_h, stack_h, gpu_h, stack_cov_h, stacked_h } = waste.total;
  const parts = (row) => t("Failed {0} · cancelled {1} · stacking {2}", hours(row.fail_h), hours(row.cancel_h), hours(row.stack_h));
  const families = waste.families.filter((row) => row.waste_h > 0).slice(0, 5);
  return {
    title,
    value: hours((fail_h || 0) + (cancel_h || 0) + (stack_h || 0) + idle),
    unit: "h",
    note: `${parts(waste.total)} · ${t("idle {0}", hours(idle))}`,
    more: [
      popHead(t("Job families that waste most")),
      ...families.map(
        (row) =>
          popRow(`<span class="mono" title="${esc(row.family)}">${esc(row.family)}</span>`, hours(row.waste_h) + " h") +
          `<div class="tile-family">${parts(row)} · ${t("used {0} · efficiency {1}", hours(row.gpu_h), percent(row.eff))}</div>`,
      ),
      ...(families.length ? [] : [popRow(t("Nothing failed or was cancelled today"), "")]),
      popRow(t("Idle GPUs"), hours(idle) + " h"),
      popRow(t("GPU·h used today"), hours(gpu_h) + " h"),
      popNote(
        t(
          "Failed: jobs that ended with an error or were lost. Cancelled: also those a sweep dropped. Stacking: what jobs lose by sharing a GPU, known for {0} of {1} shared GPU·h. Idle hours only count while the machines are watched.",
          hours(stack_cov_h),
          hours(stacked_h),
        ),
      ),
    ],
  };
}

export function drawKpis() {
  if (!state.live) return;
  const gpus = machineNames().flatMap((name) => {
    const machine = state.live.machines[name];
    return machine?.ok ? machine.gpus.map((gpu) => ({ name, machine, gpu })) : [];
  });
  const tiles = { memory: memoryTile(gpus), util: utilTile(gpus), idle: idleTile(gpus), jobs: jobsTile(), alerts: alertsTile(), waste: wasteTile() };
  minutes.set(Math.floor(now() / 60), {
    ts: now(),
    own_gib: tiles.memory.value,
    pool_util: utilOf(gpus.map(({ gpu }) => gpu)),
    idle_cards: tiles.idle.value,
    running: tiles.jobs.value,
    alerts: tiles.alerts.value,
  });
  for (const minute of minutes.keys()) if (minute < now() / 60 - 60) minutes.delete(minute);
  setHtml(byId("tiles"), Object.entries(tiles).map(([name, parts]) => tile(name, parts)).join(""));
}
