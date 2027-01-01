/* The cards of the overview: one for each machine, with its GPUs, CPU, memory and disk. */
import { config, machineColor, machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml, setText } from "./dom.js";
import { gib, now, span } from "./format.js";
import { hardwareOf, jobsOn, memoryOf, othersOn } from "./gpu.js";
import { t } from "./i18n.js";
import { lineColor, lineName, lines, lineTag } from "./lines.js";
import { historyOf } from "./live.js";
import { bar, memoryBar } from "./parts.js";
import { areaUnder, pieces, straight } from "./sparkline.js";
import { state } from "./state.js";

const LOOKS = {
  busy: t("In use"),
  idle: t("Idle"),
  lent: t("Lent"),
  off: t("Off"),
  booting: t("Starting"),
  stopped: t("Stopped"),
};

/* ---------- a GPU ---------- */

const WINDOW = 1800;
const WIDTH = 120;
const HEIGHT = 22;

/** How busy a GPU was in the last half hour. */
function chart(machine, index) {
  const start = now() - WINDOW;
  const place = ([ts, util]) => [((ts - start) / WINDOW) * WIDTH, HEIGHT - 1 - ((HEIGHT - 2) * util) / 100];
  const points = historyOf(machine, index).filter(({ ts }) => ts >= start);
  const parts = pieces(points.map(({ ts, util }) => [ts, util]), 300).map((piece) => piece.map(place));
  const paths = parts.map(straight);
  return `<svg class="gpu-chart" viewBox="0 0 ${WIDTH} ${HEIGHT}" preserveAspectRatio="none" aria-hidden="true">
    <path class="area" d="${paths.map((path, i) => areaUnder(path, parts[i], HEIGHT)).join("")}"/><path class="stroke" d="${paths.join("")}"/></svg>`;
}

function memoryTip(machine, gpu) {
  const jobs = jobsOn(machine, gpu.i).map((job) => `${lineName(job.line)} · ${job.name} · ${gib(job.gib)}`);
  const users = othersOn(gpu).map(({ user, gib: used, count, commands }) =>
    t("{0} · {1} · {2} processes ({3})", user, gib(used), count, [...commands].slice(0, 2).join(", ")),
  );
  return [t("Ours {0}", gib(gpu.own)), ...jobs, t("Others {0}", gib(gpu.other)), ...users, t("Free {0}", gib(gpu.total - gpu.used))].join("\n");
}

function memoryNumbers(machine, gpu) {
  const memory = memoryOf([gpu]);
  const [most] = [...memory.lines].sort(([, a], [, b]) => b - a);
  return `${memoryBar(memory)}<span class="gpu-memory num" data-tip="${esc(memoryTip(machine, gpu))}">
    <span${gpu.own < 0.5 ? ' class="dim"' : ""}><i style="--c:${most ? lineColor(most[0]) : "var(--accent)"}"></i>${gpu.exact ? "" : "≈"}${Math.round(gpu.own)}</span>
    <span><i class="others"></i>${Math.round(gpu.other)}</span><span><i class="free"></i>${Math.round(memory.free)}</span><small>GiB</small></span>`;
}

/** `holder` says who has the GPU, and `below` is a line under the numbers. */
function gpuTile(name, { index, look, holder = "", util = "—", mark = "", body, below = "" }) {
  const label = `${machineLabel(name)} GPU${index} · ${LOOKS[look]}`;
  return `<button type="button" class="gpu ${look}" data-key="gpu-${esc(name)}-${index}" data-machine="${esc(name)}" data-gpu="${index}" aria-label="${esc(label)}">
    <span class="gpu-head"><span class="num" title="${esc(label)}">GPU${index}</span><span class="gpu-holder clip" title="${esc(holder)}">${esc(holder)}</span><b class="num ${mark}">${util}</b></span>
    ${body}${below && `<span class="gpu-below clip">${esc(below)}</span>`}</button>`;
}

const utilText = (gpu) => (gpu.util == null ? "—" : Math.round(gpu.util) + "%");

function ownGpu(name, machine, gpu) {
  const [other, ...more] = othersOn(gpu);
  const wasted = gpu.own > 0.5 && gpu.util < 30;
  return gpuTile(name, {
    index: gpu.i,
    look: gpu.access !== "use" ? gpu.access : gpu.idle ? "idle" : "busy",
    holder: other ? other.user + (more.length ? ` +${more.length}` : "") : "",
    util: utilText(gpu),
    mark: gpu.util == null ? "" : wasted ? "low" : gpu.util < 5 ? "dim" : "",
    body: chart(name, gpu.i) + memoryNumbers(machine, gpu),
  });
}

function rentedGpu(name, machine, gpu) {
  const jobs = jobsOn(machine, gpu.i);
  return gpuTile(name, {
    index: gpu.i,
    look: gpu.booting ? "booting" : jobs.length ? "busy" : "idle",
    holder: jobs.map((job) => `${lineName(job.line)} · ${job.name}`).join(", ") || (gpu.booting ? LOOKS.booting : t("Waits for a job")),
    util: utilText(gpu),
    body: chart(name, gpu.i) + memoryNumbers(machine, gpu),
    below: `${gpu.name} · ${span(now() - gpu.since)}`,
  });
}

const stoppedGpu = (name, gpu) =>
  gpuTile(name, { index: gpu.i, look: "stopped", holder: LOOKS.stopped, body: `<span class="gpu-below">${esc(t("Starts when a job needs it · {0}", gpu.name))}</span>` });

/* ---------- the machine ---------- */

const short = (value) => (value >= 100 || Number.isInteger(value) ? Math.round(value) : value.toFixed(value < 10 ? 1 : 0));

/** A bar for what the machine has of something: `ours` is left out if it is not known. */
export function meter(name, { total, used, ours, unit, write = short, title = "" }) {
  if (!total || used == null) return `<div class="meter"><div class="meter-head"><span>${name}</span><b class="num">—</b></div>${bar([])}</div>`;
  const mine = Math.min(ours || 0, used);
  const legend = [
    ours != null && ["ours", t("Ours"), mine],
    ["others", ours == null ? t("Used") : t("Other"), used - mine],
    ["free", t("Free"), Math.max(0, total - used)],
  ].filter(Boolean);
  const parts = [
    { key: "ours", share: mine / total, color: "var(--accent)" },
    { key: "others", share: (used - mine) / total, color: "var(--stripes)" },
  ];
  return `<div class="meter" title="${esc(title)}"><div class="meter-head"><span>${name}</span><b class="num clip">${write(used)} / ${write(total)}${unit}</b></div>${bar(parts)}
    <div class="meter-legend">${legend.map(([kind, label, value]) => `<span><i class="${kind}"></i>${label} <b>${write(value)}</b></span>`).join("")}</div></div>`;
}

/** CPU, memory and the fullest disk of a machine. */
export function meters(machine) {
  const cores = machine.cpu_cores;
  const gigabytes = (value) => (value >= 1000 ? (value / 1024).toFixed(1) + "T" : Math.round(value) + "G");
  const disks = machine.disks.toSorted((a, b) => a.free_gb / a.total_gb - b.free_gb / b.total_gb);
  const [disk] = disks;
  return [
    meter("CPU", { total: cores, used: machine.cpu_busy_pct == null ? null : (machine.cpu_busy_pct / 100) * cores, ours: machine.cpu_own_cores, unit: t(" cores") }),
    meter(t("RAM"), {
      total: machine.mem_total_gb,
      used: machine.mem_avail_gb == null ? null : machine.mem_total_gb - machine.mem_avail_gb,
      ours: machine.mem_own_gb,
      unit: " G",
      write: Math.round,
    }),
    disk &&
      meter(t("Disk"), {
        total: disk.total_gb,
        used: disk.total_gb - disk.free_gb,
        unit: "",
        write: gigabytes,
        title: disks.map(({ path, free_gb, total_gb }) => t("{0}: {1} free of {2}", path, gigabytes(free_gb), gigabytes(total_gb))).join("\n"),
      }),
  ]
    .filter(Boolean)
    .join("");
}

/** What is rented now, and what it may still cost. */
export function cloudMeters(machine) {
  const slots = machine.gpus.length + machine.stopped.length;
  const line = (name, value) => `<div class="meter-head"><span>${name}</span><b class="num">${value}</b></div>`;
  return `<div class="meter">${line(t("Sessions"), t("{0} / {1} slots", machine.gpus.length, slots))}${bar([{ key: "on", share: machine.gpus.length / slots, color: "var(--others)" }])}</div>
    ${machine.balance_cu == null ? "" : `<div class="meter">${line(t("Balance"), machine.balance_cu.toFixed(2) + " CU")}</div>`}`;
}

const chipOf = (name, machine) => {
  if (machine.cloud) return t("On demand");
  if (name === config.roles.local) return t("Local");
  return config.machines[name]?.own_whole ? t("Owned") : t("Shared");
};

const number = (label, value) => (value == null ? label : `${label} <b class="num">${value}</b>`);
const foot = (name, buttons, numbers) =>
  `<footer>${buttons.map(([view, label, value]) => `<button type="button" data-machine="${esc(name)}" data-view="${view}">${number(label, value)}</button>`).join("")}
    <span>${numbers.map(([label, value]) => number(label, value)).join(" · ")}</span></footer>`;

function card(name) {
  const machine = state.live.machines[name];
  const silent = !machine || !machine.ok;
  const head = `<header><b>${esc(machineLabel(name))}</b><span class="machine-hardware">${esc(hardwareOf([...(machine?.gpus || []), ...(machine?.stopped || [])]))}</span>
    ${silent ? `<span class="chip offline">${machine ? t("No contact for {0}", span(now() - machine.ts)) : t("No data yet")}</span>` : ""}
    <span class="chip">${machine ? chipOf(name, machine) : ""}</span></header>`;
  let body = "";
  if (machine?.cloud) {
    const tiles = [...machine.gpus.map((gpu) => [gpu.i, rentedGpu(name, machine, gpu)]), ...machine.stopped.map((gpu) => [gpu.i, stoppedGpu(name, gpu)])];
    const idle = machine.gpus.filter((gpu) => !gpu.booting && !jobsOn(machine, gpu.i).length).length;
    body = `<div class="gpus">${tiles.sort(([a], [b]) => a - b).map(([, tile]) => tile).join("")}</div><div class="meters">${cloudMeters(machine)}</div>${foot(
      name,
      [["jobs", t("Sessions"), machine.gpus.length], ["hour", t("Last hour")]],
      [[t("idle"), idle], [t("stopped"), machine.stopped.length]],
    )}`;
  } else if (machine) {
    const idle = machine.gpus.filter((gpu) => gpu.idle).length;
    body = `<div class="gpus">${machine.gpus.map((gpu) => ownGpu(name, machine, gpu)).join("")}</div><div class="meters">${meters(machine)}</div>${foot(
      name,
      [["jobs", t("Jobs"), machine.jobs.length], ["hour", t("Last hour")], ["resources", t("Resources")]],
      [[t("idle GPUs"), idle]],
    )}`;
  }
  return `<article class="machine panel${silent ? " silent" : ""}" id="machine-${esc(name)}" style="--machine:${machineColor(name)}">${head}${body}</article>`;
}

/* ---------- the section ---------- */

/** The lines that have a job or memory now, and whether anyone else uses a GPU. */
function legend() {
  const machines = Object.values(state.live.machines);
  const memory = memoryOf(machines.flatMap((machine) => machine.gpus));
  const active = new Set([...machines.flatMap((machine) => machine.jobs.map((job) => job.line)), ...memory.lines.keys()]);
  const tags = [...lines.keys()].filter((line) => active.has(line)).map((line) => lineTag(line));
  if (memory.other > 0.25) tags.push(`<span class="line" style="--c:var(--others)">${t("Others")}</span>`);
  return tags.join("");
}

export function drawMachines() {
  if (!state.live) return;
  setText(byId("machine-count"), t("{0} hosts", machineNames().length));
  setHtml(byId("machine-legend"), legend());
  setHtml(byId("machines"), machineNames().map(card).join(""));
}
