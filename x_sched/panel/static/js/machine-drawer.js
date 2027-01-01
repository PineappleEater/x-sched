/* The drawer with more about a machine, or about one of its GPUs. Every element with `data-machine` opens it. */
import { timeTicks } from "./axis.js";
import { computeMeter } from "./compute.js";
import { machineColor, machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml } from "./dom.js";
import { closeDrawer, isOpen, openDrawer } from "./drawer.js";
import { gib, now, percent, span } from "./format.js";
import { gpusOf, hardwareOf, jobsOn, memoryOf, modelName, othersOn, utilOf } from "./gpu.js";
import { t } from "./i18n.js";
import { issuerBadge } from "./issuer.js";
import { lineTag } from "./lines.js";
import { historyOf } from "./live.js";
import { cloudMeters, meters } from "./machines.js";
import { finishIn, progress, showQueueOf } from "./queue.js";
import { ACCESS_NAMES, setAccess } from "./policy.js";
import { areaUnder, pieces, straight } from "./sparkline.js";
import { state } from "./state.js";
import { slideTo } from "./switches.js";

const ID = "machine-drawer";
const VIEWS = { jobs: [t("Jobs"), jobs], hour: [t("Last hour"), lastHour], resources: [t("Resources"), resources], speed: [t("Throughput"), speed] };

const shown = { machine: "", gpu: "", view: "jobs" }; // gpu: "" for the whole machine

/* ---------- jobs ---------- */

function jobRow(job) {
  const left = finishIn(job);
  return `<li data-key="${esc(job.name)}"><div><span class="mono clip" title="${esc(job.name)}">${esc(job.name)}</span><span>${lineTag(job.line)}${issuerBadge(job)}</span></div>
    ${progress(job)}<span class="num">${left == null ? "—" : t("{0} left", span(left))}</span><span class="num">${job.gib ? gib(job.gib, 0) : `${job.cpu || 1} CPU`}</span></li>`;
}

function jobs(machine, gpus) {
  const groups = gpus.map((gpu) => [`GPU${gpu.i}`, jobsOn(machine, gpu.i)]);
  if (!shown.gpu) groups.push(["CPU", machine.jobs.filter((job) => !job.gpu)]);
  const busy = groups.filter(([, list]) => list.length);
  return busy.map(([name, list]) => `<h3>${name} · ${list.length}</h3><ul class="drawer-jobs">${list.map(jobRow).join("")}</ul>`).join("") || `<div class="empty">${t("None of our jobs runs here")}</div>`;
}

/* ---------- the last hour ---------- */

const WIDTH = 520;

/** How busy a GPU was (the line), and which part of its memory we and others used (the areas). All are shares of the whole. */
function hourChart(gpu, height) {
  const end = now();
  const axis = shown.gpu ? 18 : 0;
  const bottom = height - axis;
  const x = (ts) => ((ts - end + 3600) / 3600) * WIDTH;
  const y = (share) => bottom - 1 - Math.min(1, share) * (bottom - 2);
  const parts = pieces(historyOf(shown.machine, gpu.i).map((step) => [step.ts, step]), 300);
  const draw = (share) => parts.map((part) => part.map(([ts, step]) => [x(ts), y(share(step))]));
  const area = (name, share) => `<path class="${name}" d="${draw(share).map((points) => areaUnder(straight(points), points, bottom)).join("")}"/>`;
  const ticks = axis ? timeTicks(end - 3500, end - 100, 6).map(({ ts, text }) => `<text x="${x(ts)}" y="${height - 4}" text-anchor="middle">${text}</text>`) : [];
  return `<svg class="hour-chart" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-label="GPU${gpu.i}">${area("other", (step) => (step.own + step.other) / step.total)}${area("own", (step) => step.own / step.total)}
    <path class="util" d="${draw((step) => step.util / 100).map(straight).join("")}"/><g class="axis">${ticks.join("")}</g></svg>`;
}

function lastHour(_, gpus) {
  const legend = [["util", t("Utilization")], ["own", t("Our memory")], ["other", t("Memory of others")]];
  const charts = gpus.map((gpu) => `<div class="hour" data-key="hour-${gpu.i}"><div class="meter-head"><span>GPU${gpu.i}</span><b class="num">${utilText(gpu.util)} · ${gib(gpu.used, 0)}</b></div>${hourChart(gpu, shown.gpu ? 180 : 54)}</div>`);
  return `<div class="hour-legend">${legend.map(([name, text]) => `<span><i class="${name}"></i>${text}</span>`).join("")}</div>${charts.join("")}`;
}

/* ---------- resources ---------- */

const facts = (rows) => `<dl class="facts">${rows.filter(Boolean).map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`).join("")}</dl>`;

function resources(machine, gpus) {
  const memory = memoryOf(gpus);
  const [gpu] = gpus;
  const rows = [
    [t("VRAM, ours / others"), `${gib(memory.own)} / ${gib(memory.other)}`],
    [t("VRAM, free / all"), `${gib(memory.free)} / ${gib(memory.total)}`],
    [t("Shares of the VRAM"), gpus.every((gpu) => gpu.exact) ? t("measured per process") : t("estimated from what the jobs asked for")],
    ...(shown.gpu ? othersOn(gpu).map(({ user, gib: used, commands }) => [esc(user), `${gib(used)} · ${esc([...commands].join(", "))}`]) : []),
    shown.gpu && gpu.temp != null && [t("Temperature"), `${gpu.temp} °C`],
    shown.gpu && gpu.note && [t("Note"), esc(gpu.note)],
    !shown.gpu && machine.load1 != null && [t("CPU load / cores"), `${machine.load1.toFixed(1)} / ${machine.cpu_cores}`],
    [t("Last message"), t("{0} ago", span(now() - machine.ts))],
  ];
  const compute = shown.gpu ? "" : gpus.map((gpu) => computeMeter([gpu], `GPU${gpu.i} · ${esc(modelName(gpu.name))}`)).join("");
  return `${facts(rows)}<button type="button" class="btn" data-queue>${t("Jobs that wait for this machine")}</button>${compute && `<h3>${t("Compute of each GPU")}</h3>${compute}`}${shown.gpu ? "" : oldProcesses(machine)}`;
}

/** Processes of the user that hang in the kernel, or that still compute although what has started them is gone. */
function oldProcesses(machine) {
  const rows = (machine.old_processes || []).map(({ pid, cmd, comm, kind, age_s, cpu_pct, d_duration_s }) => [
    `<span class="mono" title="${esc(cmd || comm)}">${pid} ${esc(cmd || comm)}</span>`,
    kind === "d_state" ? t("hangs for {0}", span(d_duration_s)) : t("{0}% CPU, started {1} ago", Math.round(cpu_pct), span(age_s)),
  ]);
  return rows.length ? `<h3>${t("Old processes")}</h3>${facts(rows)}<p>${t("They hang in the kernel, or compute on without a job or a login. x-sched only reports them.")}</p>` : "";
}

/* ---------- throughput ---------- */

const perHour = (rate) => (rate == null ? "—" : (3600 * rate).toLocaleString("en-US", { maximumFractionDigits: rate < 0.03 ? 1 : 0 }));

/** The jobs of a family on one GPU share a row, because the sum of their speeds is what counts. */
function speedRows(machine, gpu) {
  const families = new Map();
  for (const job of jobsOn(machine, gpu.i)) families.set(job.family, [...(families.get(job.family) || []), job]);
  return [...families].map(([family, jobs]) => {
    const rates = jobs.map((job) => job.rate).filter((rate) => rate != null);
    const sum = rates.length === jobs.length ? rates.reduce((a, b) => a + b, 0) : null;
    return `<tr><td>GPU${gpu.i}</td><td class="mono clip" title="${esc(family)}">${esc(family)}</td><td class="num">${jobs.length}</td><td class="num">${perHour(sum)}</td><td class="num">${percent(jobs[0].eff)}</td></tr>`;
  });
}

function speed(machine, gpus) {
  const rows = gpus.flatMap((gpu) => speedRows(machine, gpu));
  const tiers = new Set(gpus.map((gpu) => gpu.tier));
  const families = new Set(machine.jobs.map((job) => job.family));
  const measured = (state.snapshot?.throughput || []).filter(({ family, tier }) => tiers.has(tier) && (!shown.gpu || families.has(family)));
  const stacks = measured.map(({ family, by_n }) => {
    const cells = Object.entries(by_n).map(([n, rate]) => {
      const before = (n - 1) * by_n[n - 1];
      const gain = before ? (n * rate) / before - 1 : null; // over one job less on the GPU
      return `<span>${n} × <b class="num">${perHour(n * rate)}</b>${gain == null ? "" : ` <i class="${gain >= 0.15 ? "more" : "dim"}">${gain < 0 ? "" : "+"}${percent(gain)}</i>`}</span>`;
    });
    return `<tr><td class="mono clip" title="${esc(family)}">${esc(family)}</td><td class="stack">${cells.join("")}</td></tr>`;
  });
  const table = (head, body) => `<table class="speed"><thead><tr>${head.map((text) => `<th>${text}</th>`).join("")}</tr></thead><tbody>${body.join("")}</tbody></table>`;
  return `<h3>${t("Now, in steps per hour")}</h3>
    ${rows.length ? table(["GPU", t("Job family"), t("Jobs"), t("All together"), t("Efficiency")], rows) : `<div class="empty">${t("No job here reports its progress")}</div>`}
    ${stacks.length ? `<h3>${t("Measured for each number of jobs on one GPU")}</h3>${table([t("Job family"), t("Steps per hour of the whole GPU")], stacks)}` : ""}
    <p>${t("A step is whatever a job counts in its progress, so families cannot be compared with each other. Another large job joins a busy GPU only if the GPU then gets clearly more done, by default 15%.")}</p>`;
}

/* ---------- the drawer ---------- */

const utilText = (util) => (util == null ? "—" : Math.round(util) + "%");

const tab = (data, on, text) => `<button type="button" ${data} aria-pressed="${on}">${text}</button>`;

export function drawMachineDrawer() {
  if (!isOpen(ID)) return;
  const machine = state.live.machines[shown.machine];
  if (!machine) return closeDrawer();
  if (shown.gpu && !machine.gpus.some((gpu) => gpu.i === shown.gpu)) shown.gpu = ""; // a rented GPU that was given back
  const gpus = shown.gpu ? machine.gpus.filter((gpu) => gpu.i === shown.gpu) : machine.gpus;
  const about = shown.gpu
    ? [modelName(gpus[0].name), gib(gpus[0].total, 0)]
    : [hardwareOf([...machine.gpus, ...(machine.stopped || [])]), machine.ok ? t("{0} jobs", machine.jobs.length) : t("No contact for {0}", span(now() - machine.ts))];
  const dots = machineNames().filter((name) => state.live.machines[name]).map((name) => `<button type="button" data-show-machine="${esc(name)}" aria-label="${esc(machineLabel(name))}" title="${esc(machineLabel(name))}" aria-pressed="${name === shown.machine}" style="--c:${machineColor(name)}"></button>`);
  const access = shown.gpu && !machine.cloud ? `<div class="seg" data-key="access">${Object.entries(ACCESS_NAMES).map(([name, text]) => tab(`data-access="${name}"`, name === gpus[0].access, text)).join("")}</div>` : "";
  const [, content] = VIEWS[shown.view];
  const views = Object.entries(VIEWS).map(([name, [text]]) => tab(`data-view="${name}"`, name === shown.view, name === "jobs" ? `${text} ${jobCount(machine)}` : text));
  setHtml(
    byId(ID),
    `<header style="--c:${machineColor(shown.machine)}"><div><h2 id="machine-title">${esc(machineLabel(shown.machine))}${shown.gpu && ` · GPU${shown.gpu}`}</h2><small>${esc(about.filter(Boolean).join(" · "))}</small></div>
      <div class="machine-dots">${dots.join("")}</div><button type="button" class="btn close" aria-label="${t("Close")}">×</button></header>
    <nav class="gpu-tabs">${[["", t("All"), utilOf(machine.gpus)], ...machine.gpus.map((gpu) => [gpu.i, `GPU${gpu.i}`, gpu.util])].map(([i, name, util]) => tab(`data-show-gpu="${i}"`, i === shown.gpu, `${name}<span class="num">${utilText(util)}</span>`)).join("")}</nav>
    <div class="drawer-body" data-key="body">${access}<div class="meters">${machine.cloud ? cloudMeters(machine) : meters(machine)}</div>
      ${computeMeter(gpus, t("Compute in use / peak"), true)}
      <div class="seg" data-key="views">${views.join("")}</div><div data-key="view-${shown.view}">${content(machine, gpus)}</div></div>`,
  );
  for (const seg of byId(ID).querySelectorAll(".seg")) slideTo(seg);
}

const jobCount = (machine) => (shown.gpu ? machine.jobs.filter((job) => gpusOf(job).includes(shown.gpu)) : machine.jobs).length;

function show(change) {
  Object.assign(shown, change);
  drawMachineDrawer();
}

byId(ID).addEventListener("click", ({ target }) => {
  const { showMachine, showGpu, view, access, queue } = target.closest("button")?.dataset || {};
  if (showMachine) show({ machine: showMachine, gpu: "" });
  else if (showGpu !== undefined) show({ gpu: showGpu });
  else if (view) show({ view });
  else if (access) setAccess(shown.machine, shown.gpu, access);
  else if (queue !== undefined) {
    closeDrawer();
    showQueueOf(shown.machine);
  }
});

document.addEventListener("click", ({ target }) => {
  const { machine, gpu = "", view = "jobs" } = target.closest("[data-machine]")?.dataset || {};
  if (!state.live?.machines[machine]) return;
  Object.assign(shown, { machine, gpu, view });
  openDrawer(ID, drawMachineDrawer);
});
