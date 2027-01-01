/* The queue: what runs, and what waits for a machine or for another job. */
import { machineColor, machineLabel, machineNames } from "./config.js";
import { byId, escapeHtml as esc, setHtml, setText } from "./dom.js";
import { dayTime, hourMinute, now, percent, span } from "./format.js";
import { t } from "./i18n.js";
import { issuerBadge, issuerOf } from "./issuer.js";
import { lineColor, lineName, lineTag } from "./lines.js";
import { bar } from "./parts.js";
import { refreshSnapshot, view } from "./snapshot.js";
import { state } from "./state.js";
import { slideTo } from "./switches.js";

const CATEGORIES = {
  running: [t("Running"), ["line", "job", "machine", "progress", "needs", "finish", "elapsed"]],
  resource: [t("Waiting for resources"), ["line", "job", "reason", "needs", "waited"]],
  dependency: [t("Waiting for a job"), ["line", "job", "parents", "needs", "start", "waited"]],
};
const PAGE = 50; // the server sends so many at once
const section = byId("section-queue");

const expanded = new Set(); // the names of the jobs, and the keys of the groups, that are open
const sorting = JSON.parse(localStorage.dash_qsort || "{}"); // category → { column, down }

/* ---------- what is known about a job ---------- */

const amount = (value) => String(+value.toFixed(1));
const waited = (job) => (job.submitted ? now() - job.submitted : null);
const elapsed = (job) => (job.t0 ? now() - job.t0 : null);

/** Seconds until a job that runs is done, as far as its progress tells. */
export const finishIn = (job) => (job?.prog?.eta_s == null ? null : Math.max(0, job.prog.eta_s - (now() - job.prog.ts)));

/** Seconds until all jobs are done that this one waits for. */
function startIn(job) {
  const running = new Map(Object.values(state.live.machines).flatMap((machine) => machine.jobs.map((row) => [row.name, row])));
  const times = job.after.map((name) => finishIn(running.get(name)));
  return times.length && times.every((time) => time != null) ? Math.max(...times) : null;
}

/* ---------- the columns ---------- */

const inTime = (seconds) => {
  if (seconds == null) return '<span class="dim">—</span>';
  return `<span title="${t("about {0}", hourMinute(now() + seconds))}">${seconds < 60 ? t("soon") : t("in {0}", span(seconds))}</span>`;
};

export function progress({ prog, line }) {
  if (!prog) return `<span class="dim" title="${t("This job does not report its progress")}">—</span>`;
  const age = now() - prog.ts;
  const late = age > 300 ? t("no news for {0}", span(age)) : "";
  const title = [prog.stage, `${prog.done} / ${prog.total}`, late].filter(Boolean).join(" · ");
  return `<span class="progress" title="${esc(title)}">${bar([{ key: "done", share: prog.pct / 100, color: lineColor(line) }])}<span class="num">${Math.round(prog.pct)}%</span></span>`;
}

function needs(job) {
  const title = Math.abs((job.gib_asked ?? job.gib) - job.gib) > 0.05 ? t("Books {0} GiB, as measured before; it asked for {1} GiB", amount(job.gib), amount(job.gib_asked)) : "";
  return `<span title="${title}">${job.gib ? `<b class="gib">${amount(job.gib)} GiB</b> · ` : ""}<b class="cpu">${amount(job.cpu || 1)} CPU</b></span>`;
}

const reasonOf = (job) => job.reason || t("Waiting for the scheduler");

/* `key` is what a click on the title sorts by. */
const COLUMNS = {
  line: { title: t("Line"), width: 136, html: (job) => lineTag(job.line), key: (job) => lineName(job.line) },
  job: {
    title: t("Job"),
    html: (job) => `<span class="mono" title="${esc(job.name)}">${esc(job.name)}</span>${issuerBadge(job)}`,
    key: (job) => job.name,
  },
  machine: {
    title: t("Machine"),
    width: 190,
    html: (job) => `<b style="color:${machineColor(job.machine)}">${esc(machineLabel(job.machine))}</b> · ${job.gpu ? "GPU" + job.gpu : "CPU"}`,
    key: (job) => `${machineLabel(job.machine)} ${job.gpu ?? "~"}`,
  },
  progress: { title: t("Progress"), width: 150, html: progress, key: (job) => job.prog?.pct },
  reason: { title: t("Reason"), html: (job) => `<span title="${esc(reasonOf(job))}">${esc(reasonOf(job))}</span>`, key: reasonOf },
  parents: {
    title: t("Waits for"),
    html: (job) => `<span class="mono" title="${esc(job.after.join("\n"))}">${esc(job.after.join(", ") || reasonOf(job))}</span>`,
    key: (job) => job.after.join(),
  },
  needs: { title: t("Needs"), width: 140, right: true, html: needs, key: (job) => 1000 * job.gib + (job.cpu || 1) },
  finish: { title: t("Done"), width: 96, right: true, html: (job) => inTime(finishIn(job)), key: finishIn },
  start: { title: t("Starts"), width: 96, right: true, html: (job) => inTime(startIn(job)), key: startIn },
  elapsed: { title: t("Running for"), width: 108, right: true, html: (job) => span(elapsed(job)), key: elapsed },
  waited: { title: t("Waited"), width: 108, right: true, html: (job) => span(waited(job)), key: waited },
};

const natural = new Intl.Collator("zh-CN", { numeric: true });

function sorted(rows) {
  const { column, down } = sorting[state.snapshot.category] || {};
  if (!COLUMNS[column]) return rows;
  const { key } = COLUMNS[column];
  const compare = (a, b) => (typeof a === "number" && typeof b === "number" ? a - b : natural.compare(a, b));
  return rows.toSorted((rowA, rowB) => {
    const [a, b] = [key(rowA), key(rowB)];
    if (a == null || b == null) return (a == null) - (b == null); // what is not known goes last
    return (down ? -1 : 1) * compare(a, b);
  });
}

/* ---------- the rows ---------- */

function details(job) {
  const { text } = issuerOf(job);
  const { prog } = job;
  const fields = [
    [t("Card"), esc(job.card)],
    [t("Submitted"), esc(text)],
    [t("Started"), job.t0 && dayTime(job.t0)],
    [t("Progress"), prog && `${prog.done.toLocaleString()} / ${prog.total.toLocaleString()} ${esc(prog.stage)}`],
    [t("Ends about"), finishIn(job) != null && dayTime(now() + finishIn(job))],
    [t("Efficiency"), job.eff != null && t("{0} of its best speed alone on a GPU", percent(job.eff))],
    [t("Waits for"), job.after?.map((name) => `<code>${esc(name)}</code>`).join(" ")],
    [t("Reason"), job.status === "resource" && esc(reasonOf(job))],
    [t("Can run on"), job.candidates && (esc(job.candidates.map(machineLabel).join(", ")) || t("Every machine"))],
  ];
  return fields.filter(([, value]) => value).map(([name, value]) => `<div><dt>${name}</dt><dd>${value}</dd></div>`).join("");
}

function row(job, columns) {
  const open = expanded.has(job.name);
  const cells = columns.map((name) => `<td class="clip${COLUMNS[name].right ? " num right" : ""}">${COLUMNS[name].html(job)}</td>`);
  const more = open ? `<tr class="job-more" data-key="more-${esc(job.name)}"><td colspan="${columns.length}"><dl>${details(job)}</dl></td></tr>` : "";
  return `<tr data-key="job-${esc(job.name)}" data-open="${esc(job.name)}" tabindex="0" aria-expanded="${open}">${cells.join("")}</tr>${more}`;
}

/** Jobs of the same card that wait for the same jobs share one row that opens to show them. */
function groupedRows(jobs, columns) {
  const groups = new Map();
  for (const job of jobs) {
    const key = `${job.card || job.line}|${job.after.join(",")}`;
    groups.set(key, [...(groups.get(key) || []), job]);
  }
  return [...groups].map(([key, members]) => {
    const count = state.snapshot.queue.groups[key] ?? members.length;
    if (count < 2) return members.map((job) => row(job, columns)).join("");
    const open = expanded.has(key);
    const [first] = members;
    const text = t("{0} jobs wait for {1}", `<b>${count}</b>`, `<span class="mono">${esc(first.after.join(", "))}</span>`);
    const here = count > members.length ? ` <span class="dim">${t("{0} on this page", members.length)}</span>` : "";
    return `<tr class="job-group" data-key="group-${esc(key)}" data-open="${esc(key)}" tabindex="0" aria-expanded="${open}"><td class="clip" colspan="${columns.length}">
      ${lineTag(first.line)}${first.card && " · " + esc(first.card)} · ${text}${here}</td></tr>${open ? members.map((job) => row(job, columns)).join("") : ""}`;
  });
}

const header = (name) => {
  const { title, right } = COLUMNS[name];
  const { column, down } = sorting[state.snapshot.category] || {};
  const order = column !== name ? "none" : down ? "descending" : "ascending";
  return `<th class="${right ? "right" : ""}" aria-sort="${order}"><button type="button" data-sort="${name}">${title}<i>${{ none: "↕", ascending: "▲", descending: "▼" }[order]}</i></button></th>`;
};

export function drawQueue() {
  if (!state.snapshot || !state.live) return;
  const { rows: found, counts, total, offset } = state.snapshot.queue;
  const { resource = 0, dependency = 0 } = state.snapshot.waiting;
  setText(byId("queue-count"), t("{0} waiting: {1} for resources, {2} for a job", resource + dependency, resource, dependency));
  setHtml(
    byId("queue-categories"),
    Object.entries(CATEGORIES)
      .map(([name, [title]]) => `<button type="button" data-category="${name}" aria-pressed="${name === view.category}">${title} <b class="num">${counts[name] || 0}</b></button>`)
      .join(""),
  );
  slideTo(byId("queue-categories"));
  const option = (value, label) => `<option value="${esc(value)}"${value === view.machine ? " selected" : ""}>${esc(label)}</option>`;
  setHtml(byId("queue-machine"), option("all", t("All machines")) + machineNames().map((name) => option(name, machineLabel(name))).join(""));

  const { category } = state.snapshot;
  const [, columns] = CATEGORIES[category];
  const jobs = sorted(found);
  const rows = category === "dependency" ? groupedRows(jobs, columns) : jobs.map((job) => row(job, columns));
  const page = (to, label) => `<button type="button" class="btn" data-offset="${to}"${to < 0 || to >= total ? " disabled" : ""}>${label}</button>`;
  setHtml(
    byId("queue"),
    jobs.length
      ? `<table><colgroup>${columns.map((name) => `<col${COLUMNS[name].width ? ` style="width:${COLUMNS[name].width}px"` : ""}>`).join("")}</colgroup>
          <thead><tr>${columns.map(header).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>
          ${total > PAGE ? `<div class="pager">${page(offset - PAGE, t("Previous"))}<span class="num">${offset + 1}–${Math.min(total, offset + PAGE)} / ${total}</span>${page(offset + PAGE, t("Next"))}</div>` : ""}`
      : `<div class="empty">${t("No jobs here")}</div>`,
  );
}

/* ---------- controls ---------- */

async function choose(change) {
  Object.assign(view, { offset: 0, ...change });
  localStorage.dash_queue_category = view.category;
  localStorage.dash_queue_machine = view.machine;
  await refreshSnapshot();
  drawQueue();
}

/** Show the jobs that wait for a machine. */
export function showQueueOf(machine) {
  location.hash = "overview";
  section.open = true;
  choose({ category: "resource", machine }).then(() => section.scrollIntoView({ behavior: "smooth" }));
}

function toggle(key) {
  if (!expanded.delete(key)) expanded.add(key);
  drawQueue();
}

section.addEventListener("click", ({ target }) => {
  const { category, sort, offset, open } = target.closest("[data-category], [data-sort], [data-offset], [data-open]")?.dataset || {};
  if (category) choose({ category });
  else if (offset) choose({ offset: +offset });
  else if (open) toggle(open);
  else if (sort) {
    const before = sorting[state.snapshot.category];
    sorting[state.snapshot.category] = { column: sort, down: before?.column === sort && !before.down };
    localStorage.dash_qsort = JSON.stringify(sorting);
    drawQueue();
  }
});
section.addEventListener("keydown", ({ key, target }) => {
  if (key === "Enter" && target.dataset.open) toggle(target.dataset.open);
});
byId("queue-machine").addEventListener("change", ({ target }) => choose({ machine: target.value }));
