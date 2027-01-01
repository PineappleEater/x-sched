/* The Rules page: which GPUs x-sched may use on each machine, and how it shares them with other people.
   A change to one GPU is made at once. All others wait as edits until the visitor applies them. */
import { openAccessMenu } from "./access-menu.js";
import { machineColor, machineLabel, ruledMachines } from "./config.js";
import { byId, escapeHtml as esc, setHidden, setHtml, setText } from "./dom.js";
import { gib } from "./format.js";
import { hardwareOf, jobsOn, memoryOf, othersOn } from "./gpu.js";
import { t } from "./i18n.js";
import { lineName, lines, lineTag } from "./lines.js";
import { memoryBar } from "./parts.js";
import { ACCESS_NAMES, applyEdits, edit, edits, isEdited, isSending, loadPolicy, saved, wanted } from "./policy.js";
import { state } from "./state.js";
import { slideTo } from "./switches.js";

const MODES = { gentle: t("Gentle"), balanced: t("Balanced"), greedy: t("Greedy") };
const page = byId("page-rules");
const NO_YIELD = t("No yield");
const EMPTY_ONLY = t("Empty only");

/* ---------- what applies to a machine ---------- */

const machines = () => ruledMachines().filter((machine) => machine in state.policy.effective); // a new one is there a little later
const gpusOf = (machine) => state.live.machines[machine]?.gpus || [];
const usable = (machine) => gpusOf(machine).filter((gpu) => gpu.access === "use");
const modeOf = (machine) => wanted("machines", machine, "mode");
const baseGpus = (machine, read = wanted) => Math.min(read("machines", machine, "base_cards") ?? Infinity, usable(machine).length);

/** A setting of the chosen mode: what was typed, else what is in force, else the default. */
function valueOf(machine, setting, path) {
  if (isEdited(...path)) return wanted(...path) ?? state.policy.defaults[machine][modeOf(machine)][setting];
  return state.policy.effective[machine][modeOf(machine)][setting];
}

/* ---------- markup that the sections share ---------- */

/** The attributes of an element that changes the policy at a path. */
const changes = (path) => `data-path="${esc(JSON.stringify(path))}"`;
const mark = (...paths) => (paths.some((path) => isEdited(...path)) ? " edited" : "");

const numberInput = (path, { label, unit = "", value, placeholder = "", min, max, step }) =>
  `<label class="number${mark(path)}" data-key="${esc(path.join())}">${label} <input class="num" type="number" min="${min}" max="${max}" step="${step}" value="${value ?? ""}" placeholder="${placeholder}" ${changes(path)}>${unit && ` ${unit}`}</label>`;

const machineHead = (machine) => `<b class="rule-name" style="--c:${machineColor(machine)}">${esc(machineLabel(machine))}</b><small>${esc(saved("machines", machine, "note") || hardwareOf(gpusOf(machine)))}</small>`;

/* ---------- section 1: machines and GPUs ---------- */

function gpuButton(machine, gpu) {
  const counts = new Map();
  for (const { line } of jobsOn(state.live.machines[machine], gpu.i)) counts.set(line, (counts.get(line) || 0) + 1);
  const ours = [...counts].map(([line, count]) => `${lineName(line)} ${count}`).join(" · ");
  const holder = ours || othersOn(gpu).map(({ user }) => user).join(", ") || (gpu.util >= 15 ? t("In use") : t("Idle"));
  const util = gpu.util == null ? "—" : Math.round(gpu.util) + "%";
  const tip = [`GPU${gpu.i} · ${ACCESS_NAMES[gpu.access]}`, gpu.note, t("Ours {0}, others {1}, of {2}", gib(gpu.own), gib(gpu.other), gib(gpu.total, 0))];
  return `<button type="button" class="rule-gpu ${gpu.access}" data-access-of="${esc(machine)}" data-index="${gpu.i}" data-tip="${esc(tip.filter(Boolean).join("\n"))}">
    <span><b>GPU${gpu.i}</b><span class="num">${gpu.access === "use" ? util : ACCESS_NAMES[gpu.access]}</span></span><span class="clip">${esc(holder)}</span>${memoryBar(memoryOf([gpu]))}</button>`;
}

function modeButtons(machine) {
  const path = ["machines", machine, "mode"];
  const buttons = Object.entries(MODES).map(([mode, name]) => {
    const { gpu_cap_gib, gpu_margin_gib, share_util_pct } = state.policy.effective[machine][mode];
    const tip = t("Up to {0} GiB of a GPU\nKeeps {1} GiB free on it\nJoins others below {2}% utilization", gpu_cap_gib ?? "—", gpu_margin_gib, share_util_pct);
    return `<button type="button" ${changes(path)} data-value="${mode}" aria-pressed="${mode === modeOf(machine)}" data-tip="${esc(tip)}">${name}</button>`;
  });
  return `<div class="seg${mark(path)}" data-key="modes">${buttons.join("")}</div>`;
}

function machineRow(machine) {
  const input = (setting, label, min, max) => {
    const path = ["machines", machine, "tune", modeOf(machine), setting];
    return numberInput(path, { label, unit: "GiB", value: valueOf(machine, setting, path), min, max, step: 0.5 });
  };
  return `<div class="rule" id="rules-${esc(machine)}"><header>${machineHead(machine)}${modeButtons(machine)}</header>
    <div class="rule-gpus">${gpusOf(machine).map((gpu) => gpuButton(machine, gpu)).join("")}</div>
    <div class="rule-inputs">${input("gpu_cap_gib", t("Per GPU ≤"), 0.5, 1024)}${input("gpu_margin_gib", t("Keep free"), 0, 64)}</div></div>`;
}

function drawMachines() {
  const counts = { use: 0, lent: 0, off: 0 };
  for (const gpu of machines().flatMap(gpusOf)) counts[gpu.access] += 1;
  setText(byId("rules-count"), t("{0} usable · {1} lent · {2} off", counts.use, counts.lent, counts.off));
  setHtml(byId("rules-rows"), machines().map(machineRow).join(""));
}

/* ---------- section 2: sharing ---------- */

function baseControl(machine) {
  const path = ["machines", machine, "base_cards"];
  const total = usable(machine).length;
  const base = baseGpus(machine);
  let rank = 0;
  const pips = gpusOf(machine).map((gpu) => {
    if (gpu.access !== "use") {
      const tip = t("GPU{0} is {1} and does not count. Click to change that", gpu.i, ACCESS_NAMES[gpu.access].toLowerCase());
      return `<button type="button" class="pip ${gpu.access}" data-access-of="${esc(machine)}" data-index="${gpu.i}" data-tip="${esc(tip)}" aria-label="${esc(tip)}"></button>`;
    }
    rank += 1;
    const next = rank === base ? rank - 1 : rank; // a click on the last base GPU switches it off
    const label = t("Keep {0} GPUs", next);
    return `<button type="button" class="pip${rank <= base ? " on" : ""}" ${changes(path)} data-value="${next}" aria-label="${label}" data-tip="${label}"></button>`;
  });
  return `<div class="control${mark(path)}"><div><span>${t("Base GPUs")}</span><b class="num">${base} / ${total}</b></div><div class="pips">${pips.join("")}</div></div>`;
}

const slider = (path, { label, value, text, max, step, ends }) =>
  `<div class="control${mark(path)}"><div><span>${label}</span><b class="num">${text}</b></div>
    <input type="range" min="0" max="${max}" step="${step}" value="${value}" ${changes(path)} style="--part:${((100 * value) / max).toFixed(1)}%" aria-label="${label}"><div class="ends"><span>${ends[0]}</span><span>${ends[1]}</span></div></div>`;

const yieldText = (share) => (share == null ? NO_YIELD : Math.round(100 * share) + "%");

function sharingRow(machine) {
  const sharePath = ["mode_parameters", machine, modeOf(machine), "share_util_pct"];
  const share = valueOf(machine, "share_util_pct", sharePath);
  const yieldPath = ["machines", machine, "yield_mem_frac"];
  const yieldAt = wanted(...yieldPath);
  return `<div class="sharing" data-key="sharing-${esc(machine)}"><div>${machineHead(machine)}</div>${baseControl(machine)}
    ${slider(sharePath, { label: t("Join others"), value: share, text: share > 0 ? `≤ ${share}%` : EMPTY_ONLY, max: 100, step: 5, ends: [EMPTY_ONLY, "100%"] })}
    ${slider(yieldPath, { label: t("Yield"), value: yieldAt == null ? 101 : Math.round(100 * yieldAt), text: yieldText(yieldAt), max: 101, step: 1, ends: ["0%", NO_YIELD] })}</div>`;
}

const SHARING_HELP = `<div class="sharing help"><p></p>
  <p>${t("On filled GPUs our jobs stay, whoever else comes. Click a square to choose how many.")}</p>
  <p>${t("Start our jobs on a GPU that others use only while their utilization is below this.")}</p>
  <p>${t("On the other GPUs our newest jobs go back to the queue when others come and more than this part of the memory is used.")}</p></div>`;

const drawSharing = () => setHtml(byId("sharing-rows"), SHARING_HELP + machines().map(sharingRow).join(""));

/* ---------- section 3: limits ---------- */

const MANY = 6; // with more lines than this, those without jobs or a weight of their own are folded away
const filter = { all: false, text: "" };

function shownLines() {
  const running = new Map();
  for (const { jobs } of Object.values(state.live.machines)) for (const { line } of jobs) running.set(line, (running.get(line) || 0) + 1);
  const ids = new Set([...lines.keys(), ...Object.keys(state.policy.lines)]);
  ids.delete("other");
  const all = [...ids].map((id) => ({ id, name: lineName(id), jobs: running.get(id) || 0, special: (saved("lines", id, "weight") ?? 1) !== 1 || isEdited("lines", id, "weight") }));
  all.sort((a, b) => a.name.localeCompare(b.name)); // an order that stays, because somebody may be typing
  const text = filter.text.trim().toLowerCase();
  const shown = all.filter(({ id, name, jobs, special }) => (text ? name.toLowerCase().includes(text) || id.includes(text) : filter.all || all.length <= MANY || jobs || special));
  return { all, shown };
}

function drawLimits() {
  const caps = machines().map((machine) => {
    const path = ["machine_limits", machine, "gpu_gib"];
    return numberInput(path, { label: `<span class="rule-name" style="--c:${machineColor(machine)}">${esc(machineLabel(machine))}</span> ≤`, unit: "GiB", value: wanted(...path), placeholder: t("none"), min: 0.5, max: 1024, step: 0.5 });
  });
  const { all, shown } = shownLines();
  const weights = shown.map(({ id, name, jobs }) => {
    const path = ["lines", id, "weight"];
    const label = lineTag(id, name) + (jobs ? `<span class="chip num" title="${t("Running jobs")}">${jobs}</span>` : "");
    return numberInput(path, { label, value: wanted(...path) ?? 1, min: 0.1, max: 100, step: 0.1 });
  });
  const choice = (everything, text) => `<button type="button" data-lines="${everything ? "all" : "some"}" aria-pressed="${everything === filter.all}">${text}</button>`;
  const tools = `<div class="line-tools"><input id="line-filter" class="btn" type="search" value="${esc(filter.text)}" placeholder="${t("Filter lines")}">
    <div class="seg" data-key="line-seg">${choice(false, t("In use"))}${choice(true, t("All {0}", all.length))}</div></div>`;
  setHtml(
    byId("limit-rows"),
    `<div class="limit"><div><h3>${t("Memory of one GPU")}</h3><p>${t("No job and no mode gets beyond this.")}</p></div><div class="numbers">${caps.join("")}</div></div>
    <div class="limit"><div><h3>${t("Weight of the lines")}</h3><p>${t("Lines that want the same GPUs share them in this proportion. The default is 1.")}</p></div>
      <div>${all.length > MANY ? tools : ""}<div class="numbers">${weights.join("")}</div></div></div>`,
  );
}

/* ---------- the bar with the edits ---------- */

/** An edit in words: [whose setting, how to write a value, the value now] */
function describe([section, name, ...rest]) {
  const machine = machineLabel(name);
  const setting = rest.at(-1);
  const memory = (value) => (value == null ? t("default") : gib(value, 1));
  if (section === "lines") return [t("Weight of {0}", lineName(name)), String, saved(section, name, setting) ?? 1];
  if (section === "machine_limits") return [t("{0}: memory of one GPU", machine), (value) => (value == null ? t("no limit") : gib(value, 1)), saved(section, name, setting)];
  if (setting === "mode") return [t("{0}: mode", machine), (mode) => MODES[mode], saved(section, name, setting)];
  if (setting === "base_cards") return [t("{0}: base GPUs", machine), String, baseGpus(name, saved)];
  if (setting === "yield_mem_frac") return [t("{0}: yield", machine), yieldText, saved(section, name, setting)];
  const mode = rest.at(-2);
  const now = state.policy.effective[name]?.[mode][setting];
  if (setting === "share_util_pct") return [t("{0}, {1}: join others", machine, MODES[mode]), (share) => (share == null ? t("default") : `≤ ${share}%`), now];
  if (setting === "gpu_cap_gib") return [t("{0}, {1}: per GPU", machine, MODES[mode]), memory, now];
  return [t("{0}, {1}: keep free", machine, MODES[mode]), memory, now];
}

function drawBar() {
  setHidden(byId("rules-badge"), !edits.size);
  setText(byId("rules-badge"), edits.size);
  setHidden(byId("apply-bar"), !edits.size);
  setText(byId("apply"), isSending() ? t("Applying…") : t("Apply {0}", edits.size));
  byId("apply").disabled = byId("discard").disabled = isSending();
  const rows = [...edits.values()].map(({ path, value }) => {
    const [what, write, before] = describe(path);
    return `<li>${esc(what)} <span class="num">${write(before)} → <b>${write(value)}</b></span></li>`;
  });
  setHtml(byId("edits"), rows.join(""));
}

export function drawRules() {
  if (!state.policy || !state.live) return;
  drawBar();
  page.inert = isSending(); // what is typed now would be neither sent nor kept
  if (state.tab !== "rules") return;
  setText(byId("rules-version"), t("version {0}", state.policy.revision) + (state.policy.updated && ` · ${state.policy.updated}`));
  drawMachines();
  drawSharing();
  drawLimits();
  for (const seg of byId("page-rules").querySelectorAll(".seg")) slideTo(seg);
}

export async function refreshRules() {
  await loadPolicy();
  drawRules();
}

/* ---------- what the visitor does ---------- */

/** What stands in an input. An empty one goes back to the default. */
function valueIn(input) {
  const value = input.value.trim() === "" ? null : +input.value;
  const path = JSON.parse(input.dataset.path);
  if (path.at(-1) === "yield_mem_frac") return value > 100 ? null : value / 100;
  return path.at(-1) === "weight" ? (value ?? 1) : value;
}

function change(path, value) {
  const [, , now] = describe(path);
  edit(path, value, now);
}

page.addEventListener("input", ({ target }) => {
  if (target.id === "line-filter") filter.text = target.value;
  else if (target.dataset.path) change(JSON.parse(target.dataset.path), valueIn(target));
  drawRules();
});
page.addEventListener("click", ({ target }) => {
  const { accessOf, index, path, value, lines: which } = target.closest("button")?.dataset || {};
  if (accessOf) openAccessMenu(target.closest("button"), accessOf, index, drawRules);
  else if (path) change(JSON.parse(path), value in MODES ? value : +value);
  else if (which) filter.all = which === "all";
  else return;
  drawRules();
});
byId("apply").addEventListener("click", async () => {
  const applied = applyEdits();
  drawRules(); // the button says that it goes on
  await applied;
  drawRules();
});
byId("discard").addEventListener("click", () => {
  edits.clear();
  drawRules();
});
