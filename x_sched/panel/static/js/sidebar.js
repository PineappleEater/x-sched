/* The side bar: the state of the connection, the machines at a glance, and the parts of the open page. */
import { machineColor, machineLabel, machineNames, ruledMachines } from "./config.js";
import { byId, escapeHtml as esc, setHtml, setText } from "./dom.js";
import { clockTime, now, span } from "./format.js";
import { memoryOf, utilOf } from "./gpu.js";
import { t } from "./i18n.js";
import { silence } from "./live.js";
import { memoryBar } from "./parts.js";
import { state } from "./state.js";

/* ---------- the connection and the machines ---------- */

/** What the ids of the parts about a machine start with, on each page. */
const PART = { overview: "machine-", timeline: "lanes-", rules: "rules-" };

function machineRow(name, label, color, machines) {
  const gpus = machines.flatMap((machine) => machine.gpus);
  const util = utilOf(gpus);
  const memory = memoryOf(gpus);
  const silent = machines.filter((machine) => !machine.ok);
  const tip = [
    label,
    ...silent.map((machine) => t("No contact for {0}", span(now() - machine.ts))),
    t("Ours {0} · others {1} · free {2} / {3} GiB", ...[memory.own, memory.other, memory.free, memory.total].map(Math.round)),
  ];
  return `<button type="button" class="side-machine${silent.length === machines.length ? " offline" : ""}" data-key="side-${esc(name)}" data-side-machine="${esc(name)}"
    style="--c:${color}" data-tip="${esc(tip.join("\n"))}"><i></i><span>${esc(label)}</span><span class="num">${util == null ? "—" : Math.round(util) + "%"}</span>${memoryBar(memory)}</button>`;
}

function drawMachineList() {
  const { machines } = state.live;
  const all = machineRow("", t("All"), "var(--text-2)", Object.values(machines));
  const rows = machineNames().map((name) => machineRow(name, machineLabel(name), machineColor(name), machines[name] ? [machines[name]] : []));
  setHtml(byId("machine-status"), all + rows.join(""));
}

/* ---------- the parts of the page ---------- */

/** What the open page consists of: [the id of an element, its name, a number] */
function contents() {
  const { resource = 0, dependency = 0 } = state.snapshot?.waiting || {};
  const jobs = (name) => state.live.machines[name]?.jobs.length || 0;
  const perMachine = (names) => names.map((name) => [PART[state.tab] + name, machineLabel(name), jobs(name)]);
  return {
    overview: [
      ["tiles", t("At a glance")],
      ["section-trends", t("Trends")],
      ["section-machines", t("Machines")],
      ["section-queue", t("Queue"), resource + dependency],
    ],
    timeline: perMachine(state.timeline?.machines.map(({ name }) => name) || []),
    rules: [
      ["rules-machines", t("Machines & GPUs")],
      ...perMachine(ruledMachines()),
      ["rules-sharing", t("Sharing with others")],
      ["rules-limits", t("Limits & weights")],
    ],
  }[state.tab];
}

let here = ""; // the part that the visitor sees or has chosen
let chosenAt = 0;

/** The part whose start is closest to the top of the window. */
function findHere(ids) {
  if (now() - chosenAt < 1) return here; // still on the way to the part that was clicked
  const distance = (id) => Math.abs((byId(id)?.getBoundingClientRect().top ?? Infinity) - 60);
  const seen = ids.filter((id) => byId(id)?.getBoundingClientRect().top < innerHeight / 2);
  return seen.sort((a, b) => distance(a) - distance(b))[0] || ids[0];
}

function drawContents() {
  const parts = contents();
  here = findHere(parts.map(([id]) => id));
  const link = ([id, name, number]) =>
    `<button type="button" data-part="${esc(id)}" class="${id === here ? "active" : ""}"><span>${esc(name)}</span>${number == null ? "" : `<b>${number}</b>`}</button>`;
  setHtml(byId("contents"), parts.map(link).join(""));
}

export function drawSidebar() {
  const lost = silence();
  const text = lost ? t("No connection for {0}", span(lost)) : state.live ? t("Live · {0}", clockTime(state.live.ts)) : t("Connecting…");
  setHtml(byId("updated"), `<span class="dot${lost ? " bad" : ""}"></span><span>${text}</span>`);
  const machines = Object.values(state.live?.machines || {});
  setText(byId("online"), t("{0} / {1} online", machines.filter((machine) => machine.ok).length, machineNames().length));
  if (!state.live) return;
  drawMachineList();
  drawContents();
}

/** Show a part of the page, and mark it for a moment. */
function scrollToPart(id) {
  const node = byId(id);
  if (!node) return;
  here = id;
  chosenAt = now();
  const folded = node.closest("details");
  if (folded) folded.open = true;
  node.scrollIntoView({ behavior: "smooth", block: "start" });
  node.classList.add("found");
  setTimeout(() => node.classList.remove("found"), 900);
  drawContents();
}

addEventListener("scroll", () => state.live && drawContents(), { passive: true });
byId("contents").addEventListener("click", ({ target }) => scrollToPart(target.closest("button")?.dataset.part));
byId("machine-status").addEventListener("click", ({ target }) => {
  const name = target.closest("button")?.dataset.sideMachine;
  if (name) scrollToPart(PART[state.tab] + name);
  else if (name === "") scrollTo({ top: 0, behavior: "smooth" });
});
