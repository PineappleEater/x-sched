/* The live numbers. The server is asked every second, and each answer is complete. */
import { getJson } from "./api.js";
import { now, setClock } from "./format.js";
import { setLines } from "./lines.js";
import { state } from "./state.js";

const SMOOTH = 10; // the page shows means of this many seconds, so that its numbers do not jump
const STEP = 15; // a step of the history, in seconds
const HOUR = 3600;

const recent = new Map(); // machine → its answers of the last seconds: { ts, machine }
const history = new Map(); // "machine/index" → step → the means of a GPU in this step

/** The last hour of a GPU, oldest first: { ts, util, own, other, total } */
export const historyOf = (machine, index) => [...(history.get(`${machine}/${index}`)?.values() || [])];

function record(machine, ts, gpus) {
  const step = Math.floor(ts / STEP);
  for (const gpu of gpus) {
    if (gpu.util == null) continue;
    const key = `${machine}/${gpu.i}`;
    if (!history.has(key)) history.set(key, new Map());
    const steps = history.get(key);
    if (!steps.has(step)) steps.set(step, { count: 0, ts: 0, util: 0, own: 0, other: 0 });
    const mean = steps.get(step);
    const sample = { ts, util: gpu.util, own: gpu.own, other: gpu.other };
    mean.count += 1;
    mean.total = gpu.total;
    for (const name of Object.keys(sample)) mean[name] += (sample[name] - mean[name]) / mean.count;
    for (const old of steps.keys()) {
      if (old >= step - HOUR / STEP) break;
      steps.delete(old);
    }
  }
}

/** Take the last hour over from the server: when the page opens, and after a break such as a hidden tab. */
async function fillHistory() {
  const machines = await getJson("/api/gpu-history", 12000);
  for (const [machine, rows] of Object.entries(machines)) for (const { ts, gpus } of rows) record(machine, ts, gpus);
  for (const [key, steps] of history) history.set(key, new Map([...steps].sort(([a], [b]) => a - b)));
}

const meanOf = (rows, name, latest) => {
  const values = rows.map((row) => row?.[name]).filter(Number.isFinite);
  return values.length ? values.reduce((sum, value) => sum + value) / values.length : latest;
};
const means = (names, rows, latest) => Object.fromEntries(names.map((name) => [name, meanOf(rows, name, latest[name])]));

/** The latest answer about a machine, with the numbers that move as means of the last seconds. */
function smooth(name, machine, ts) {
  const rows = (recent.get(name) || []).filter((row) => row.ts > ts - SMOOTH);
  rows.push({ ts, machine });
  recent.set(name, rows);
  const machines = rows.map((row) => row.machine);
  return {
    ...machine,
    ...means(["cpu_busy_pct", "mem_avail_gb", "load1"], machines, machine),
    gpus: machine.gpus.map((gpu) => {
      const same = machines.map((row) => row.gpus.find((other) => other.i === gpu.i)).filter(Boolean);
      return { ...gpu, ...means(["util", "used", "own", "other"], same, gpu), idle: 2 * same.filter((row) => row.idle).length > same.length };
    }),
  };
}

/** Show the next answer as it is, because something has just changed. */
export const startMeans = () => recent.clear();

let asked = 0; // when the last question went out

export async function refreshLive() {
  const gap = now() - asked;
  asked = now();
  let answer;
  try {
    answer = await getJson("/api/live");
  } catch {
    return; // silence() says for how long there was no answer
  }
  setClock(answer.now);
  setLines(answer.lines);
  const machines = {};
  for (const [name, machine] of Object.entries(answer.machines)) {
    if (machine.ok) record(name, answer.ts, machine.gpus);
    machines[name] = smooth(name, machine, answer.ts);
  }
  state.live = { ts: answer.ts, machines };
  if (gap > STEP) await fillHistory().catch(() => {}); // without it the charts are just shorter
}

/** How old the numbers are, in seconds. That they are a few seconds old is normal and counts as 0. */
export function silence() {
  const age = now() - (state.live?.ts ?? now());
  return age > 15 ? age : 0;
}
