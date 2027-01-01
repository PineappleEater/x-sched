/* How much of the compute of some GPUs is in use: peak × utilization. That is an upper limit, because the utilization only says
   for how much of the time something ran on a GPU, and not how well it used the GPU. */
import { memoryOf } from "./gpu.js";
import { t } from "./i18n.js";
import { lineColor, lineName, lineTag } from "./lines.js";
import { bar } from "./parts.js";

/* TFLOPS in BF16 without sparsity, from the data sheets of NVIDIA. The first pattern that fits the name counts. */
const PEAKS = [
  [/H200.*NVL/, 835.5],
  [/H200/, 989.5],
  [/H[18]00.*PCIE/, 756],
  [/H100.*NVL/, 835.5],
  [/H[18]00/, 989.5],
  [/A[18]00/, 312],
  [/L40S/, 362],
  [/L40\b/, 181],
  [/L4\b/, 121],
  [/4090 ?D\b/, 147],
  [/4090(?!.*LAPTOP)/, 165],
  [/5090.*LAPTOP/, 114],
  [/5090/, 209.5],
];
const peakOf = ({ name }) => PEAKS.find(([pattern]) => pattern.test(name.toUpperCase()))?.[1];

const write = (value) => (value < 10 ? value.toFixed(1) : Math.round(value).toLocaleString("en-US"));

/** A bar for the GPUs that we may use, or nothing if the peak of none of them is known. */
export function computeMeter(gpus, title, withLines = false) {
  let peak = 0;
  let used = 0;
  const parts = new Map(); // line, or "others" → TFLOPS
  for (const gpu of gpus) {
    const most = gpu.access === "use" && peakOf(gpu);
    if (!most) continue;
    const now = (most * (gpu.util || 0)) / 100;
    const memory = memoryOf([gpu]);
    peak += most;
    used += now;
    const users = [...memory.lines, ["others", memory.other]].filter(([, gib]) => gib > 0.5); // less than that is the driver
    const all = users.reduce((sum, [, gib]) => sum + gib, 0);
    for (const [who, gib] of users) parts.set(who, (parts.get(who) || 0) + (now * gib) / all);
  }
  if (!peak) return "";
  const name = (who) => (who === "others" ? t("Others") : lineName(who));
  const color = (who) => (who === "others" ? "var(--others)" : lineColor(who));
  const pieces = [...parts].map(([who, tflops]) => ({ key: who, share: tflops / peak, color: color(who), title: `${name(who)} ${write(tflops)}` }));
  const tip = t("Peak in BF16 × utilization. Jobs reach less than this, because a GPU also counts as busy while it waits for memory.");
  return `<div class="meter compute" title="${tip}"><div class="meter-head"><span>${title}</span><b class="num">${write(used)} / ${write(peak)} TFLOPS</b></div>${bar(pieces)}
    ${withLines ? `<div class="compute-lines">${[...parts].map(([who, tflops]) => `<span>${who === "others" ? name(who) : lineTag(who)} <b class="num">${write(tflops)}</b></span>`).join("")}</div>` : ""}</div>`;
}
