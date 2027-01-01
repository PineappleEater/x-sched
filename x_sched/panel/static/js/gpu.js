/* What the page derives from the numbers of a GPU. Memory is in GiB. */
import { lines } from "./lines.js";

/** Who uses the memory of some GPUs: { own, other, free, total, lines: the line of our jobs → GiB } */
export function memoryOf(gpus) {
  const memory = { own: 0, other: 0, free: 0, total: 0 };
  const shares = new Map([...lines.keys()].map((line) => [line, 0]));
  for (const gpu of gpus) {
    memory.own += gpu.own;
    memory.other += gpu.other;
    memory.free += Math.max(0, gpu.total - gpu.own - gpu.other);
    memory.total += gpu.total;
    const booked = Object.values(gpu.own_by_line).reduce((sum, share) => sum + share, 0);
    for (const [line, share] of Object.entries(gpu.own_by_line)) if (booked) shares.set(line, (shares.get(line) || 0) + (share / booked) * gpu.own);
  }
  return { ...memory, lines: new Map([...shares].filter(([, share]) => share > 0)) };
}

/** The mean utilization of some GPUs in percent, or null if none is known. */
export function utilOf(gpus) {
  const known = gpus.filter((gpu) => gpu.util != null);
  return known.length ? known.reduce((sum, gpu) => sum + gpu.util, 0) / known.length : null;
}

/** A job that spans several GPUs names them all, as in "0,1". */
export const gpusOf = (job) => job.gpu?.split(",") || [];
export const jobsOn = (machine, index) => machine.jobs.filter((job) => gpusOf(job).includes(index));

/** The users of other processes on a GPU, the one with most memory first: [{ user, gib, count, commands }] */
export function othersOn(gpu) {
  const users = new Map();
  for (const { user, comm, mib } of gpu.processes) {
    const row = users.get(user) || { user, gib: 0, count: 0, commands: new Set() };
    row.gib += (mib || 0) / 1024;
    row.count += 1;
    if (comm) row.commands.add(comm);
    users.set(user, row);
  }
  return [...users.values()].sort((a, b) => b.gib - a.gib);
}

/** "A100 SXM4 80GB" for "NVIDIA A100-SXM4-80GB" */
export const modelName = (name) =>
  name
    .replace(/^NVIDIA\s+/, "")
    .replace(/^GeForce\s+/, "")
    .replace(/-SXM4-/, " SXM4 ");

/** "8 × A800 80 GB + 1 × L4 24 GB" */
export function hardwareOf(gpus) {
  const counts = new Map();
  for (const gpu of gpus) {
    const model = modelName(gpu.name);
    const size = gpu.total && !/\d\s*gb\b/i.test(model) ? `${Math.round(gpu.total)} GB` : "";
    const kind = [model === "GPU" ? "" : model, size].filter(Boolean).join(" ");
    if (kind) counts.set(kind, (counts.get(kind) || 0) + 1);
  }
  return [...counts].map(([kind, count]) => `${count} × ${kind}`).join(" + ");
}
