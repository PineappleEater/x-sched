/* The policy of the Hub, and the changes to it that the visitor has made but not applied yet. */
import { getJson, postJson } from "./api.js";
import { machineLabel } from "./config.js";
import { t } from "./i18n.js";
import { refreshLive } from "./live.js";
import { state } from "./state.js";
import { toast } from "./toast.js";

export const ACCESS_NAMES = { use: t("Usable"), lent: t("Lent"), off: t("Off") };

/** A path in the policy, as text → { path, value }. The value null goes back to the default. */
export const edits = new Map();

/** What the policy has at a path, or null. `wanted` takes the edits into account. */
export const saved = (...path) => path.reduce((value, key) => value?.[key], state.policy) ?? null;
export const wanted = (...path) => (isEdited(...path) ? edits.get(String(path)).value : saved(...path));
export const isEdited = (...path) => edits.has(String(path));

/** Note a change, unless it is what applies already: `now`. */
export function edit(path, value, now) {
  if (value === now || value === saved(...path)) edits.delete(String(path));
  else edits.set(String(path), { path, value });
}

export async function loadPolicy() {
  state.policy = await getJson("/api/policy", 15000);
}

let sending = null; // the last change that is on its way
export const isSending = () => sending !== null;

async function put(changes, done) {
  try {
    const { revision } = await postJson("/api/policy", changes);
    toast(done(revision));
    await Promise.all([loadPolicy(), refreshLive()]);
    return true;
  } catch (error) {
    toast(error.message, true);
    return false;
  }
}

/** Send changes to the Hub, one after the other, and say with a message what came of it. What others have changed meanwhile stays. */
async function send(changes, done) {
  const mine = Promise.resolve(sending).then(() => put(changes, done));
  sending = mine;
  const applied = await mine;
  if (sending === mine) sending = null;
  return applied;
}

/** Apply all edits. They are kept if the Hub refuses them. */
export async function applyEdits() {
  const changes = {};
  for (const { path, value } of edits.values()) {
    let row = changes;
    for (const key of path.slice(0, -1)) row = row[key] ||= {};
    row[path.at(-1)] = value;
  }
  if (await send(changes, (revision) => t("Applied. These are the rules, version {0}", revision))) edits.clear();
}

/** Lend a GPU, take it back or switch it off. `evict` stops the jobs that run on it now. */
export function setAccess(machine, index, access, { note, evict = false } = {}) {
  const gpu = state.live.machines[machine].gpus.find((gpu) => gpu.i === index);
  const setting = { state: access, note: note ?? gpu.note, ...(evict ? { evict: "now" } : {}) };
  return send({ cards: { [`${machine}/${index}`]: setting } }, () => `${machineLabel(machine)} GPU${index} → ${ACCESS_NAMES[access]}`);
}
