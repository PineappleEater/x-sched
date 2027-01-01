/* What the server tells the page at the start, and the machines that the page shows. */
import { byId } from "./dom.js";
import { state } from "./state.js";

export const config = JSON.parse(byId("config").textContent);

/** The machines in the order to show them: those of the configuration, then any other that the Hub knows. */
export const machineNames = () => [...new Set([...config.order, ...Object.keys(state.live?.machines || {})])];

/** The machines with GPUs of their own, which have rules. Cloud pools have none. */
export const ruledMachines = () => machineNames().filter((name) => state.live.machines[name]?.gpus.length && !state.live.machines[name].cloud);

export const machineLabel = (name) => config.machines[name]?.name || name;

/** Each machine has one of seven colors, in the order of the list. */
export const machineColor = (name) => `var(--machine-${Math.max(0, machineNames().indexOf(name)) % 7})`;
