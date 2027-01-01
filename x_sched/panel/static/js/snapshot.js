/* The slower numbers: the jobs that wait, the alerts and what was wasted today. */
import { getJson } from "./api.js";
import { state } from "./state.js";

const CATEGORIES = ["running", "resource", "dependency"];

/** Which part of the queue to show. */
export const view = {
  category: CATEGORIES.find((name) => name === localStorage.dash_queue_category) || "running",
  machine: localStorage.dash_queue_machine || "all",
  offset: 0,
};

let question = 0;

/** The answer keeps the category of its jobs: as long as there is no answer yet, the visitor has already chosen another one. */
export async function refreshSnapshot() {
  const mine = ++question;
  const { category } = view;
  const answer = await getJson("/api/snapshot?" + new URLSearchParams(view), 8000);
  if (mine === question) state.snapshot = { ...answer, category };
}

let events = null;

/** Call `changed` whenever the server has something new, until the page is left or hidden. */
export function watch(changed) {
  events?.close();
  events = null;
  if (!changed) return;
  events = new EventSource("/api/events");
  events.addEventListener("changed", changed);
}
export const isWatching = () => events?.readyState === EventSource.OPEN;
