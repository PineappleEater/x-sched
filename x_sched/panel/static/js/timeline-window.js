/* Which time the timeline shows. It follows the clock until the visitor moves it. */
import { now } from "./format.js";

export const RANGES = { "3h": 3 * 3600, "6h": 6 * 3600, "24h": 86400, "7d": 7 * 86400 };
export const KEPT = 30 * 86400; // the server knows nothing that is older
const AHEAD = 0.15; // how much of the time to come is shown, as a part of the range
const SHORTEST = 600;

const stored = localStorage.dash_timeline_range;
let range = stored in RANGES ? stored : "24h";
let span = 0; // in seconds
let end = null; // null: a little after now

export const isFollowing = () => end === null;
export const chosenRange = () => (isFollowing() ? range : null);

export function windowNow() {
  const last = end ?? now() + AHEAD * RANGES[range];
  return [last - span, last];
}

export function showRange(name) {
  range = localStorage.dash_timeline_range = name;
  span = (1 + AHEAD) * RANGES[name];
  end = null;
}
showRange(range);
export const followClock = () => showRange(range);

/** Show the time between two moments, or what is possible of it. */
export function showTime(from, to) {
  const latest = now() + AHEAD * RANGES["7d"];
  span = Math.max(SHORTEST, Math.min(KEPT, to - from));
  end = Math.max(now() - KEPT + span, Math.min(latest, (from + to + span) / 2));
}

export function move(seconds) {
  const [from, to] = windowNow();
  showTime(from + seconds, to + seconds);
}

/** Zoom so that the moment `at` stays where it is. A factor below 1 shows less time. */
export function zoom(factor, at) {
  const [from, to] = windowNow();
  showTime(at - (at - from) * factor, at + (to - at) * factor);
}
