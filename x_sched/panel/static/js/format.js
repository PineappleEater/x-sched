/* Numbers, spans of time and clock times as the page writes them. */
import { t } from "./i18n.js";

const MINUTE = 60;
const HOUR = 3600;
const DAY = 86400;

let ahead = 0; // how many seconds the clock of the server is ahead of the one here

export const setClock = (serverTime) => (ahead = serverTime - Date.now() / 1000);
export const now = () => Date.now() / 1000 + ahead;

/** "45s", "12m", "3.5h", "2.0d" */
export function span(seconds) {
  if (seconds == null || Number.isNaN(+seconds)) return "—";
  if (seconds < 90) return t("{0}s", Math.round(seconds));
  if (seconds < 90 * MINUTE) return t("{0}m", Math.round(seconds / MINUTE));
  if (seconds < 2 * DAY) return t("{0}h", (seconds / HOUR).toFixed(1));
  return t("{0}d", (seconds / DAY).toFixed(1));
}

/* The Chinese format has the year first and 24 hours, which every reader understands. */
const clock = (options) => (seconds) => new Date(1000 * seconds).toLocaleString("zh-CN", { hour12: false, ...options });
export const dayTime = clock({ month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" });
export const day = clock({ month: "2-digit", day: "2-digit" });
export const hourMinute = clock({ hour: "2-digit", minute: "2-digit" });
export const clockTime = clock({ hour: "2-digit", minute: "2-digit", second: "2-digit" });

/** A share of 0 to 1 as "43%", and "—" if it is not known. */
export const percent = (share, digits = 0) => (share == null ? "—" : (100 * share).toFixed(digits) + "%");

export const gib = (value, digits = 1) => value.toFixed(digits) + " GiB";
