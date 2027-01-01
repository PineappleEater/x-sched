/* Round numbers for the axes of the charts. */
import { clockTime, day, hourMinute } from "./format.js";

const MINUTE = 60;
const HOUR = 3600;
const DAY = 86400;
const TIMES = [10, 30, MINUTE, 5 * MINUTE, 10 * MINUTE, 30 * MINUTE, HOUR, 2 * HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 5 * DAY];

/** At most `most` round clock times between two moments: [{ ts, text }]. Midnight is written as the day. */
export function timeTicks(begin, end, most) {
  const step = TIMES.find((seconds) => (end - begin) / seconds <= most) || TIMES.at(-1);
  const zone = (ts) => 60 * new Date(1000 * ts).getTimezoneOffset();
  const ticks = [];
  for (let clock = Math.ceil((begin - zone(begin)) / step) * step; ; clock += step) {
    const ts = clock + zone(clock + zone(begin)); // summer time may begin or end on the way
    if (ts > end) return ticks;
    ticks.push({ ts, text: clock % DAY === 0 ? day(ts) : step < MINUTE ? clockTime(ts) : hourMinute(ts) });
  }
}

/** Round numbers from 0 up to at least `top`, four or five of them. `least` is the smallest distance between two. */
export function valueTicks(top, least = 0) {
  const rough = Math.max(top / 4, least, 1e-9);
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].find((factor) => factor * power >= rough * 0.999 && factor * power >= least) * power;
  return Array.from({ length: Math.max(1, Math.ceil(top / step - 0.001)) + 1 }, (_, i) => +(i * step).toFixed(6));
}
