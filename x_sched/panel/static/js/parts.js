/* Pieces of markup that several parts of the page use. */
import { escapeHtml as esc } from "./dom.js";
import { gib } from "./format.js";
import { t } from "./i18n.js";
import { lineColor, lineName } from "./lines.js";

/** A bar with colored parts: [{ key, share, color, title }]. The shares add up to 1 at most, and the rest stays empty. */
export function bar(parts, title = "") {
  const shown = parts.filter(({ share }) => share >= 0.005);
  const pieces = shown.map(
    ({ key, share, color, title = "" }) =>
      `<i data-key="${esc(key)}" style="width:${(100 * Math.min(1, share)).toFixed(1)}%;--c:${color}" title="${esc(title)}"></i>`,
  );
  return `<span class="bar" title="${esc(title)}">${pieces.join("")}</span>`;
}

/** Who uses the memory (see memoryOf): our lines, then the others. */
export function memoryBar(memory) {
  const part = (key, name, color, used) => ({ key, share: used / (memory.total || 1), color, title: `${name} ${gib(used)}` });
  const parts = [...memory.lines].map(([line, used]) => part(line, lineName(line), lineColor(line), used));
  return bar([...parts, part("others", t("Others"), "var(--others)", memory.other)], t("Free {0}", gib(memory.free)));
}

/** A line of a box that explains a number. */
export const popRow = (name, value) => `<div class="pop-row"><span>${name}</span><b>${value}</b></div>`;
