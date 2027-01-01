/* Business lines: what a job is for. The server gives each job its line, and each line its name and color. */
import { escapeHtml } from "./dom.js";

/** id → {id, name, light, dark}. The last one, "other", holds the jobs without a line. */
export let lines = new Map();
const colors = document.head.appendChild(document.createElement("style"));
let seen = "";

export function setLines(list) {
  const text = JSON.stringify(list);
  if (text === seen) return;
  seen = text;
  lines = new Map(list.map((line) => [line.id, line]));
  const rules = (theme) => list.map((line) => `--line-${line.id}:${line[theme]};`).join("");
  colors.textContent = `:root{${rules("dark")}}:root[data-theme=light]{${rules("light")}}`;
}

export const lineName = (id) => lines.get(id)?.name || id;
export const lineColor = (id) => `var(--line-${lines.has(id) ? id : "other"})`;

/** The colored square and the name of a line. */
export const lineTag = (id, text = lineName(id)) => `<span class="line" style="--c:${lineColor(id)}">${escapeHtml(text)}</span>`;
