/* The alerts of the last day: how many are new at the top of the page, and the list behind it. The browser remembers which ones were read. */
import { machineLabel } from "./config.js";
import { byId, escapeHtml as esc, setHidden, setHtml, setText } from "./dom.js";
import { closeDrawer, isOpen, openDrawer } from "./drawer.js";
import { dayTime, hourMinute, now, span } from "./format.js";
import { t } from "./i18n.js";
import { lineName } from "./lines.js";
import { state } from "./state.js";

const STORE = "dash_alert_read_v1";
const KEEP = 2000;

const read = new Set(JSON.parse(localStorage[STORE] || "[]"));
let showRead = false;

const idOf = ({ key, since }) => `${key}|${since}`;
const MARKS = { crit: "bad", warn: "warn", info: "quiet" };

function entry(alert) {
  const about = [alert.machine && machineLabel(alert.machine), alert.line && lineName(alert.line), t("{0} ago", span(now() - alert.since))];
  return `<li class="${read.has(idOf(alert)) ? "read" : ""}" data-key="alert-${esc(idOf(alert))}">
    <time class="num" title="${dayTime(alert.since)}">${hourMinute(alert.since)}</time><i class="dot ${MARKS[alert.level] || "warn"}"></i>
    <div><p>${esc(alert.text)}</p><small>${esc(about.filter(Boolean).join(" · "))}</small></div></li>`;
}

export const unread = () => (state.snapshot?.alerts || []).filter((alert) => !read.has(idOf(alert)));

export function drawAlerts() {
  const old = (state.snapshot?.alerts || []).filter((alert) => read.has(idOf(alert)));
  const fresh = unread();
  const badge = byId("alerts-badge");
  setText(badge, fresh.length);
  badge.classList.toggle("some", fresh.length > 0);
  if (!isOpen("alerts-drawer")) return;
  setHidden(byId("alerts-show-read"), !old.length);
  setText(byId("alerts-show-read"), showRead ? t("Hide read") : t("Show {0} read", old.length));
  byId("alerts-mark-read").disabled = !fresh.length;
  const list = [...fresh, ...(showRead ? old : [])];
  setHtml(byId("alerts"), list.map(entry).join("") || `<li class="empty">${t("Nothing needs attention")}</li>`);
}

const open = () => openDrawer("alerts-drawer", drawAlerts);
byId("alerts-open").addEventListener("click", open);
byId("alerts-mark-read").addEventListener("click", () => {
  for (const alert of unread()) read.add(idOf(alert));
  localStorage[STORE] = JSON.stringify([...read].slice(-KEEP));
  drawAlerts();
});
byId("alerts-show-read").addEventListener("click", () => {
  showRead = !showRead;
  drawAlerts();
});

/* Swiping sideways on a touch pad opens the list and closes it again, where nothing else can be moved sideways. */
let swiped = 0;
let last = 0;
document.addEventListener(
  "wheel",
  ({ deltaX, deltaY, ctrlKey, timeStamp, target }) => {
    if (ctrlKey || Math.abs(deltaX) <= Math.abs(deltaY) || target.closest("#timeline, #queue, #trend-table, .gpu-tabs")) return;
    swiped = (timeStamp - last > 300 ? 0 : swiped) + deltaX;
    last = timeStamp;
    if (Math.abs(swiped) < 120) return;
    if (swiped < 0) closeDrawer();
    else if (!isOpen("alerts-drawer")) open();
    swiped = 0;
  },
  { passive: true },
);
