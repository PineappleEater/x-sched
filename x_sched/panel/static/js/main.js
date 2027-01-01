/* Starts the page and keeps it up to date. */
import { drawAlerts } from "./alerts.js";
import { config } from "./config.js";
import { byId, setText } from "./dom.js";
import { language, setLanguage } from "./i18n.js";
import { drawKpis, loadKpiHistory } from "./kpi.js";
import { refreshLive, startMeans } from "./live.js";
import { drawMachineDrawer } from "./machine-drawer.js";
import { drawMachines } from "./machines.js";
import { drawQueue } from "./queue.js";
import { drawRules, refreshRules } from "./rules.js";
import { drawSidebar } from "./sidebar.js";
import "./side-width.js";
import { isWatching, refreshSnapshot, watch } from "./snapshot.js";
import { state } from "./state.js";
import { startTabs } from "./tabs.js";
import { refreshTimeline } from "./timeline.js";
import { refreshTrends, trendPause } from "./trends.js";

/* ---------- drawing ---------- */

/** What changes all the time. The other parts are drawn when there is an answer for them. */
function draw() {
  drawSidebar();
  drawAlerts();
  drawMachineDrawer();
  if (state.tab === "overview") {
    drawKpis();
    drawMachines();
    drawQueue();
  } else if (state.tab === "rules") {
    drawRules();
  }
}

/* ---------- asking the server ---------- */

/* What to ask for, how many seconds to wait before the next time, and for which page it is. */
const live = { run: refreshLive, every: () => 1 };
const snapshot = { run: refreshSnapshot, every: () => (isWatching() ? 16 : 4) }; // the server says when there is a new one
const others = [
  snapshot,
  { run: refreshTrends, every: trendPause, tab: "overview" },
  { run: refreshTimeline, every: () => 60, tab: "timeline" },
  { run: refreshRules, every: () => 20, tab: "rules" },
];

async function repeat(job) {
  clearTimeout(job.timer);
  if (document.hidden || (job.tab && job.tab !== state.tab)) return;
  await job.run().catch((error) => console.warn(error.message)); // the next round tries again
  clearTimeout(job.timer);
  job.timer = setTimeout(repeat, 1000 * job.every(), job);
  draw(); // last, so that a mistake in it does not end the rounds
}

async function start() {
  if (document.hidden) return watch(null);
  await repeat(live);
  if (!state.live) return setTimeout(start, 1000); // everything else needs to know the machines
  for (const job of others) repeat(job);
  watch(() => repeat(snapshot));
}

/* ---------- the page around it ---------- */

setText(byId("version"), "v" + config.app_version.split(".").slice(0, 2).join("."));
setText(byId("language"), language === "zh" ? "EN" : "\u4e2d\u6587");
byId("language").addEventListener("click", () => setLanguage(language === "zh" ? "en" : "zh"));
byId("theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  localStorage.dash_theme = document.documentElement.dataset.theme = next;
});

startTabs(() => {
  draw();
  for (const job of others) if (job.tab === state.tab && state.live) repeat(job);
});
loadKpiHistory().catch(() => {}); // without it the small charts start empty
start();
document.addEventListener("visibilitychange", start);
if (config.demo) {
  const { startDemo } = await import("./demo-bar.js");
  startDemo(() => {
    startMeans();
    start();
  });
}
