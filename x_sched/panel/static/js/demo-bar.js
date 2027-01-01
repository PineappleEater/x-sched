/* The bar of `x-sched demo`: its buttons show on the invented cluster what the scheduler does. */
import { postJson } from "./api.js";
import { byId, escapeHtml as esc, setHtml } from "./dom.js";
import { t } from "./i18n.js";

const WELCOME = t("This cluster is invented, but the real solver places its jobs. Try what happens:");

/* button → [its name, what to say when it has happened] */
const ACTIONS = {
  storm: [
    t("Submit 18 jobs at once"),
    ({ placed, jobs, ms }) => t("The solver has placed {0} of {1} jobs in {2} ms. The others wait for a free GPU.", placed, jobs, ms),
  ],
  lend: [
    t("Lend a GPU"),
    () => t("GPU 6 of gpu-node-a is lent, and a partner uses it. Nothing of ours starts there until you take it back on the Rules page."),
  ],
  guard: [
    t("Waste two GPUs"),
    () => t("Two jobs take 16 CPU cores each and keep their GPUs only 9% busy. They may finish, but the guard holds back six more of the same kind."),
  ],
  fix: [t("Speed them up"), () => t("With perf_kit the same jobs keep their GPUs 94% busy, and the others may run.")],
  fast: [t("+15 minutes"), () => t("15 minutes have passed.")],
  reset: [t("Start over"), () => WELCOME],
};

const bar = byId("demo-bar");

function draw(text, doing = "") {
  const buttons = Object.entries(ACTIONS).map(([action, [name]]) => `<button type="button" class="btn" data-action="${action}"${doing ? " disabled" : ""}>${name}</button>`);
  setHtml(bar, `<p role="status">${esc(text)}</p><div>${buttons.join("")}</div>`);
}

/** Show the bar. `refresh` asks the server for everything again. */
export function startDemo(refresh) {
  bar.hidden = false;
  draw(WELCOME);
  bar.addEventListener("click", async ({ target }) => {
    const { action } = target.dataset;
    if (!action) return;
    draw(bar.querySelector("p").textContent, action);
    try {
      draw(ACTIONS[action][1](await postJson("/api/demo", { action })));
      refresh();
    } catch (error) {
      draw(error.message);
    }
  });
}
