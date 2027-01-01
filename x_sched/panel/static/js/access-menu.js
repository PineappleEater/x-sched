/* The menu that lends a GPU, takes it back or switches it off. It opens next to a button. */
import { byId, setText } from "./dom.js";
import { jobsOn } from "./gpu.js";
import { t } from "./i18n.js";
import { setAccess } from "./policy.js";
import { state } from "./state.js";

const menu = byId("access-menu");
let about = null; // [machine, GPU, what to do after a change]
let opener = null;

export function openAccessMenu(button, machine, index, changed) {
  about = [machine, index, changed];
  opener = button;
  const row = state.live.machines[machine];
  const gpu = row.gpus.find((gpu) => gpu.i === index);
  const jobs = jobsOn(row, index).length;
  byId("access-note").value = gpu.note;
  byId("access-evict").checked = false;
  byId("access-evict").parentElement.hidden = !jobs;
  setText(byId("access-impact"), jobs ? t("Jobs of ours on it: {0}. They finish first, unless you stop them now.", jobs) : "");
  for (const choice of menu.querySelectorAll("[data-state]")) choice.setAttribute("aria-pressed", choice.dataset.state === gpu.access);
  menu.hidden = false;
  const box = button.getBoundingClientRect();
  menu.style.left = Math.max(8, Math.min(innerWidth - menu.offsetWidth - 8, box.left)) + "px";
  menu.style.top = Math.max(8, Math.min(innerHeight - menu.offsetHeight - 8, box.bottom + 8)) + "px";
  menu.querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
}

function close() {
  if (menu.contains(document.activeElement)) opener.focus({ preventScroll: true });
  menu.hidden = true;
}

menu.addEventListener("click", async ({ target }) => {
  const access = target.closest("[data-state]")?.dataset.state;
  if (!access) return;
  const [machine, index, changed] = about;
  const evict = access !== "use" && byId("access-evict").checked;
  if (evict && !confirm(t("Stop the jobs on this GPU now?"))) return;
  close();
  await setAccess(machine, index, access, { note: byId("access-note").value, evict });
  changed();
});
document.addEventListener("pointerdown", ({ target }) => !target.closest("#access-menu") && close());
document.addEventListener("keydown", ({ key }) => key === "Escape" && close());
