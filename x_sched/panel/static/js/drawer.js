/* The panels that slide in from the right: the alerts, and a machine. Only one is open at a time. */
import { byId } from "./dom.js";

const scrim = byId("scrim");
let open = null;
let returnTo = null;

/** `draw` fills the drawer, which then knows that it is open. */
export function openDrawer(id, draw) {
  closeDrawer();
  returnTo = document.activeElement;
  open = byId(id);
  open.hidden = scrim.hidden = false;
  draw();
  open.querySelector(".close").focus({ preventScroll: true });
}

export function closeDrawer() {
  if (!open) return;
  open.hidden = scrim.hidden = true;
  open = null;
  if (returnTo?.isConnected) returnTo.focus({ preventScroll: true });
}

export const isOpen = (id) => open?.id === id;

scrim.addEventListener("click", closeDrawer);
document.addEventListener("click", ({ target }) => target.closest(".drawer .close") && closeDrawer());
document.addEventListener("keydown", ({ key }) => key === "Escape" && closeDrawer());
