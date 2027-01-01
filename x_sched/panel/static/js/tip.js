/* A box with more about what is under the pointer. An element has the text in `data-tip`; a chart shows and hides the box itself. */
import { escapeHtml } from "./dom.js";

const box = document.createElement("div");
box.className = "tip";
box.hidden = true;
box.setAttribute("role", "tooltip");
document.body.append(box);

/** Show the box beside an area of the window, or beside a point as { x, y }. It stays inside the window. */
export function showTip(html, { x, y, left = x, right = x, top = y, bottom = y }) {
  box.innerHTML = html;
  box.hidden = false;
  const { offsetWidth: width, offsetHeight: height } = box;
  box.style.left = Math.max(8, right + 12 + width < innerWidth ? right + 12 : left - 12 - width) + "px";
  box.style.top = Math.max(8, Math.min(innerHeight - height - 8, (top + bottom - height) / 2)) + "px";
}

export function hideTip() {
  changes.disconnect();
  owner = null;
  box.hidden = true;
}

let owner = null; // the element whose text is in the box
const changes = new MutationObserver(() => show(owner));

/** Show the text of an element, also if it changes meanwhile. */
function show(node) {
  hideTip();
  if (!node?.dataset.tip) return;
  owner = node;
  showTip(escapeHtml(node.dataset.tip).replaceAll("\n", "<br>"), node.getBoundingClientRect());
  changes.observe(node, { attributeFilter: ["data-tip"] });
}

document.addEventListener("pointerover", ({ target }) => {
  const node = target.closest("[data-tip]");
  if (node || owner) show(node); // the pointer may stand still, and a line of a chart come under it
});
document.addEventListener("pointerout", ({ relatedTarget }) => relatedTarget || hideTip()); // it has left the window
document.addEventListener("focusin", ({ target }) => target.matches(":focus-visible") && show(target.closest("[data-tip]")));
document.addEventListener("focusout", hideTip);
addEventListener("scroll", hideTip, { passive: true, capture: true });
