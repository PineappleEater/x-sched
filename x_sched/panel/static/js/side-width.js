/* The side bar can be made wider or narrower, and folded away. The head of index.html puts both back when the page opens. */
import { byId } from "./dom.js";

const { documentElement: root } = document;
const side = byId("side");
const resizer = byId("side-resizer");

function setWidth(width) {
  localStorage.dash_side_w = Math.round(Math.max(160, Math.min(520, width)));
  root.style.setProperty("--side-width", localStorage.dash_side_w + "px");
}
resizer.addEventListener("pointerdown", ({ pointerId }) => resizer.setPointerCapture(pointerId));
resizer.addEventListener("pointermove", ({ clientX, pointerId }) => resizer.hasPointerCapture(pointerId) && setWidth(clientX));
resizer.addEventListener("dblclick", () => {
  delete localStorage.dash_side_w;
  root.style.removeProperty("--side-width");
});
resizer.addEventListener("keydown", ({ key }) => {
  const step = { ArrowLeft: -16, ArrowRight: 16 }[key];
  if (step) setWidth(side.offsetWidth + step);
});

byId("side-toggle").addEventListener("click", () => {
  localStorage.dash_side = root.classList.toggle("folded") ? "collapsed" : "";
});
