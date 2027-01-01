/* The highlight in a row of buttons (.seg). It slides to the chosen button, and can be dragged to another one. */
import { onDrag } from "./drag.js";

const chosen = (seg) => seg.querySelector(':scope > button[aria-pressed="true"]');

function place(seg, button, x = button?.offsetLeft) {
  if (!button?.offsetWidth) return; // not on the screen
  const thumb = seg.querySelector(":scope > .thumb");
  Object.assign(thumb.style, { width: button.offsetWidth + "px", height: button.offsetHeight + "px", transform: `translate(${x}px, ${button.offsetTop}px)` });
}

const sizes = new ResizeObserver((entries) => entries.forEach(({ target }) => place(target, chosen(target))));

/** Give a row of buttons its highlight, and move it to the button that is chosen now. Call it after the row was drawn. */
export function slideTo(seg) {
  if (!seg.querySelector(":scope > .thumb")) {
    const thumb = document.createElement("span");
    thumb.className = "thumb";
    thumb.dataset.added = "";
    seg.prepend(thumb);
    onDrag(seg, ({ target }) => startDrag(seg, target));
    sizes.observe(seg);
  }
  place(seg, chosen(seg));
}

function startDrag(seg, target) {
  const from = chosen(seg);
  if (!from || target.closest("button") !== from) return null;
  const start = from.offsetLeft;
  let over = from;
  return {
    move(distance) {
      const x = Math.max(0, Math.min(seg.clientWidth - from.offsetWidth, start + distance));
      const middle = x + from.offsetWidth / 2;
      over = [...seg.querySelectorAll(":scope > button:enabled")].find((button) => middle >= button.offsetLeft && middle < button.offsetLeft + button.offsetWidth) || over;
      place(seg, from, x);
    },
    end(finished) {
      if (finished && over !== from) over.click();
      else place(seg, from);
    },
  };
}
