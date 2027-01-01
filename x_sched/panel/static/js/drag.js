/* Dragging with a mouse, a pen or a finger. */

const THRESHOLD = 4; // pixels before a press counts as dragging

/** `start(event)` gets every press on `node`. It returns what to do if the visitor drags: { move(distance, event), end(finished, event) }. */
export function onDrag(node, start) {
  node.addEventListener("pointerdown", (press) => {
    const drag = press.button === 0 && start(press);
    if (!drag) return;
    let moved = false;
    const move = (event) => {
      const distance = event.clientX - press.clientX;
      if (!moved && Math.abs(distance) < THRESHOLD) return;
      if (!moved) node.setPointerCapture(press.pointerId); // from here on the elements below get no click
      moved = true;
      drag.move(distance, event);
    };
    const end = (event) => {
      node.removeEventListener("pointermove", move);
      node.removeEventListener("pointerup", end);
      node.removeEventListener("pointercancel", end);
      if (moved) drag.end(event.type === "pointerup", event);
    };
    node.addEventListener("pointermove", move);
    node.addEventListener("pointerup", end);
    node.addEventListener("pointercancel", end);
  });
}
