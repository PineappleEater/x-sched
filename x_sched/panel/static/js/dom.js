/* Helpers for the elements of the page. Setting a value that is there already does nothing, so nothing flickers and no transition starts again. */

export const byId = (id) => document.getElementById(id);

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
export const escapeHtml = (value) => String(value ?? "").replace(/[&<>"]/g, (c) => ESCAPES[c]);

export function setText(node, value) {
  const text = String(value);
  if (node && node.textContent !== text) node.textContent = text;
}

export function setHidden(node, hidden) {
  if (node && node.hidden !== hidden) node.hidden = hidden;
}

export function setStyle(node, name, value) {
  if (node && node.style[name] !== value) node.style[name] = value;
}

const shown = new WeakMap();

/** Show `html` in `node`. Elements that are still wanted stay in place with their focus, scroll position and open state. */
export function setHtml(node, html) {
  if (!node || shown.get(node) === html) return;
  shown.set(node, html);
  const template = document.createElement("template");
  template.innerHTML = html;
  patchChildren(node, template.content);
}

const isElement = (node) => node.nodeType === Node.ELEMENT_NODE;
const keyOf = (node) => (isElement(node) && (node.id || node.dataset.key)) || "";
const sameKind = (a, b) => a.nodeName === b.nodeName && keyOf(a) === keyOf(b);

/** The node itself, or the first one after it that did not come from a script with the mark `data-added`. */
function own(node) {
  while (node && isElement(node) && "added" in node.dataset) node = node.nextSibling;
  return node;
}

function patchChildren(node, wanted) {
  const wants = [...wanted.childNodes];
  const wantedKeys = new Set(wants.map(keyOf));
  const keyed = new Map();
  for (const child of [...node.childNodes]) {
    const key = keyOf(child);
    if (key && !wantedKeys.has(key)) child.remove();
    else if (key) keyed.set(key, child);
  }
  let next = own(node.firstChild);
  for (const want of wants) {
    const key = keyOf(want);
    const have = key ? keyed.get(key) : next;
    keyed.delete(key);
    if (have && sameKind(have, want)) {
      if (have === next) next = own(next.nextSibling);
      else node.insertBefore(have, next);
      patch(have, want);
    } else {
      node.insertBefore(want, next);
    }
  }
  while (next) {
    const gone = next;
    next = own(next.nextSibling);
    gone.remove();
  }
}

function patch(node, want) {
  if (!isElement(node)) {
    if (node.nodeValue !== want.nodeValue) node.nodeValue = want.nodeValue;
    return;
  }
  if ("keep" in node.dataset) return; // a script looks after this one
  const keepsOpen = node.nodeName === "DETAILS";
  for (const { name } of [...node.attributes]) {
    if (!want.hasAttribute(name) && !(keepsOpen && name === "open")) node.removeAttribute(name);
  }
  for (const { name, value } of want.attributes) {
    if (node.getAttribute(name) !== value && !(keepsOpen && name === "open")) node.setAttribute(name, value);
  }
  if (node.nodeName === "INPUT" && node !== document.activeElement && node.value !== want.value) node.value = want.value;
  patchChildren(node, want);
}
