/* Texts in the language of the visitor. The code has the English text, and static/i18n/zh.json the Chinese one for it. */

const asked = new URLSearchParams(location.search).get("lang") || localStorage.dash_lang || navigator.language;
export const language = /^zh/i.test(asked) ? "zh" : "en";

const load = async (url) => (await fetch(url)).json();
const texts = language === "en" ? {} : await load(`/static/i18n/${language}.json`).catch(() => ({}));

/** A text with `values` in its gaps {0}, {1}, … */
export const t = (english, ...values) => (texts[english] || english).replace(/\{(\d)\}/g, (_, n) => values[n] ?? "");

document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
for (const node of document.querySelectorAll("[data-t]")) node.textContent = t(node.textContent.trim());
for (const node of document.querySelectorAll("[aria-label]")) node.ariaLabel = t(node.ariaLabel);

export function setLanguage(next) {
  localStorage.dash_lang = next;
  const url = new URL(location.href);
  url.searchParams.delete("lang");
  history.replaceState(null, "", url);
  location.reload();
}
