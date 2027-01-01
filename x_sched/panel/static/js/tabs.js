/* The pages of the dashboard. The address ends in the name of the open one, as in "/#timeline". */
import { byId, setHidden, setText } from "./dom.js";
import { t } from "./i18n.js";
import { state } from "./state.js";

const TITLES = { overview: t("Overview"), timeline: t("Timeline"), rules: t("Rules") };
const scrolled = {}; // page → how far down the visitor was

/** Call `opened` whenever a page is opened, also now. */
export function startTabs(opened) {
  const open = () => {
    scrolled[state.tab] = scrollY;
    const wanted = location.hash.slice(1);
    state.tab = wanted in TITLES ? wanted : "overview";
    setText(byId("page-title"), TITLES[state.tab]);
    for (const name of Object.keys(TITLES)) setHidden(byId("page-" + name), name !== state.tab);
    for (const link of document.querySelectorAll(".tabs a")) {
      if (link.hash === "#" + state.tab) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    opened();
    scrollTo(0, scrolled[state.tab] || 0);
  };
  addEventListener("hashchange", open);
  open();
}
