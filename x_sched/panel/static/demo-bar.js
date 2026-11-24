/* Interactive Demo Scenario Bar — loaded strictly when window.__DASH_CONFIG.demo === true */
(() => {
  const C = window.__DASH_CONFIG;
  if (!C || !C.demo) return;

  const ICONS = {
    storm: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#58a6ff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    lend: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#e3b341" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    guard: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#f0883e" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    fix: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#3fb950" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2z"/></svg>',
    fast: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 19 22 12 13 5 13 19"/><polygon points="2 19 11 12 2 5 2 19"/></svg>',
    reset: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>',
  };

  const STYLE = `
    #xsched-demo-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
      margin: 0 0 16px; padding: 10px 13px;
      border-radius: 11px;
      border: 1px solid color-mix(in srgb, var(--line-0, #3987e5) 32%, var(--border));
      background: linear-gradient(135deg, color-mix(in srgb, var(--line-0, #3987e5) 9%, var(--surface)), color-mix(in srgb, var(--surface-2) 85%, var(--surface)));
      box-shadow: inset 0 1px 0 rgba(255,255,255,0.06), 0 2px 10px rgba(0,0,0,0.16);
      font-size: 12px;
    }
    :root[data-theme="light"] #xsched-demo-bar {
      box-shadow: 0 1px 3px rgba(15,23,42,0.06), 0 4px 12px rgba(42,120,214,0.06);
    }
    #xsched-demo-bar .db-badge {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 3px 9px; border-radius: 999px; margin-right: 4px;
      background: color-mix(in srgb, var(--line-0, #3987e5) 14%, var(--surface));
      border: 1px solid color-mix(in srgb, var(--line-0, #3987e5) 34%, transparent);
      font-family: var(--mono); font-size: 11px; font-weight: 700;
      color: var(--line-0, #3987e5); letter-spacing: 0.02em; white-space: nowrap;
    }
    #xsched-demo-bar .db-dot {
      width: 6.5px; height: 6.5px; border-radius: 50%;
      background: var(--ok, #2ea56a); box-shadow: 0 0 8px var(--ok, #2ea56a);
    }
    #xsched-demo-bar .db-btn {
      all: unset; cursor: pointer;
      display: inline-flex; align-items: center; gap: 5.5px;
      padding: 4.5px 9.5px; border-radius: 7px; font-weight: 550;
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      transition: transform .12s ease, border-color .15s ease, background-color .15s ease, box-shadow .15s ease;
      white-space: nowrap;
    }
    #xsched-demo-bar .db-btn svg { flex: none; }
    #xsched-demo-bar .db-btn:hover { background: var(--hover); border-color: var(--line-0, #3987e5); transform: translateY(-1px); }
    #xsched-demo-bar .db-btn.primary {
      background: color-mix(in srgb, var(--line-0, #3987e5) 15%, var(--surface));
      border-color: color-mix(in srgb, var(--line-0, #3987e5) 65%, var(--border));
    }
    #xsched-demo-bar .db-btn.warn { border-color: color-mix(in srgb, var(--warn, #d29922) 55%, var(--border)); }
    #xsched-demo-bar .db-btn.good { border-color: color-mix(in srgb, var(--ok, #2ea56a) 55%, var(--border)); }
    #xsched-demo-bar .db-toast {
      flex: 1 1 100%; margin-top: 3px; padding: 7.5px 12px; border-radius: 7px;
      background: color-mix(in srgb, var(--bg) 62%, var(--surface));
      border: 1px solid var(--border); border-left: 3px solid var(--line-0, #3987e5);
      color: var(--text); font-family: var(--mono); font-size: 11.5px; line-height: 1.5;
    }
    #xsched-demo-bar .db-toast.warn { border-left-color: var(--warn, #d29922); }
    #xsched-demo-bar .db-toast.good { border-left-color: var(--ok, #2ea56a); }
    #xsched-demo-bar .db-hi {
      display: inline-block; padding: 0 5px; border-radius: 4px; font-weight: 700;
      background: color-mix(in srgb, var(--ok, #2ea56a) 18%, transparent); color: var(--ok, #3fb950);
    }
    #xsched-demo-bar .db-hi.w {
      background: color-mix(in srgb, var(--warn, #d29922) 20%, transparent); color: var(--warn, #e3b341);
    }
  `;

  const COPY = {
    en: {
      badge: "LIVE DEMO · x-kernel",
      storm: "Launch 18-Job Storm",
      lend: "Lend Shared GPU",
      guard: "4m Waste Guard",
      fix: "perf_kit Auto-Resume",
      fast: "+15m",
      reset: "Reset",
      idle: "Interactive synthetic 4-node lab backed by real x-kernel solver — click any scenario above to watch sub-ms dispatch, pin softening, live lending & waste protection.",
    },
    zh: {
      badge: "交互演示 · x-kernel",
      storm: "推入 18 作业洪峰",
      lend: "在线借出共享卡",
      guard: "4 分钟空转止损",
      fix: "perf_kit 自动恢复",
      fast: "+15m",
      reset: "重置",
      idle: "由真实 x-kernel 求解器驱动的 4 节点合成实验室 — 点击上方任意剧本，实时观察毫秒级调度、智能解钉、在线借卡与低效止损。",
    },
  };

  let lastMsg = null;
  let lastLevel = "info";

  function formatToast(txt, level) {
    const esc = txt.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/->/g, "→");
    const cls = level === "warn" ? "db-hi w" : "db-hi";
    return esc
      .replace(/(\d+\.\d+\s*ms|\d+\.\d+%|v\d+|9% GPU \/ 16 cores CPU|9% GPU|0 failures|0 running jobs killed|0 失败|在跑作业未中断)/g,
        `<span class="${cls}">$1</span>`);
  }

  function render() {
    const bar = document.getElementById("xsched-demo-bar");
    if (!bar) return;
    const t = COPY[window.__LANG === "zh" ? "zh" : "en"];
    const raw = lastMsg ? (lastMsg[window.__LANG === "zh" ? "zh" : "en"] || lastMsg.en) : t.idle;
    bar.innerHTML =
      `<span class="db-badge"><span class="db-dot"></span>${t.badge}</span>` +
      `<button class="db-btn primary" data-demo-act="storm">${ICONS.storm}<span>${t.storm}</span></button>` +
      `<button class="db-btn" data-demo-act="lend">${ICONS.lend}<span>${t.lend}</span></button>` +
      `<button class="db-btn warn" data-demo-act="guard">${ICONS.guard}<span>${t.guard}</span></button>` +
      `<button class="db-btn good" data-demo-act="fix">${ICONS.fix}<span>${t.fix}</span></button>` +
      `<button class="db-btn" data-demo-act="fast">${ICONS.fast}<span>${t.fast}</span></button>` +
      `<button class="db-btn" data-demo-act="reset">${ICONS.reset}<span>${t.reset}</span></button>` +
      `<div class="db-toast ${lastLevel}" id="xsched-demo-toast">${formatToast(raw, lastLevel)}</div>`;
  }

  async function trigger(action) {
    try {
      const r = await fetch("/api/demo/action", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      const data = await r.json();
      if (data.banner) {
        lastMsg = data.banner;
        lastLevel = data.level || "info";
      }
      render();
      if (typeof refreshLive === "function") try { await refreshLive(); } catch {}
      if (typeof refreshSlow === "function") try { await refreshSlow(); } catch {}
      if (typeof loadKpiHistory === "function") try { await loadKpiHistory(); } catch {}
      if (typeof loadHist === "function") try { await loadHist(); } catch {}
      if (typeof wa === "function") try { await wa(); } catch {}
      if (typeof loadTimeline === "function" && window.V8TAB === "timeline") try { await loadTimeline(); } catch {}
      if (typeof ka === "function" && window.V8TAB === "policy") try { ka(); } catch {}
    } catch (e) {
      console.error("demo action", e);
    }
  }

  window.__demoBarRefresh = render;
  window.__demoTrigger = trigger;

  function mount() {
    const st = document.createElement("style");
    st.textContent = STYLE;
    document.head.appendChild(st);
    const main = document.getElementById("main");
    const head = main && main.querySelector(".page-head");
    if (!head || document.getElementById("xsched-demo-bar")) return;
    const bar = document.createElement("div");
    bar.id = "xsched-demo-bar";
    head.after(bar);
    bar.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-demo-act]");
      if (b) trigger(b.dataset.demoAct);
    });
    render();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", mount);
  else mount();
})();
