/* Interactive Demo Scenario Bar — loaded strictly when window.__DASH_CONFIG.demo === true */
(() => {
  const C = window.__DASH_CONFIG;
  if (!C || !C.demo) return;

  const STYLE = `
    #xsched-demo-bar {
      display: flex; flex-wrap: wrap; align-items: center; gap: 6px;
      margin: 0 0 14px; padding: 9px 12px;
      border-radius: 10px; border: 1px solid color-mix(in srgb, var(--line-0, #3987e5) 36%, var(--border));
      background: linear-gradient(135deg, color-mix(in srgb, var(--line-0, #3987e5) 10%, var(--surface)), var(--surface-2));
      font-size: 12px;
    }
    #xsched-demo-bar .db-badge {
      display: inline-flex; align-items: center; gap: 6px; font-weight: 700;
      color: var(--line-0, #3987e5); letter-spacing: 0.02em; margin-right: 2px; white-space: nowrap;
    }
    #xsched-demo-bar .db-dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok, #2ea56a); box-shadow: 0 0 8px var(--ok, #2ea56a); }
    #xsched-demo-bar .db-btn {
      all: unset; cursor: pointer; padding: 4px 8px; border-radius: 6px; font-weight: 500;
      border: 1px solid var(--border-strong); background: var(--surface); color: var(--text);
      transition: transform .12s ease, border-color .15s ease, background .15s ease; white-space: nowrap;
    }
    #xsched-demo-bar .db-btn:hover { background: var(--hover); border-color: var(--line-0, #3987e5); transform: translateY(-1px); }
    #xsched-demo-bar .db-btn.primary { background: color-mix(in srgb, var(--line-0, #3987e5) 18%, var(--surface)); border-color: var(--line-0, #3987e5); }
    #xsched-demo-bar .db-btn.warn { border-color: color-mix(in srgb, var(--warn, #d29922) 60%, var(--border)); }
    #xsched-demo-bar .db-btn.good { border-color: color-mix(in srgb, var(--ok, #2ea56a) 60%, var(--border)); }
    #xsched-demo-bar .db-toast {
      flex: 1 1 100%; margin-top: 2px; padding: 7px 11px; border-radius: 6px;
      background: var(--surface); border-left: 3px solid var(--line-0, #3987e5);
      color: var(--text); font-family: var(--mono); font-size: 11.5px; line-height: 1.5;
    }
    #xsched-demo-bar .db-toast.warn { border-left-color: var(--warn, #d29922); }
    #xsched-demo-bar .db-toast.good { border-left-color: var(--ok, #2ea56a); }
  `;

  const COPY = {
    en: {
      badge: "LIVE DEMO · x-kernel",
      storm: "⚡ Launch 18-Job Storm",
      lend: "🤝 Lend Shared GPU",
      guard: "🛡️ 4m Waste Guard",
      fix: "✨ perf_kit Auto-Resume",
      fast: "⏩ +15m",
      reset: "↺ Reset",
      idle: "Interactive synthetic 4-node lab powered by the real x-kernel solver — click any scenario above to watch live scheduling, pin softening, policy edits, and waste protection.",
    },
    zh: {
      badge: "交互演示 · x-kernel",
      storm: "⚡ 推入 18 作业洪峰",
      lend: "🤝 在线借出共享卡",
      guard: "🛡️ 触发 4 分钟空转止损",
      fix: "✨ perf_kit 修复自动恢复",
      fast: "⏩ 快进 15 分钟",
      reset: "↺ 重置集群",
      idle: "由真实 x-kernel 求解器驱动的 4 节点合成实验室 — 点击上方任意剧本，实时观察毫秒级调度、智能解钉、让卡与低效自动止损。",
    },
  };

  let lastMsg = null;
  let lastLevel = "info";

  function render() {
    const bar = document.getElementById("xsched-demo-bar");
    if (!bar) return;
    const t = COPY[window.__LANG === "zh" ? "zh" : "en"];
    bar.innerHTML =
      `<span class="db-badge"><span class="db-dot"></span>${t.badge}</span>` +
      `<button class="db-btn primary" data-demo-act="storm">${t.storm}</button>` +
      `<button class="db-btn" data-demo-act="lend">${t.lend}</button>` +
      `<button class="db-btn warn" data-demo-act="guard">${t.guard}</button>` +
      `<button class="db-btn good" data-demo-act="fix">${t.fix}</button>` +
      `<button class="db-btn" data-demo-act="fast">${t.fast}</button>` +
      `<button class="db-btn" data-demo-act="reset">${t.reset}</button>` +
      `<div class="db-toast ${lastLevel}" id="xsched-demo-toast">${lastMsg ? (lastMsg[window.__LANG === "zh" ? "zh" : "en"] || lastMsg.en) : t.idle}</div>`;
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
      // Force immediate panel refresh across live, snapshot, sparklines, trends, timeline, and policy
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
