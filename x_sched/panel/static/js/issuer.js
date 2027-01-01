/* Who submitted a job: a coding agent, or a person. The Hub knows it from the session that ran the command. */
import { escapeHtml as esc } from "./dom.js";
import { t } from "./i18n.js";

/* The part of the session before the colon → name and color */
const AGENTS = {
  antigravity: ["Antigravity", "#14b8a6"],
  agy: ["Antigravity", "#14b8a6"],
  claude: ["Claude Code", "#3b82f6"],
  "claude-code": ["Claude Code", "#3b82f6"],
  codex: ["Codex", "#d97706"],
  opencode: ["OpenCode", "#8b5cf6"],
  cursor: ["Cursor", "#6366f1"],
  windsurf: ["Windsurf", "#6366f1"],
  gemini: ["Gemini CLI", "#0ea5e9"],
  "gemini-cli": ["Gemini CLI", "#0ea5e9"],
  kimi: ["Kimi", "#f43f5e"],
  aider: ["Aider", "#10b981"],
  cline: ["Cline", "#10b981"],
  agent: ["Agent", "#10b981"],
};

/** { name, color, text }, where `text` has all that is known. The name is empty if nothing is. */
export function issuerOf(job) {
  const session = String(job.issuer_session || "");
  const label = String(job.issuer_label || "");
  const channel = String(job.submitted_via || "");
  let [name, color] = AGENTS[session.split(":")[0].toLowerCase()] || [];
  if (!name && /^card\b/.test(channel)) [name, color] = [t("Card"), "#d97706"];
  if (!name && channel === "mcp") [name, color] = ["MCP", "#10b981"];
  if (!name && label) [name, color] = [t("Manual"), "var(--text-2)"];
  const person = /^[^@\s]+@[^@\s]+$/.test(label); // user@host says no more than the session
  const text = [
    name,
    session && t("session {0}", session),
    label && !(session && person) && t("by {0}", label),
    channel && channel !== "direct" && !(session && channel === "manual") && t("via {0}", channel),
  ];
  return { name, color, text: text.filter(Boolean).join(" · ") };
}

export function issuerBadge(job) {
  const { name, color, text } = issuerOf(job);
  return name ? `<span class="issuer" style="--c:${color}" title="${esc(text)}">${esc(name)}</span>` : "";
}
