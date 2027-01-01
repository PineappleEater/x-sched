---
name: x-sched-deploy
description: Zero-root setup, SSH node onboarding, and coding-agent wiring for `x-sched` — turns a laptop/workstation or a lab Linux host plus any SSH GPU servers into one agent-native queue in minutes without Docker, Slurm, or a dedicated orchestrator box.
---

# `x-sched-deploy` — Zero-Friction Cluster Setup & Agent Wiring

Turn a single workstation or a mixed lab of SSH GPU servers into a unified agent-native queue **without root privileges, Docker, Slurm, dedicated orchestrator hardware, or installing packages on remote nodes**.

## Safety & Privacy Rules
1. **Never read or print SSH private keys or `.key` secret contents** — only inspect `Host ` aliases in `~/.ssh/config`.
2. **Never kill external processes** on shared servers; default shared lab servers to `slot_mode="shared"`.
3. Always use `-o BatchMode=yes -o ConnectTimeout=8` when probing SSH hosts so unreachable hosts fail fast.

## Choose the Simplest Topology (No Dedicated Orchestrator Needed)
- **Setup 1 — Laptop / Workstation Direct (default for solo users)**:
  Run `x-sched up` on your laptop or main workstation and add remote GPU servers with `x-sched node add <ssh-host>`. Remote jobs keep running on their nodes while your laptop sleeps. After it wakes, the Hub connects to the nodes again on its own.
- **Setup 2 — Always-On Lab Linux Server (best for teams / 24/7 queues)**:
  Run `x-sched up` once on your most reliable lab Linux host (even a CPU-only login node or one of the GPU servers), then `x-sched node add <other-server>`.

## Step-by-Step Setup

### 1. Install `x-sched` (Python 3.10+, Zero Runtime Dependencies)
```bash
x-sched --version || pip install x-sched
# Or from GitHub: pip install "git+https://github.com/PineappleEater/x-sched.git"
```

### 2. Start Hub, Web Dashboard & Local Agent (Auto-Initializes on First Run)
```bash
x-sched up
```
Auto-probes local GPUs, writes `~/.xkernel/cluster.json` + `~/.xkernel/xctl.json` (no `source env.sh` needed in future terminals), and launches:
- Hub API at `http://127.0.0.1:18800`
- Bilingual Web Dashboard at `http://127.0.0.1:8791`. `up` prints its sign-in link (`/?token=...`); `x-sched up --json` has it in `panel.url`

### 3. Onboard Remote SSH GPU Servers in One Command
If the user hasn't named their servers, list aliases with `grep -E '^Host ' ~/.ssh/config` (ignore `*`) and confirm which hosts to add. Then run (or call MCP tool `add_node`):
```bash
x-sched node add gpu01                     # auto-probes GPUs, CPU, RAM, workspace & deploys agent
x-sched node add gpu02 --slot-mode owned   # for a dedicated server with no external colleagues
```
Run the same command again after a hardware change, also with the name of this machine. It keeps the other settings of the node, such as limits that you have lowered.
Remote nodes only need `python3 >= 3.10` and SSH access — `x-sched` streams the standalone single-file `agent.py` and HMAC key automatically.

### 4. Wire Coding Agents (All 3 Bundled Skills + MCP with Agent Identity)
Installs `x-sched`, `x-sched-perf`, and `x-sched-deploy` skills AND configures the `x-sched mcp` server with `XSCHED_AGENT` set automatically:
```bash
x-sched install-agent --claude             # Claude Code (~/.claude/skills + ~/.claude.json)
x-sched install-agent --codex              # Codex (~/.codex/skills + ~/.codex/config.toml)
x-sched install-agent --cursor             # Cursor (~/.agents/skills + ~/.cursor/mcp.json)
x-sched install-agent --opencode           # OpenCode (~/.config/opencode/skills + opencode.json)
x-sched install-agent --antigravity        # Antigravity (~/.agents/skills + MCP snippet)
```

### 5. Verify with a 2-Second Smoke Job (Including Session Badge)
```bash
x-sched status
x-sched run --cpu-only --wait -- hostname
```
Give the user the Dashboard link that `x-sched up` printed, including its token (if Hub is on a remote server, forward the port first with `ssh -L 8791:127.0.0.1:8791 <hub-host>`). Without the link the Dashboard only shows a sign-in page. Do not post the link anywhere else. Hovering the agent badge next to the job name confirms the agent name and session ID.

## Day-2 Cheat Sheet
- **Add / remove a node**: `x-sched node add <host>` / `x-sched node rm <host>`. `rm` stops the agent there; jobs that still run go on.
- **A node is offline**: the Hub keeps trying to connect, and `x-sched status` says what went wrong. After three refused logins it stops: fix `ssh <host>`, then run `x-sched up`.
- **Re-sync after editing `~/.xkernel/cluster.json`**: `x-sched up` (idempotent; preserves running jobs & lending policy)
- **Stop control plane cleanly (leaves active jobs running)**: `x-sched down`
- **Enable strict lab efficiency governance (optional)**: `x-sched init --policy-profile strict-lab`
