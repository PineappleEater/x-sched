---
name: x-sched-deploy
description: One-click cluster discovery, single-file `cluster.json` generation, and zero-root deployment of the `x-sched` GPU/CPU scheduler, SSH reverse tunnels, self-updating node agents, and live bilingual dashboard. Use when asked to install, deploy, initialize, or add a server/GPU node to `x-sched`.
---

# `x-sched-deploy` — One-Click Cluster Setup & Node Onboarding Skill

Deploy or expand an `x-sched` GPU/CPU cluster across a single workstation or a heterogeneous multi-server lab **without root privileges, Docker, Slurm, or installing packages on remote compute nodes**.

Everything is driven by **one declarative file** (`~/.xkernel/cluster.json`) and **one idempotent command** (`x-sched up`).

## Safety & Privacy Rules
1. **Never read or print SSH private keys or `.key` secret contents** — only inspect `Host ` aliases in `~/.ssh/config` and file permissions.
2. **Never kill external processes** on shared servers; default shared lab machines to `"slot_mode": "shared"`.
3. Always use `-o BatchMode=yes -o ConnectTimeout=8` when probing SSH hosts so unreachable hosts fail fast instead of hanging.

---

## Step-by-Step Deployment Workflow

### Step 1: Ensure `x-sched` Is Installed on the Orchestrator
Run on the machine that will host the Hub & Web Panel (your workstation, an always-on lab box, or your laptop for local-only use):
```bash
python3 -V   # requires Python >= 3.10 (zero third-party runtime dependencies)
x-sched --version || pip install -e .
```
*(If installing directly from GitHub without a local clone: `pip install "git+https://github.com/PineappleEater/x-sched.git"`.)*

### Step 2: Non-Destructive Hardware & SSH Discovery
1. If the user has not already listed their machines, list SSH aliases (`grep -E '^Host ' ~/.ssh/config` — ignore `*`) and ask which hosts to include (or proceed with single-machine local mode).
2. Probe each candidate host with a read-only 8s check:
   ```bash
   ssh -o BatchMode=yes -o ConnectTimeout=8 <ssh_alias> \
     'hostname; python3 -V; nproc; free -g | awk "/Mem:/{print \$2}"; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>/dev/null || echo NO_GPU'
   ```
3. Ask **one** concise confirmation question if anything is ambiguous:
   - Which nodes are **dedicated** (`"slot_mode": "owned"`) vs **shared with external colleagues** (`"slot_mode": "shared"`, plus `baseline_cards` soft quota)?
   - What workspace directory should jobs run in on each node (e.g. `~/workspace` or `/data/<user>/workspace`)?

### Step 3: Write the Single Config File (`~/.xkernel/cluster.json`)
You can scaffold a starter config with:
```bash
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --work ~/workspace
```
Or write `~/.xkernel/cluster.json` directly using the discovered topology:
```json
{
  "cluster_name": "my-lab",
  "state_dir": "~/.xkernel",
  "hub": {
    "host": "workstation",
    "ssh": "",
    "listen": "127.0.0.1:18800",
    "panel_port": 8791,
    "work": "~/workspace"
  },
  "defaults": {
    "slot_mode": "shared",
    "auto_update": true,
    "perf_gate_mode": "warn"
  },
  "nodes": {
    "workstation": {
      "ssh": "",
      "pool": "pool:local",
      "work": "~/workspace",
      "slot_mode": "owned",
      "tunnel": false,
      "baseline_cards": 1
    },
    "gpu-a800": {
      "ssh": "gpu-a800",
      "pool": "pool:a800",
      "work": "~/workspace",
      "data": "/data/datasets",
      "slot_mode": "shared",
      "tunnel": true,
      "baseline_cards": 2,
      "extra_path": ["~/.local/bin"]
    }
  },
  "lines": {
    "default": 1.0,
    "vision": 1.0,
    "llm": 1.0
  },
  "line_prefixes": {
    "vis-": "vision",
    "llm-": "llm"
  },
  "ui": {
    "panel_to_xk": {},
    "skip_hosts": ["colab"]
  }
}
```
**Key design notes**:
- **Zero remote install**: Remote SSH nodes (`"ssh": "<alias>"`) only need `python3` (>=3.10). `x-sched up` streams the standalone single-file `agent.py` + `0600` HMAC key automatically.
- **Zero firewall ports**: `"tunnel": true` (default for remote nodes) establishes a background `ssh -R 18800:127.0.0.1:18800` reverse tunnel from the Hub host so compute nodes behind NAT/campus firewalls talk to `http://127.0.0.1:18800` locally.
- **`perf_gate_mode`**: `"warn"` lets new users submit jobs immediately while printing efficiency guidance; switch to `"enforce"` once the team wants strict anti-waste receipts on large GPU batches (`>= 15 GPU-h`).

### Step 4: Compile, Bring Up & Verify (`x-sched up`)
1. Dry-run first to validate syntax:
   ```bash
   x-sched up ~/.xkernel/cluster.json --dry-run
   ```
2. Launch Hub, Bilingual Web Panel, SSH reverse tunnels, and all Node Agents:
   ```bash
   x-sched up ~/.xkernel/cluster.json
   ```
3. Activate client environment & verify heartbeats + smoke job:
   ```bash
   source ~/.xkernel/env.sh
   xctl status
   xctl submit --name xk-smoke --gpu-gib 0 --cpu 1 --est-h 0.01 --cmd "hostname && date"
   ```
4. Tell the user:
   - **Web Dashboard**: `http://127.0.0.1:8791` (supports 1-click `EN / ZH` language toggle and live GPU Usable / Lent / Off controls; if Hub is on a remote server, forward with `ssh -L 8791:127.0.0.1:8791 <hub-host>`).
   - **Shell setup**: add `source ~/.xkernel/env.sh` to `~/.bashrc` or `~/.zshrc`.
   - **Optional auto-heal cron** (re-establishes tunnels & daemons automatically after reboots without disturbing running jobs):
     Offer the `keepalive_cron` line printed by `x-sched up` before modifying `crontab`.

---

## Day-2 Operations Cheat Sheet
- **Add or edit a node**: Edit `~/.xkernel/cluster.json` and re-run `x-sched up ~/.xkernel/cluster.json` (idempotent: preserves existing HMAC keys, running jobs, and Web Panel GPU lending state; existing agents self-update via SHA check).
- **Check / heal SSH reverse tunnels**: `x-sched tunnel ~/.xkernel/cluster.json --check` (or omit `--check` to heal dead tunnels).
- **Re-render configs without touching processes**: `x-sched render ~/.xkernel/cluster.json`.
- **Stop control plane cleanly (leaves active training jobs untouched)**: `x-sched down ~/.xkernel/cluster.json`.
