<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched — Microkernel GPU/CPU compute scheduler powered by x-kernel" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Zero Deps](https://img.shields.io/badge/Runtime%20Deps-0%20(stdlib%20only)-199e70?style=flat-square)](#architecture)
[![Bilingual](https://img.shields.io/badge/Dashboard-EN%20%2F%20%E4%B8%AD%E6%96%87-7c3aed?style=flat-square)](#bilingual-dashboard-gallery)
[![License: MIT](https://img.shields.io/badge/License-MIT-d95926?style=flat-square)](LICENSE)

<p>
  <strong>Push GPU &amp; CPU workloads fearlessly across workstations, shared multi-GPU servers, and elastic cloud GPUs.</strong><br/>
  Sub-4 ms pure-function dispatch · GPU-safe OOM · 4-minute waste protection · Zero-downtime self-updating agents.
</p>

<p>
  <a href="README.zh.md"><strong>Chinese Docs (ZH)</strong></a> &nbsp;·&nbsp;
  <a href="#30-second-interactive-demo">30s Demo</a> &nbsp;·&nbsp;
  <a href="#live-feature-showcase">Showcase</a> &nbsp;·&nbsp;
  <a href="#why-x-sched">Why x-sched</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#quickstart-in-2-minutes">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/operations.md">Ops</a> &nbsp;·&nbsp;
  <a href="skills/x-sched-deploy/SKILL.md">1-Click Deploy Skill</a> &nbsp;·&nbsp;
  <a href="skills/x-sched/SKILL.md">Job Skill</a>
</p>

<br/>

<img src="docs/demos/hero-storm.gif" alt="x-sched solving an 18-job heterogeneous GPU/CPU burst in sub-millisecond" width="100%"/>
<sub><em>Live <code>x-sched demo</code>: launching an 18-job mixed burst solved in sub-millisecond by <code>x-kernel</code>, softening hard pins, routing CPU bursts away from the control host, and saturating all 4 heterogeneous machines.</em></sub>

</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched key benchmarks" src="docs/assets/stats-dark.svg" width="100%">
</picture>

---

## 30-Second Interactive Demo

Try the entire scheduler, live web dashboard, and real `x-kernel` solver locally — **zero GPUs, SSH keys, or third-party packages required**:

```bash
pip install -e .
x-sched demo
# Open http://127.0.0.1:8787  (default English · 1-click EN / ZH toggle at bottom-left)
```

Click any scenario right inside the live dashboard's **Demo Bar**:
- **Launch 18-Job Storm** — invokes the real `x_sched.kernel.solver.solve()`, softens hard pins, routes CPU bursts away from the workstation, and fills all 4 heterogeneous nodes (`RTX 5090`, `8× A800`, `2× H200`, `Cloud L4/A100`).
- **Lend Shared GPU** — marks shared A800 GPU 6 as *Lent* live and atomically bumps policy revision (`v12 → v13`) with 0 failed jobs.
- **4m Waste Guard → perf_kit Auto-Resume** — catches a 9% GPU / 16-core CPU bottleneck, pauses queued siblings (`kind=perf`) without killing running jobs, and auto-resumes once verified at 94.2% GPU utilization.

---

## Live Feature Showcase

### 1. Live GPU Access & Teammate Lending (Zero-Restart Policy Edits)
Click any GPU on a shared lab node to toggle **Usable / Lent / Off**, adjust per-host guaranteed base cards, co-location caps, excess-GPU yield thresholds, and line fair-share weights — applied atomically without interrupting active training.

<div align="center">
  <img src="docs/demos/live-policy-lend.gif" alt="Live GPU policy lending on shared A800 node" width="96%"/>
</div>

### 2. 4-Minute Waste Guard & Automatic `perf_kit` Recovery
When a broken DataLoader saturates 16 CPU cores while starving GPUs at 9%, `x-sched guard` flags it within 4 minutes and places a **family hold (`kind=perf`) on queued siblings only** — **never killing running runs**. Once fixed with `x_sched.perf_kit` (`gpu_busy ≥ 50%`), all held siblings resume automatically.

<div align="center">
  <img src="docs/demos/waste-guard.gif" alt="4-minute GPU waste guard and perf_kit auto-resume" width="96%"/>
</div>

### 3. Unified CLI (`xctl`): Cluster Status, Pin Softening Explain & 1-Command Perf Receipts
Inspect the whole cluster, see *why* a hard pin was softened into a hardware-locked `fairness_group`, and generate a verified `perf_gate` receipt directly from live host telemetry.

<div align="center">
  <img src="docs/demos/cli-xctl.gif" alt="xctl CLI status, explain, and receipt generation" width="92%"/>
</div>

---

## Why x-sched?

Small AI/ML labs rarely look like uniform hyperscale clusters. You typically juggle a **local workstation**, **shared multi-GPU servers with external colleagues**, **opportunistic cluster nodes**, and **on-demand cloud / Colab GPUs** — with no root access for Slurm or Kubernetes.

<table>
<tr>
<td width="50%" valign="top">

**Sub-4ms `x-kernel` Pure-Function Solver**  
Schedules 50 GPUs / 1,000 queued jobs in **3.7 ms median** with heavy-to-empty preference, Best-Fit large-VRAM (`H200`) protection, external-process awareness, and dynamic `fairness_group` hardware tier locking.

</td>
<td width="50%" valign="top">

**Smart CPU Routing &amp; GPU-Safe OOM**  
Routes CPU bursts using live `load1m`, RAM headroom, and core capacity (shielding control-plane & tight-RAM hosts). Under OOM pressure, `memory_protect()` sacrifices pure-CPU jobs first so expensive GPU runs survive.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**Self-Updating Agent + Auto-Acceleration**  
Single-file `agent.py` per host with HMAC auth, SHA-verified rolling `os.execv` self-update (0s downtime), multi-mount disk floors, auto `TF32`, `OPENBLAS`/`MKL`/`OMP` thread caps (`OMP_WAIT_POLICY=PASSIVE`), and child CUDA context leak alerts.

</td>
<td width="50%" valign="top">

**Zero-Friction Portability &amp; Parallelism**  
Code snapshots travel with jobs (`perf_kit` auto-bundled). Cross-pool `relay.py` stages checkpoints via measured bandwidth + `tar -T` (`ARG_MAX`-safe). Pure-gate `--after` chains auto-relax to fan out everywhere; `--array N` work-stealing kills slow-GPU tails.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**4-Minute Anti-Waste Guard &amp; `perf_kit`**  
Detects GPU idle, CPU-bound starvation, and short-batch waste. Built-in `x_sched.perf_kit` provides zero-decode binary packed datasets, leak-free CPU→GPU pipelines, KV-capped shared vLLM helpers, and one-command `xctl receipt`.

</td>
<td width="50%" valign="top">

**Bilingual Real-Time Web Panel (EN / ZH)**  
Single-process Hub-direct dashboard defaulting to **English** with an instant lossless **`EN / ZH`** toggle, dark/light themes, live GPU sparklines, multi-range trends, 24h Gantt timeline, and atomic Policy editing.

</td>
</tr>
</table>

### How `x-sched` Compares

| Feature | **x-sched (`x-kernel`)** | Slurm | Kubernetes / Volcano | Ad-hoc SSH / tmux |
|---|:---:|:---:|:---:|:---:|
| Zero-root user-space install across mixed lab hosts | **Yes (0 deps)** | No (root + munge) | No (cluster admin) | Yes |
| External-colleague awareness & live GPU lending | **Native UI + Yield** | Manual drain | No | Manual |
| Sub-4ms solver + GPU-safe OOM (CPU sacrificed first) | **Built-in** | cgroups only | Pod OOMKill | No |
| Automatic 4m GPU waste guard & `perf_kit` | **Built-in** | No | External tools | No |
| Elastic cloud / Colab + cross-pool artifact relay | **Built-in** | Plugin | Cloud-specific | Manual rsync |
| Real-time bilingual web dashboard (`EN / ZH`) | **Built-in (1 cmd)** | Separate stack | Grafana + Prom | None |

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched System Architecture" src="docs/assets/arch-dark.svg" width="100%">
</picture>

Deep dives: [Architecture](docs/architecture.md) · [Configuration Reference](docs/configuration.md) · [Production Operations](docs/operations.md)

---

## Quickstart in 2 Minutes

Everyone runs the **exact same `x-sched` codebase** — your entire lab topology, SSH aliases, pools, and project lines live in **one file** ([`cluster.json`](examples/cluster.example.json)), brought up in **one command** (`x-sched up`).

### Option A — 1-Click Deployment with an AI Coding Agent (Claude Code / Codex / Antigravity / Cursor)

```bash
pip install -e .
# Install bundled `x-sched-deploy` & `x-sched` skills into ~/.agents/skills (+ optional --claude / --codex)
x-sched install-skill --claude --codex
```

Then ask your agent: *"Use `x-sched-deploy` to discover my SSH GPU servers, generate `~/.xkernel/cluster.json`, and bring up `x-sched`."*

### Option B — 1-File Config + 1-Command Launch (`cluster.json` + `x-sched up`)

```bash
# 1. Install on your workstation / orchestrator (pure Python 3.10+ stdlib, 0 third-party deps)
pip install -e .

# 2. Generate ~/.xkernel/cluster.json + HMAC keys (add --nodes gpu01,gpu02 for remote SSH servers)
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --work ~/workspace

# 3. Bring up Hub, Bilingual Web Panel (:8791), SSH reverse tunnels, and local/remote Agents!
#    (Remote SSH nodes need ZERO git clone, ZERO pip install, and ZERO open firewall ports.)
x-sched up ~/.xkernel/cluster.json

# 4. Activate client environment & submit jobs
source ~/.xkernel/env.sh
xctl status
xctl submit --name hello-gpu --cmd 'python3 train.py' --gpu-gib 12 --cpu 4
xctl why hello-gpu
x-sched stats build && x-sched stats node
```

<details>
<summary><strong>Parallelism Cheatsheet (Click to expand)</strong></summary>

- **Independent medium/large GPU runs (15–45 min each)**: fan out as separate jobs in one batch — `x-kernel` fills every idle card immediately.
- **Large homogeneous sweeps/shards across heterogeneous GPUs**: use `--array N` dynamic work-stealing so fast GPUs pull 3–5× more items and eliminate straggler tails.
- **Tiny models (≤ 8 GiB, ≤ 50M params)**: pack 8–16 independent runs in-process (`# packed=8`) to maximize SM occupancy.
- **Pure logic-gate dependencies (`smoke/preflight -> batch`)**: Hub automatically detects non-data gate parents and relaxes `--after` locality so children fan out across every idle pool.

</details>

---

## Bilingual Dashboard Gallery

| Dark Theme · Default English | Light Theme · Airy Studio |
|:---:|:---:|
| ![Overview Dark EN](docs/screenshots/overview-dark.png) | ![Overview Light EN](docs/screenshots/overview-light.png) |

| 24h GPU / CPU Gantt Timeline | Instant 1-Click Chinese UI (`ZH`) |
|:---:|:---:|
| ![Timeline Dark EN](docs/screenshots/timeline-dark.png) | ![Overview Dark ZH](docs/screenshots/overview-zh.png) |

| Interactive Policy, GPU Lending &amp; Fair-Share Rules |
|:---:|
| ![Rules Dark EN](docs/screenshots/rules-dark.png) |

---

## Testing & Repository Hygiene

```bash
# Full unit & integration test suite (176+ tests, ~6s)
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# Automated secret, personal-path, and private-IP scanner
python3 scripts/scan_hygiene.py .
```

## Safety & Scope

`x-sched` is a **trusted-lab scheduler**, not an untrusted multi-tenant sandbox. Jobs run under the configured Unix user and should respect exported `XP_CPU`, `XP_GPU_GIB`, and `CUDA_VISIBLE_DEVICES`. All private hostnames, SSH aliases, keys, and policies live strictly outside this repository (e.g. `~/.xkernel/`).

## License

[MIT](LICENSE)
