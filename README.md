# X-Schedular

[![CI](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml/badge.svg)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/runtime%20deps-0%20(stdlib%20only)-brightgreen.svg)](#architecture)
[![Bilingual UI](https://img.shields.io/badge/panel%20UI-EN%20%2F%20%E4%B8%AD%E6%96%87-3987e5.svg)](#bilingual-dashboard-gallery-en--中文)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Microkernel GPU/CPU compute scheduler (powered by `x-kernel`), runtime performance kit, and bilingual real-time dashboard for heterogeneous research labs.**  
> Push GPU and CPU jobs fearlessly — **`x-kernel`** routes workloads across workstations, shared multi-GPU servers, and elastic cloud GPUs in **< 4 ms**, guards against OOM / thread storms / idle GPUs, and rolls out node updates without interrupting running jobs.

[中文文档 (README.zh.md)](README.zh.md) · [Interactive Demo](#30-second-interactive-demo-zero-hardware-required) · [Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [Operations](docs/operations.md) · [AI-Agent Skill](x_sched/agent/SKILL.md)

![x-sched 18-job mixed burst solved in sub-millisecond by x-kernel](docs/demos/hero-storm.gif)

---

## 30-Second Interactive Demo (Zero Hardware Required)

```bash
pip install -e .
x-sched demo
# Open http://127.0.0.1:8787  (default English · 1-click EN / 中文 toggle in sidebar)
```

`x-sched demo` boots a live synthetic 4-node heterogeneous lab (`workstation` RTX 5090, `gpu-node-a` 8× A800, `gpu-node-b` 2× H200, and elastic `cloud-pool` L4/A100) backed by the **real `x_sched.kernel.solver.solve()`**. Use the interactive demo bar right inside the dashboard to trigger:
- **⚡ Launch 18-Job Storm** — runs the real `x-kernel` solver, softens hard pins, routes CPU bursts away from the control host, and fills all 4 machines.
- **🤝 Lend Shared GPU** — marks a shared A800 card as *Lent* live and bumps the atomic policy revision (`v12 → v13`) with zero failed jobs.
- **🛡️ 4m Waste Guard → ✨ perf_kit Auto-Resume** — catches a 9% GPU / 16-core CPU-bound bottleneck, pauses queued siblings (`kind=perf`) without killing running jobs, and auto-resumes once fixed (`94.2%` GPU util).

---

## Live Feature Showcase

### 1. Live GPU Access & Teammate Lending (Zero-Restart Policy Edits)
Click any GPU on a shared server to toggle **Usable / Lent / Off**, tune per-host guaranteed base cards, co-location caps, excess-GPU yield thresholds, and line fair-share weights — applied atomically to the Hub without restarting jobs.

![Live GPU policy lending on shared A800 node](docs/demos/live-policy-lend.gif)

### 2. 4-Minute Waste Guard & Automatic `perf_kit` Recovery
When a broken DataLoader pins 16 CPU cores while starving GPUs at 9% utilization, `x-sched guard` detects it within 4 minutes, raises a critical alert, and places a **family hold (`kind=perf`) on queued siblings only** — **never killing running jobs**. Once the fix (`x_sched.perf_kit`) verifies ≥ 50% GPU utilization, queued siblings resume automatically.

![4-minute GPU waste guard and perf_kit auto-resume](docs/demos/waste-guard.gif)

### 3. Unified CLI (`xctl`): Sub-Millisecond Status, Explainable Pin Softening & 1-Command Perf Receipts
Inspect the whole cluster, see *why* a job was placed or had its hard pin softened to a hardware-locked `fairness_group`, and generate a verified `perf_gate` receipt directly from live host telemetry.

![xctl CLI status, explain, and receipt generation](docs/demos/cli-xctl.gif)

---

## Why x-sched?

Small AI/ML labs typically juggle **mixed, non-Slurm infrastructure**: a local workstation, shared multi-GPU servers with external users, opportunistic cluster nodes, and occasional cloud/Colab GPUs. Existing tools either demand full root Kubernetes/Slurm setups or devolve into brittle SSH scripts that waste GPUs.

**x-sched** solves this with **zero external runtime dependencies** (pure Python 3.10+ standard library):

| Capability | What it does |
|---|---|
| **Sub-4ms `x-kernel` Pure-Function Solver** | `solver.solve(snapshot, now)` schedules 50 GPUs / 1,000 tasks in **~3.7 ms median** with heavy-to-empty preference, Best-Fit large-VRAM protection, external-process utilization awareness, and dynamic `fairness_group` tier locking. |
| **Smart CPU Routing & GPU-Safe OOM** | Routes CPU workloads by live `load1m`, RAM headroom, and core count (shielding control-plane & tight-RAM hosts). Under memory pressure, `memory_protect()` sacrifices pure-CPU jobs first so expensive GPU runs survive. |
| **Self-Updating Single-File Agent** | One `agent.py` per machine with HMAC auth, automatic rolling self-update via `agent_sha`, multi-mount disk floors, and automatic runtime acceleration (`TF32`, `OPENBLAS`/`MKL`/`OMP` thread capping, `OMP_WAIT_POLICY=PASSIVE`, and child-process CUDA context leak warnings). |
| **Zero-Friction Portability & Parallelism** | Code snapshots travel with jobs (`perf_kit` auto-bundled when imported). Cross-pool `relay.py` stages checkpoints using measured link bandwidth and `tar -T` (`ARG_MAX`-safe). Pure-gate `--after` chains auto-relax to fan out across every idle pool; `--array N` dynamic work-stealing eliminates slow-GPU stragglers. |
| **4-Minute Anti-Waste Guards** | Detects GPU idle, CPU-bound starvation, and short-batch waste; pauses queued siblings (`family hold`, `kind=perf`) when `≥2` tasks confirm severe waste (**never kills running jobs**) and auto-resumes once fixed (`gpu_busy ≥ 50%`). |
| **Built-In Performance Kit (`perf_kit`)** | Drop-in primitives: zero-decode binary packed datasets, leak-free CPU→GPU producer/consumer pipelines, KV-capped shared vLLM pools, PyTorch fast-path helpers, plus one-command `xctl receipt <task>` generation from live telemetry. |
| **Bilingual Real-Time Web Panel** | Single-process Hub-direct dashboard defaulting to **English** with an instant lossless **`EN / 中文`** toggle (`#lang-toggle` or `?lang=en\|zh`), dark/light themes, live GPU sparklines, multi-range trends, 24h Gantt timeline, and atomic Policy editing. |

---

## Architecture

```mermaid
flowchart LR
    CLI["xctl / x-sched ctl"] -->|HMAC HTTP| Hub["Hub (Single-Writer Loop + SQLite)"]
    Panel["Bilingual Web Panel (HTTP + SSE)"] -->|Read / Policy Patch| Hub
    Guard["4-Min Waste Guard & Audit"] -->|Snapshot / Family Hold| Hub
    Hub --> Solver["x-kernel Pure-Function Solver (<4ms)"]
    Hub <-->|Long-Poll + Self-Update| A1["Node Agent (Workstation)"]
    Hub <-->|Long-Poll + Self-Update| A2["Node Agent (Shared GPU Server)"]
    Hub <-->|Long-Poll + Self-Update| A3["Node Agent (Elastic Cloud/Colab)"]
    Hub --> Relay["Cross-Pool Relay (Measured BW + SHA256)"]
    Relay -.-> A1 & A2 & A3
```

See [docs/architecture.md](docs/architecture.md) for invariants, scoring weights, and protocol details.

---

## Quickstart (Real Machine in 2 Minutes)

```bash
# 1. Install (zero third-party runtime dependencies)
pip install -e .

# 2. Scaffold private config & HMAC keys outside this repo
x-sched init ~/.xkernel --host workstation --work ~/workspace

# 3. Start Hub, Agent, and Dashboard
x-sched hub ~/.xkernel/hub.json &
x-sched agent ~/.xkernel/agent-workstation.json &
x-sched panel --hub http://127.0.0.1:18800 --key-file ~/.xkernel/keys/panel.key --port 8791 &

# 4. Submit GPU/CPU jobs and inspect telemetry
export XK_HUB=http://127.0.0.1:18800 XK_KEY_FILE=~/.xkernel/keys/admin.key
xctl submit --name hello-gpu --cmd 'python3 train.py' --gpu-gib 12 --cpu 4 --kind train-large --perf-probe 1
xctl status
xctl why hello-gpu
xctl receipt hello-gpu --out perf_receipt.txt
```

### Parallelism Cheatsheet

- **Independent medium/large GPU jobs (15–45 min each)**: fan out as separate jobs in one batch.
- **Large homogeneous sweeps/shards on heterogeneous GPUs**: use `--array N` dynamic work-stealing so fast GPUs pull 3–5× more items and eliminate straggler tails.
- **Tiny models (≤ 8 GiB, ≤ 50M params)**: pack 8–16 independent runs in-process (`# packed=8`).
- **Pure logic-gate dependencies (`smoke/preflight -> batch`)**: Hub automatically relaxes non-data gate parents so children fan out across every idle pool.

---

## Bilingual Dashboard Gallery (EN / 中文)

| Overview · Dark (Default English) | Overview · Light |
|---|---|
| ![Overview Dark EN](docs/screenshots/overview-dark.png) | ![Overview Light EN](docs/screenshots/overview-light.png) |

| 24h GPU/CPU Gantt Timeline | Instant 1-Click Chinese UI (`中文`) |
|---|---|
| ![Timeline Dark EN](docs/screenshots/timeline-dark.png) | ![Overview Dark ZH](docs/screenshots/overview-zh.png) |

| Live Policy & GPU Access Rules |
|---|
| ![Rules Dark EN](docs/screenshots/rules-dark.png) |

---

## Testing & Repository Hygiene

```bash
# Run full unit & integration test suite (176+ tests, ~10s)
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# Run automated secret, personal-path, and private-IP scanner
python3 scripts/scan_hygiene.py .
```

## Safety & Scope

`x-sched` is a **trusted-lab scheduler**, not a multi-tenant untrusted workload sandbox. Jobs run under the configured local Unix account; training scripts should respect exported `XP_CPU`, `XP_GPU_GIB`, and `CUDA_VISIBLE_DEVICES`. All private hostnames, SSH aliases, keys, and policies live strictly outside this repository (e.g. `~/.xkernel/`).

## License

[MIT](LICENSE)
