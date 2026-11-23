# Compute Scheduler

[![CI](https://github.com/PineappleEater/compute-scheduler/actions/workflows/ci.yml/badge.svg)](https://github.com/PineappleEater/compute-scheduler/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/runtime%20deps-0%20(stdlib%20only)-brightgreen.svg)](#architecture)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Microkernel GPU/CPU compute scheduler, runtime performance kit, and real-time dashboard for heterogeneous research labs.**  
> Push GPU and CPU jobs fearlessly — the scheduler routes across workstations, shared lab servers, and elastic cloud GPUs in **< 4 ms**, guards against OOM/thread storms/idle GPUs, and auto-updates every node cleanly without interrupting running jobs.

[中文文档 (README.zh.md)](README.zh.md) · [Architecture](docs/architecture.md) · [Configuration](docs/configuration.md) · [Operations](docs/operations.md) · [AI-Agent Skill](compute_scheduler/agent/SKILL.md)

![Dashboard overview (dark)](docs/screenshots/overview-desktop-dark.png)

---

## 30-Second Interactive Demo (Zero Hardware Required)

```bash
pip install -e .
compute-scheduler demo
# Open http://127.0.0.1:8787
```

Explore a live synthetic 4-node lab (`workstation` RTX 5090, `gpu-node-a` 8× A800, `gpu-node-b` 2× H200, and elastic `cloud-pool` L4/A100) with animated GPU sparklines, multi-range trend curves, GPU/CPU Gantt timeline, dependency queue, dark/light themes, and live-editable GPU access rules — **no SSH, GPUs, or credentials required**.

---

## Why Compute Scheduler v2?

Small AI/ML labs typically juggle **mixed, non-Slurm infrastructure**: a local workstation, shared multi-GPU servers with external users, opportunistic cluster nodes, and occasional cloud/Colab GPUs. Existing tools either demand full root Kubernetes/Slurm setups or devolve into brittle SSH scripts that waste GPUs.

Compute Scheduler v2 solves this with **zero external runtime dependencies** (pure Python 3.10+ standard library):

| Capability | What it does |
|---|---|
| **Sub-4ms Pure-Function Solver** | `solver.solve(snapshot, now)` schedules 50 GPUs / 1,000 tasks in **~3.7 ms median** with heavy-to-empty preference, Best-Fit large-VRAM protection, foreign-process utilization awareness, and dynamic `fairness_group` tier locking. |
| **Smart CPU Routing & GPU-Safe OOM** | Routes CPU workloads by live `load1m`, RAM headroom, and core count (shielding control-plane & tight-RAM hosts). Under memory pressure, `memory_protect()` sacrifices CPU jobs first so expensive GPU runs survive. |
| **Self-Updating Single-File Agent** | One `agent.py` per machine with HMAC auth, automatic rolling self-update via `agent_sha`, multi-mount disk floors, and automatic runtime acceleration (`TF32`, `OPENBLAS`/`MKL`/`OMP` thread capping, `OMP_WAIT_POLICY=PASSIVE`, and child-process CUDA context leak warnings). |
| **Zero-Friction Portability** | Code snapshots travel with jobs (`tools/perf_kit` auto-bundled when imported). Cross-pool `relay.py` stages checkpoints/artifacts using measured link bandwidth and `tar -T` (`ARG_MAX`-safe). Pure-gate `--after` chains automatically fan out across all idle pools. |
| **Intelligent Anti-Waste Guards** | 4-minute GPU idle & CPU-bound detection + short-batch detection; automatically pauses queued siblings (`family hold`, `kind=perf`) when `≥2` tasks confirm severe waste (**never kills running jobs**) and auto-resumes once fixed (`gpu_busy ≥ 50%`). |
| **Built-In Performance Kit (`perf_kit`)** | Drop-in primitives: zero-decode binary packed datasets, leak-free CPU→GPU producer/consumer pipelines, KV-capped shared vLLM pools, PyTorch fast-path helpers, plus one-command `xctl receipt <task>` generation from real host telemetry. |
| **Hub-Direct Real-Time Dashboard** | Single-process web panel reading directly from Hub snapshots, telemetry, and SQLite history — Overview, live sparklines, Trends, GPU/CPU Gantt Timeline, Queue, Alerts, and atomic Policy/GPU-access editing. |

---

## Architecture

```mermaid
flowchart LR
    CLI["xctl / compute-scheduler ctl"] -->|HMAC HTTP| Hub["Hub (Single-Writer Loop + SQLite)"]
    Panel["Web Panel (HTTP + SSE + SQLite History)"] -->|Read / Policy Patch| Hub
    Guard["4-Min Waste Guard & Audit"] -->|Snapshot / Family Hold| Hub
    Hub --> Solver["Pure-Function Solver (<4ms)"]
    Hub <-->|Long-Poll + Self-Update| A1["Node Agent (Workstation)"]
    Hub <-->|Long-Poll + Self-Update| A2["Node Agent (Shared GPU Server)"]
    Hub <-->|Long-Poll + Self-Update| A3["Node Agent (Elastic Cloud/Colab)"]
    Hub --> Relay["Cross-Pool Relay (Measured BW + SHA256)"]
    Relay -.-> A1 & A2 & A3
```

See [docs/architecture.md](docs/architecture.md) for invariants, scheduling scores, and protocol details.

---

## Quickstart (Real Machine in 2 Minutes)

```bash
# 1. Install
pip install -e .

# 2. Scaffold local config + HMAC keys
compute-scheduler init ~/.xkernel --host workstation --work ~/workspace

# 3. Start Hub, Agent, and Dashboard
compute-scheduler hub ~/.xkernel/hub.json &
compute-scheduler agent ~/.xkernel/agent-workstation.json &
compute-scheduler panel --hub http://127.0.0.1:18800 --key-file ~/.xkernel/keys/panel.key --port 8791 &

# 4. Submit GPU/CPU jobs and inspect telemetry
export XK_HUB=http://127.0.0.1:18800 XK_KEY_FILE=~/.xkernel/keys/admin.key
xctl submit --name hello-gpu --cmd 'python3 train.py' --gpu-gib 12 --cpu 4 --kind train-large --perf-probe 1
xctl status
xctl why hello-gpu
xctl receipt hello-gpu --out perf_receipt.txt
```

### Parallelism Cheatsheet

- **Independent medium/large GPU jobs (15–45 min each)**: fan out as separate jobs in one plan or batch.
- **Large homogeneous sweeps/shards on heterogeneous GPUs**: use `--array N` dynamic work-stealing so fast GPUs pull 3–5× more items and eliminate straggler tails.
- **Tiny models (≤ 8 GiB, ≤ 50M params)**: pack 8–16 independent runs in-process (`# packed=8`).
- **Pure logic-gate dependencies (`smoke/preflight -> batch`)**: add `--anywhere` (Hub also auto-relaxes non-data gate parents so children fan out across every idle pool).

---

## Gallery

| Light Overview | 24h GPU/CPU Gantt Timeline |
|---|---|
| ![Light overview](docs/screenshots/overview-desktop.png) | ![Timeline](docs/screenshots/timeline-desktop-dark.png) |

| Interactive GPU Access & Sharing Rules |
|---|
| ![Rules](docs/screenshots/rules-desktop-dark.png) |

---

## Testing & Repository Hygiene

```bash
# Run full unit & integration test suite (175+ tests, ~6s)
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# Run automated secret, personal-path, and private-IP scanner
python3 scripts/scan_hygiene.py .
```

## Safety & Scope

Compute Scheduler is a **trusted-lab scheduler**, not a multi-tenant untrusted workload sandbox. Jobs run under the configured local Unix account; framework scripts should respect exported `XP_CPU`, `XP_GPU_GIB`, and `CUDA_VISIBLE_DEVICES` environment variables. All machine names, SSH aliases, keys, and policies live strictly outside this repository (e.g. `~/.xkernel/`).

## License

[MIT](LICENSE)
