<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched — Zero-root GPU/CPU job pool for small research labs" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Zero Deps](https://img.shields.io/badge/Runtime%20Deps-0%20(stdlib%20only)-199e70?style=flat-square)](#architecture)
[![Bilingual](https://img.shields.io/badge/Dashboard-EN%20%2F%20ZH-7c3aed?style=flat-square)](#dashboard-gallery)
[![License: MIT](https://img.shields.io/badge/License-MIT-d95926?style=flat-square)](LICENSE)

<p>
  <strong>A zero-root, stdlib-only GPU/CPU job pool for small research labs: one config file and one command turn workstations, shared multi-GPU servers, and elastic cloud GPUs into a single queue.</strong>
</p>

<p>
  <a href="README.zh.md"><strong>Chinese Docs</strong></a> &nbsp;·&nbsp;
  <a href="#interactive-demo">Demo</a> &nbsp;·&nbsp;
  <a href="#core-design">Core Design</a> &nbsp;·&nbsp;
  <a href="#comparison">Comparison</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#documentation">Docs</a> &nbsp;·&nbsp;
  <a href="#supported-platforms">Platforms</a> &nbsp;·&nbsp;
  <a href="docs/operations.md">Operations</a>
</p>

</div>

Try the scheduler, real solver, and web dashboard locally with no GPUs or SSH setup:

```bash
pip install x-sched && x-sched demo        # or: uvx x-sched demo
# From a local checkout:
pip install -e . && x-sched demo
# Dashboard opens on http://127.0.0.1:8787
```

<div align="center">

<img src="docs/demos/hero-storm.gif" alt="x-sched live demo dispatching an 18-job mixed GPU and CPU burst across 4 synthetic nodes" width="100%"/>
<sub><em>Live <code>x-sched demo</code>: an 18-job mixed GPU/CPU burst scheduled by <code>x_sched.kernel.solver.solve()</code> across 4 synthetic nodes, softening hard pins and routing CPU jobs away from the control host.</em></sub>

<br/><br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched measured benchmarks" src="docs/assets/stats-dark.svg" width="100%">
</picture>

</div>

---

## Interactive Demo

`x-sched demo` starts a local dashboard at `http://127.0.0.1:8787` backed by a synthetic 4-node lab (`workstation`, `gpu-node-a` 8x A800, `gpu-node-b` 2x H200, and elastic cloud L4/A100 slots) and the production solver (`x_sched.kernel.solver.solve()`). No GPUs, SSH keys, or third-party packages are required.

The **Demo Bar** at the top of the dashboard lets you trigger three scenarios:

- **Launch 18-Job Storm** — submits 18 mixed GPU/CPU tasks into `solver.solve()`, softens unnecessary hard pins, routes CPU bursts away from the control host, and fills all 4 nodes.
- **Lend Shared GPU** — marks shared A800 GPU 6 as *Lent* live and bumps the policy revision (`v12 -> v13`) without interrupting running jobs.
- **4m Waste Guard -> perf_kit Auto-Resume** — flags a 9% GPU / 16-core CPU bottleneck, places a `family hold (kind=perf)` on queued siblings only (never killing active runs), and resumes the family once a fixed run measures above 50% GPU utilization.

---

## Core Design

- **Pure-function solver and shared filter pipeline**: `solver.solve(snapshot, now) -> list[Decision]` performs zero I/O, reads no wall clock, and produces deterministic placement decisions. Hard host and slot constraints (`HOST_FILTERS`, `SLOT_FILTERS` in `x_sched/kernel/solver_plugins.py`) are shared directly between `solve()` and `explain()` (`xctl why`), so scheduling explanations match placement logic exactly. On a 50-GPU, 1,000-queued-task, 40-running benchmark (`tests/test_solver.py`), a single round completes in **6.60 ms median / 7.02 ms p95** (247 decisions).
- **Unified seconds-based cost model and shadow mode**: Alongside the default multiplicative scorer (`scoring='legacy'`), v3 adds a unified seconds-based cost model (`scoring='cost'`) where finish time, co-location contention, opportunity cost for pending heavy/large-VRAM jobs, and host-baseline policy penalties share physical units of seconds. Live clusters can evaluate `'cost'` safely using Hub shadow mode (`"solver_shadow": "cost"`), which records decision diffs (`SOLVER_SHADOW_DIFF`) and rolling counters at `GET /v1/metrics` without changing live dispatch.
- **Offline trace-driven simulator (`x-sched sim`)**: A deterministic discrete-event simulator (`x_sched/sim/`) replays synthetic workloads or recorded `.jsonl`/`.jsonl.gz` traces against `solver.solve()` before live rollout. On a 300-task heterogeneous synthetic workload (`x-sched sim --synthetic 300 --params '{"scoring":"legacy"}' --compare '{"scoring":"cost"}'`), `cost` reduces p95 queue wait by **19.3%** (`509.4 s -> 410.9 s`), cuts preemptions by **71.3%** (`129 -> 37`), and increases GPU utilization from **80.4% to 81.9%** at **0.128 ms/round**. On an anonymized 48-GPU, 48-hour lab trace (19,739 tasks; see [docs/cost-model.md](docs/cost-model.md)), `cost` reduces p95 queue wait by **4.9%** (`8402.6 s -> 7991.7 s`), mean co-location slowdown by **5.9%** (`1.202 -> 1.131`), and preemptions by **15.1%** (`53 -> 45`).
- **Measurement-driven calibration and co-location learning**: Agents emit 30 s and 120 s host receipts (peak VRAM, PSS RAM, CPU usage, GPU utilization, and throughput). The Hub calibrates per-family P95 VRAM/RAM/CPU demands, learns per-tier paired co-location slowdown tables, guards heavy-job stacking via measured headroom (`stack_gate`), trips per-family circuit breakers on repeated failures, and flags idle GPUs within 4 minutes via `x-sched guard` paired with `x_sched.perf_kit`.
- **Single-host multi-GPU gang scheduling (`--gpus N`)**: Requesting `# gpus=N` or `--gpus N` reserves `N` co-located GPU slots on a single host atomically, marks them occupied together across the solver and Hub, and exports `CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, and `MASTER_PORT` for DDP / `torchrun` jobs.
- **Permissive default profile and opt-in `strict-lab` governance**: New clusters default to `policy_profile: "default"` (`perf_gate_mode="off"`, `pin_gate_mode="off"`), so `xctl submit` works immediately without requiring `# kind=`, `# perf_receipt=`, or `# pin_reason=`. Teams that want lab-wide efficiency enforcement can switch to `warn` or `strict-lab` in `cluster.json` or register custom submission gates through `x_sched/gates/registry.py`.
- **Zero-install standalone agent and elastic provider plugins**: `x_sched/agent_src/` compiles deterministically (`scripts/build_agent.py`) into a single stdlib-only `x_sched/kernel/agent.py` shipped over HTTP to remote hosts (no remote `git clone` or `pip install`). Agents authenticate via HMAC-SHA256, self-update via SHA-verified `os.execv` without killing running jobs, protect GPU jobs during host OOM pressure by sacrificing pure-CPU jobs first, and monitor multi-mount disk floors and shared-filesystem stalls. Elastic cloud pools plug into the Hub via the `Provider` interface (`ColabProvider`, `ShellProvider`).

---

## Comparison

`x-sched` targets small and mid-sized research labs running mixed user-space hardware (personal workstations, shared multi-GPU lab servers with external colleagues, and occasional cloud GPUs) where you do not have root access or a dedicated ops team. Other tools are better suited to larger or differently structured environments:

| System | Root / Admin Required | Mixed Shared Hosts + External Users | Multi-Node Distributed Training | Cloud VM Provisioning | Primary Strength / Best Fit |
|---|:---:|:---:|:---:|:---:|---|
| **x-sched** | No (stdlib only) | Built-in (PID attribution, live lending, excess yield) | Single-host `--gpus N` only | Via Provider hooks (`Shell` / `Colab`) | Unifying heterogeneous lab workstations, shared multi-GPU servers, and cloud overflow under one user-space queue |
| **Slurm** | Yes (`munge`, `slurmctld`) | Manual partition/drain | **Strong** (MPI, NCCL, InfiniBand, thousands of nodes) | Plugin / Burst | Dedicated HPC clusters and multi-node distributed training |
| **Kubernetes / Volcano** | Yes (cluster admin) | Not designed for bare-metal shell colleagues | **Strong** (PyTorchJob, MPIJob, gang scheduling) | Cluster autoscaler | Multi-tenant containerized clusters, production serving, and cloud-native fleets |
| **SkyPilot** | No (CLI) | Not designed for shared bare-metal colleague servers | **Strong** (managed multi-node cloud jobs) | **Strong** (AWS, GCP, Azure, Lambda, RunPod spot failover) | Multi-cloud VM provisioning, spot-instance recovery, and cost-optimized cloud clusters |
| **dstack** | No (server + CLI) | Limited (SSH fleets supported, no external-user yield) | **Strong** (multi-node distributed runs) | **Strong** (multi-cloud GPU fleets and dev environments) | Cloud GPU orchestration and reproducible cloud dev/training fleets |
| **Ray** | No | No external-process lending/yield | **Strong** (distributed Python actors, Ray Train/Data/Serve) | Built-in cluster launcher | Fine-grained distributed Python applications, RL rollouts, and model serving |
| **pueue / task-spooler** | No | Single-machine only | No | No | Lightweight local FIFO command queue on one workstation |
| **SSH / tmux** | No | Manual coordination | Manual | Manual | Ad-hoc interactive debugging on a single server |

Use **Slurm**, **Kubernetes/Volcano**, **SkyPilot**, **dstack**, or **Ray** if your primary requirement is multi-node distributed training (`>1` host per job), automated multi-cloud VM fleet provisioning, or strict multi-tenant container isolation.

---

## Quickstart

Your cluster topology, SSH aliases, storage pools, and project lines live in a single file outside Git (default `~/.xkernel/cluster.json`; see [examples/cluster.example.json](examples/cluster.example.json)).

### Option A: Zero-Friction Quickstart (4 Commands)

```bash
# 1. Install on your workstation or Hub host (Python 3.10+, zero runtime dependencies)
pip install -e .

# 2. Start Hub (:18800), Web Panel (:8791), and local Agent
#    First run auto-initializes ~/.xkernel with your local GPUs and default open policy.
x-sched up

# 3. (Optional) Add remote SSH GPU servers — auto-probes GPUs, CPU, and RAM over SSH
x-sched node add gpu01

# 4. Run jobs directly from any terminal (no `source env.sh` or boilerplate required)
x-sched run -- python train.py
x-sched run --gpu 12G --gpus 2 -- torchrun --nproc_per_node=$XP_GPUS train.py
x-sched ps
x-sched logs <job-name>
x-sched why <job-name>
```

For fine-grained multi-node setup, `x-sched init ~/.xkernel/cluster.json ...` and the full low-level `xctl` / `x-sched ctl` CLI remain available.

### Opting into `strict-lab` Governance

To enable submission-time performance receipts (`# perf_receipt=`), packing checks (`# kind=`), and structured hard-pin reasons (`# pin_reason=`), initialize with `--policy-profile strict-lab` (or `--policy-profile warn` for non-blocking warnings):

```bash
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --policy-profile strict-lab
```

See [docs/configuration.md](docs/configuration.md) for per-gate overrides (`perf_gate_mode`, `pin_gate_mode`, and custom `gates`).

### Option B: Agent-Native Mode (Claude Code / Codex / Cursor)

Let your coding agent handle node discovery, job launches, log inspection, retries, and GPU lending via built-in **Skill + stdlib MCP server (`x-sched mcp`)**:

```bash
pip install -e .
# Installs bundled skills AND registers the `x-sched` MCP server automatically:
x-sched install-agent --claude --codex --cursor
```

Then just ask your agent in plain English:
> *"Add my SSH GPU servers to x-sched, launch a 5-seed training sweep across idle GPUs without disturbing colleagues, and summarize the metrics when finished."*

No dedicated orchestrator box is required — `x-sched up` runs right on your laptop (remote jobs survive laptop sleep) or on any always-on lab Linux server.

---

## Live Feature Showcase

### Live GPU Access and Colleague Lending

Toggle any GPU on a shared server between **Usable**, **Lent**, and **Off**, or adjust base-card counts and line fair-share weights from the panel without restarting the Hub or interrupting active jobs.

<div align="center">
  <img src="docs/demos/live-policy-lend.gif" alt="Live GPU policy lending on shared A800 node" width="96%"/>
</div>

### 4-Minute Waste Guard and `perf_kit` Auto-Resume

When a data-loading bottleneck saturates host CPU while leaving GPU utilization near idle, `x-sched guard` places a `family hold (kind=perf)` on queued siblings only (never killing active runs) and automatically resumes the family once a fixed run reaches `gpu_busy >= 50%`.

<div align="center">
  <img src="docs/demos/waste-guard.gif" alt="4-minute GPU waste guard and perf_kit auto-resume" width="96%"/>
</div>

### Unified CLI (`xctl`)

Check cluster health, inspect placement and pin-softening decisions with `xctl why`, and generate `perf_gate` receipts from live host telemetry with `xctl receipt`.

<div align="center">
  <img src="docs/demos/cli-xctl.gif" alt="xctl CLI status, explain, and receipt generation" width="92%"/>
</div>

---

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched System Architecture" src="docs/assets/arch-dark.svg" width="100%">
</picture>

## Documentation

| Document | Contents |
|---|---|
| [docs/concepts.md](docs/concepts.md) | Pools, lines, families, kinds, pins, slots, artifacts, policy profiles, and the Task lifecycle state machine |
| [docs/job-headers.md](docs/job-headers.md) | Reference for `# key=value` job script directives (`# gpus=`, `# kind=`, `# after=`, `# needs=`, `# outputs=`, `# env=`, `# pin_reason=`, `# perf_receipt=`, `# items=`) |
| [docs/architecture.md](docs/architecture.md) | v3 architecture: solver Filter/Score pipeline, Hub subsystems, lifecycle FSM, Provider plugins, modular `agent_src`, and simulator |
| [docs/cost-model.md](docs/cost-model.md) | Seconds-based cost model (`scoring='cost'`), shadow-mode evaluation, and synthetic/trace validation results |
| [docs/simulator.md](docs/simulator.md) | Offline discrete-event simulator (`x-sched sim`), trace format, multi-GPU support, and `--compare` sweeps |
| [docs/configuration.md](docs/configuration.md) | Complete reference for `cluster.json`, `hub.json`, `agent.json`, `policy.json`, policy profiles, privacy red-lists, and `protected_processes` |
| [docs/api.md](docs/api.md) | Hub HTTP + HMAC API reference (`/v1/submit`, `/v1/snapshot`, `/v1/why`, `/v1/health`, `/v1/metrics`, `/v1/policy`, etc.) |
| [docs/operations.md](docs/operations.md) | Production deployment, monitoring, `legacy -> cost` shadow rollout guide, troubleshooting, and FAQ |
| [CHANGELOG.md](CHANGELOG.md) | Release history and v3 changes |

---

## Dashboard Gallery

| Dark Theme (Default English) | Light Theme |
|:---:|:---:|
| ![Overview Dark EN](docs/screenshots/overview-dark.png) | ![Overview Light EN](docs/screenshots/overview-light.png) |

| 24h GPU / CPU Gantt Timeline | Chinese UI (`ZH` Toggle) |
|:---:|:---:|
| ![Timeline Dark EN](docs/screenshots/timeline-dark.png) | ![Overview Dark ZH](docs/screenshots/overview-zh.png) |

| Interactive Policy, GPU Lending, and Fair-Share Rules |
|:---:|
| ![Rules Dark EN](docs/screenshots/rules-dark.png) |

---

## Supported Platforms

| Role | Linux | macOS | WSL2 | Native Windows |
|---|---|---|---|---|
| **Hub + Web Panel + `xctl` + `x-sched sim`** | Supported (Python 3.10–3.12) | Supported (Python 3.10–3.12) | Supported | Not supported |
| **Compute Node (`agent.py`)** | Supported (NVIDIA GPU via `nvidia-smi`, CPU-only via `/proc`) | CPU-only development/testing | Supported (includes `bwrap` netns deadlock guard) | Not supported |

- **WSL2 notes**: `agent.py` detects WSL2 hosts and automatically guards against `bwrap --unshare-net` deadlocks (`forbid_bwrap_netns` capability probe and PATH wrapper). Store Hub SQLite files on the native Linux filesystem inside WSL2 rather than `/mnt/c` for reliable `flock` and SQLite WAL behavior.
- **Native Windows**: Not supported due to POSIX process groups (`os.setsid`, `os.killpg`), `fcntl.flock`, and Unix signal handling. Run under WSL2 on Windows workstations.

---

## Testing and Verification

```bash
# Full unit, property, and integration test suite (438 tests, ~22 s)
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"

# Verify standalone agent bundle matches x_sched/agent_src/
python3 scripts/build_agent.py --check

# Static hygiene scan (secrets, personal paths, private IPs)
python3 scripts/scan_hygiene.py .

# Full offline release verification (version, wheel/sdist, agent bundle, hygiene, CJK scan)
python3 scripts/release/check_release.py
```

---

## Safety and Scope

`x-sched` is a **trusted-lab scheduler**, not an untrusted multi-tenant sandbox. Jobs execute under the configured Unix user account and are expected to respect `CUDA_VISIBLE_DEVICES`, `XP_CPU`, and `XP_GPU_GIB`. All private hostnames, SSH aliases, HMAC keys, and cluster policies live outside this repository (by default under `~/.xkernel/`). See [SECURITY.md](SECURITY.md) for reporting security issues.

## License

[MIT](LICENSE)
