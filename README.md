<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/hero-light.svg">
  <img alt="x-sched — the zero-root GPU job pool for research labs" src="docs/assets/hero-dark.svg" width="100%">
</picture>

<br/>

[![CI](https://img.shields.io/github/actions/workflow/status/PineappleEater/x-sched/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/PineappleEater/x-sched/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/PineappleEater/x-sched?style=flat-square&color=3987e5&logo=github)](https://github.com/PineappleEater/x-sched/releases)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-3987e5?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Runtime deps](https://img.shields.io/badge/runtime%20deps-0%20(stdlib)-199e70?style=flat-square)](#how-it-works)
[![MCP](https://img.shields.io/badge/MCP-8%20tools-7c3aed?style=flat-square)](#agent-native-talk-to-your-cluster)
[![License: MIT](https://img.shields.io/badge/license-MIT-d95926?style=flat-square)](LICENSE)

### One queue for every GPU your lab can reach.

Workstations, shared multi-GPU servers you don't have root on, and cloud overflow,<br/>
scheduled as one pool. Run it from your terminal, or let Claude Code, Codex, or Cursor run it for you.

<p>
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="#agent-native-talk-to-your-cluster">Agent-native</a> &nbsp;·&nbsp;
  <a href="#features">Features</a> &nbsp;·&nbsp;
  <a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
  <a href="#comparison">Comparison</a> &nbsp;·&nbsp;
  <a href="#documentation">Docs</a> &nbsp;·&nbsp;
  <a href="README.zh.md">Chinese (zh)</a>
</p>

</div>

<div align="center">
  <img src="docs/demos/dashboard.gif" alt="The x-sched web panel on a real 4-node cluster while a burst of jobs is submitted: KPIs, per-GPU cards, the queue with reasons, and the GPU timeline" width="100%"/>
  <sub><em>
    Real recording: the x-sched panel while five jobs are submitted from the CLI. Real Hub, solver and node agents
    (<code>x-sched demo --live</code>); only the GPUs are emulated.
  </em></sub>
</div>

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stats-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/stats-light.svg">
  <img alt="x-sched measured benchmarks: 6.6 ms solve for 50 GPUs and 1,000 jobs, 0 runtime dependencies, 4 minute waste guard, 0 s self-update downtime" src="docs/assets/stats-dark.svg" width="100%">
</picture>

## Why x-sched?

Most research labs don't run a clean HPC cluster. They run a mix of machines:

- a **personal workstation** with one big GPU,
- a **shared 8-GPU server** where colleagues from other groups also run jobs, and you have no root,
- some **cloud or Colab credits** for overflow before a deadline.

Slurm and Kubernetes need an admin and root on every node. `tmux` plus a group chat ("is anyone on GPU 3?") doesn't scale past two people. **x-sched** sits in between: a single Python package that runs entirely in user space, treats every machine you can SSH into as one queue, and stays out of your colleagues' way.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "git+https://github.com/PineappleEater/x-sched.git"
x-sched demo --live                    # optional: real Hub + panel + 4 agents on your laptop, emulated GPUs
```

This page describes version 3.5.0, which is not on [PyPI](https://pypi.org/project/x-sched/) yet. `pip install x-sched` still installs 3.4.1, without much of this and without the [recent fixes](CHANGELOG.md).

Open the printed URL (default http://127.0.0.1:8799) and press Ctrl+C to stop the demo. Its 15 GPUs and workload are emulated. Use Python 3.10+.

**Run a first job on your machine**

```bash
x-sched up                                # Hub + dashboard + local agent; detects your GPUs
x-sched run --cpu-only --wait -- python3 -c 'print(sum(range(1001)))'
x-sched node add gpu01                    # optional: add any SSH host, hardware is probed

x-sched run --gpu 16G -- python train.py  # submit from your project (VRAM defaults to 4G if omitted)
x-sched ps                                # running, pending, and recently finished jobs
x-sched logs <job> -f                     # follow logs, local or remote
x-sched why <job>                         # why a job is pending, or where it ran

# 2 GPUs on the same host for DDP:
x-sched run --gpus 2 -- torchrun --nproc_per_node=2 train.py
```

**Where jobs run.** In the directory and environment you submit from, on a node that has that directory. Files are not copied. Add [`--code .`](docs/concepts.md#10-where-a-job-runs) to send the project, except for what Git ignores, to nodes without a copy. There it runs in `~/workspace`, in a directory for each project. Of the variables in your shell, a job gets only the virtual or conda environment, and on this machine those that were set when you ran `x-sched up`. `--env WANDB_API_KEY` passes another one on, and `--env LR=0.1` sets one.

**Getting results back.** What a job writes stays in the directory where it ran, which `x-sched why <job>` shows. For a copy in your project, begin a `.sh` script with `# outputs=results/run1` (files or directories that the job writes) and `# home=<node>` (your machine, as `x-sched status` calls it), and submit it with `x-sched run ./train.sh`. In a Python script, these lines have no effect. Such a job brings its code along, as with `--code .`, and runs in `~/workspace` on other nodes, not in a copy of the project that you keep there. Files that you already have are never replaced.

**When a job fails.** A job runs once, so that a second run cannot replace what the first one has written. `x-sched why <job>` says what went wrong, and `x-sched ctl retry <job>` runs it again. `x-sched run --retries 2` does so up to twice without asking you. Two kinds of jobs are [tried again on their own](docs/concepts.md#when-a-job-runs-again): those that stop in their first minutes because a node lacks GPU memory, a command or a Python module, and those whose script says with `# resumable=1` that it continues where it stopped.

**Sweeps and sharing.** Preview with `x-sched run --dry-run --sweep "configs/*.yaml" -- python train.py --config "{config}"`. Remove `--dry-run` to submit. Try the [24-config example](examples/sweep/train.py). The Rules page saves three per-host modes and VRAM margins. To lend a running GPU cooperatively, opt into [checkpoint handoff](docs/operations.md#cooperative-checkpoints).


No `source env.sh`, no per-node install: remote agents are a single stdlib file pushed over HTTP and verified by SHA.

<div align="center">
  <img src="docs/demos/terminal.gif" alt="A real terminal session: x-sched run, ps, why and logs against a 4-node cluster" width="100%"/>
  <sub><em>Real terminal session. <code>why</code> explains, node by node, why a 40 GiB job has to wait and when a GPU frees up.</em></sub>
</div>

<details>
<summary><b>Install from source / other options</b></summary>

```bash
pip install "git+https://github.com/PineappleEater/x-sched.git"   # latest main
git clone https://github.com/PineappleEater/x-sched && cd x-sched && pip install -e .
```

Cluster topology, SSH aliases, storage pools, and project lines live in one file outside Git (default `~/.xkernel/cluster.json`; see [examples/cluster.example.json](examples/cluster.example.json)). For hand-tuned setups, `x-sched init ~/.xkernel/cluster.json ...` and the full low-level `xctl` CLI are still available.

To enforce lab-wide efficiency rules (performance receipts, packing kinds, structured pin reasons), opt into the `strict-lab` profile:

```bash
x-sched init ~/.xkernel/cluster.json --host workstation --nodes gpu01,gpu02 --policy-profile strict-lab
```

See [docs/configuration.md](docs/configuration.md) for per-gate overrides.

</details>

## Agent-native: talk to your cluster

x-sched ships a **zero-dependency [MCP](https://modelcontextprotocol.io) server** and bundled agent skills. One command wires them into your coding agent:

```bash
x-sched install-agent --claude --codex --cursor
```

Then just ask:

> *"Run a 4-seed sweep of train.py for whisper-small (12 GB each) on whatever GPUs are idle. Don't touch my colleagues' jobs. Tell me where each seed landed."*

<div align="center">
  <img src="docs/demos/agent.gif" alt="A coding agent calls the x-sched MCP tools cluster_status, run_job, list_jobs and why_job while the live cluster view updates" width="100%"/>
  <sub><em>
    The tool calls and their results are real (<code>x-sched mcp</code> against the live demo lab); the right pane is drawn
    from the Hub's live state. The prompt and the closing summary are scripted for the recording.
  </em></sub>
</div>

<br/>

| MCP tool | What the agent can do |
|---|---|
| `cluster_status` | See nodes, GPUs, free capacity, and lent cards |
| `run_job` | Submit a command or script with GPU/CPU/RAM requirements |
| `list_jobs` | List running, pending, and recent jobs |
| `job_logs` | Tail stdout/stderr from any node |
| `why_job` | Get the solver's own explanation for a pending job |
| `cancel_job` | Cancel one or more jobs |
| `add_node` | Probe an SSH host and add it to the pool |
| `set_gpu_access` | Lend, reclaim, or disable a GPU live, without killing running jobs |

`install-agent` merges into `~/.claude.json`, `~/.cursor/mcp.json`, and `~/.codex/config.toml` without touching your other servers, and is safe to re-run. Use `--dry-run` to preview.

## Features

<table>
<tr>
<td width="33%" valign="top">

**Zero root, zero dependencies**

`pip install` and go. Pure Python stdlib on every node; nothing to compile, no containers, no daemons that need `sudo`.

</td>
<td width="33%" valign="top">

**Built for agents**

8 structured MCP tools plus skills for Claude Code, Codex, and Cursor. Everyday CLI commands also speak `--json` for scripts.

</td>
<td width="33%" valign="top">

**Safe on shared servers**

Colleagues' processes are attributed by PID and treated as occupied. Lend a GPU from the dashboard and it's off-limits instantly; nothing gets killed.

</td>
</tr>
<tr>
<td width="33%" valign="top">

**Fast, explainable solver**

A pure-function solver places 1,000 queued jobs on 50 GPUs in **6.6 ms**. `why` uses the same filters as placement, so explanations never drift from behavior.

</td>
<td width="33%" valign="top">

**Learns from measurements**

Per-family P95 VRAM/RAM calibration, learned co-location slowdowns, and ETAs from measured runtimes instead of guesses.

</td>
<td width="33%" valign="top">

**Catches wasted GPUs**

Checks GPU activity every minute after startup. Sustained, attributable underuse can pause queued siblings while active jobs continue.

</td>
</tr>
</table>

<details>
<summary><b>Deep dive: design details and measured numbers</b></summary>

<br/>

- **Pure-function solver and shared filter pipeline.** `solver.solve(snapshot, now) -> list[Decision]` does zero I/O, reads no wall clock, and is deterministic. Hard host and slot constraints (`HOST_FILTERS`, `SLOT_FILTERS` in `x_sched/kernel/solver_plugins.py`) are shared between `solve()` and `explain()` (`x-sched why`). On a 50-GPU, 1,000-queued, 40-running benchmark (`tests/test_solver.py`) one round takes **6.60 ms median / 7.02 ms p95** (247 decisions).
- **Seconds-based cost model with shadow mode.** Besides the default multiplicative scorer (`scoring='legacy'`), `scoring='cost'` expresses finish time, co-location contention, opportunity cost for pending large-VRAM jobs, and host-baseline penalties in one unit: seconds. Live clusters can trial it with `"solver_shadow": "cost"`, which records decision diffs (`SOLVER_SHADOW_DIFF`) at `GET /v1/metrics` without changing dispatch.
- **Offline trace-driven simulator (`x-sched sim`).** Replays synthetic workloads or recorded `.jsonl(.gz)` traces against the real solver. On a 300-task heterogeneous synthetic workload, `cost` cuts p95 queue wait by **19.3%** (`509.4 s -> 410.9 s`) and preemptions by **71.3%** (`129 -> 37`), and lifts GPU utilization from **80.4% to 81.9%** at **0.128 ms/round**. On an anonymized 48-GPU, 48-hour lab trace (19,739 tasks; [docs/cost-model.md](docs/cost-model.md)), p95 queue wait drops **4.9%**, mean co-location slowdown **5.9%**, and preemptions **15.1%**. The price is that the median job there takes **21.0%** longer from submission to finish, and 89 fewer of 18,387 finish within the 48 hours. `legacy` stays the default.
- **Measurement-driven calibration.** Agents emit 30 s and 120 s receipts (peak VRAM, PSS RAM, CPU, GPU utilization, throughput). The Hub calibrates per-family demands, learns per-tier co-location slowdown tables, gates heavy-job stacking on measured headroom, and trips per-family circuit breakers on repeated failures.
- **Single-host multi-GPU gang scheduling.** `--gpus N` reserves `N` GPUs on one host atomically and exports `CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, and `MASTER_PORT` for DDP / `torchrun`.
- **Permissive by default, strict when you want it.** New clusters use `policy_profile: "default"`, so plain `x-sched run` works with no headers. Labs can switch to `warn` or `strict-lab`, or register custom submission gates in `x_sched/gates/registry.py`.
- **Zero-install agent with rolling self-update.** `x_sched/agent_src/` builds deterministically (`scripts/build_agent.py`) into one stdlib `agent.py` served over HTTP. Agents authenticate with HMAC-SHA256, self-update through SHA-verified `os.execv` without killing jobs, protect GPU jobs under host OOM pressure by sacrificing CPU-only jobs first, and watch disk floors and shared-filesystem stalls.
- **Elastic providers and cross-pool relay.** Cloud pools plug in through the `Provider` interface (`ShellProvider`, `ColabProvider`). The portable relay stages code, checkpoints, and datasets between SSH/NAS pools with measured bandwidth and SHA-256 verification.

</details>

## See it in action

<table>
<tr>
<td width="50%" valign="top">

**Live GPU lending.** Click any GPU on a shared server to switch it between *Usable*, *Lent*, and *Off*, then click *Apply* to update the Hub policy live without interrupting running jobs.

<img src="docs/demos/lending.gif" alt="Lending GPU 7 on a shared A800 server from the x-sched Rules page and applying the policy change live" width="100%"/>

</td>
<td width="50%" valign="top">

**Automatic waste guard.** The four-minute minimum age for long jobs is subject to startup grace, family size and sufficient attributable samples. A data-loading bottleneck pins the CPU while the GPU idles. `x-sched guard` holds the queued siblings (never the running job) and auto-resumes once a fixed run reaches 50% GPU busy.

<img src="docs/demos/waste-guard.gif" alt="4-minute GPU waste guard and perf_kit auto-resume" width="100%"/>

</td>
</tr>
</table>

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/arch-light.svg">
  <img alt="x-sched architecture: interfaces, single-writer Hub with pure-function solver, and heterogeneous execution fleet" src="docs/assets/arch-dark.svg" width="100%">
</picture>

1. **You (or your agent) submit** through the CLI, the dashboard, or MCP. Requests are HMAC-signed.
2. **The Hub** is the single writer: it keeps state in SQLite (WAL) and runs the pure-function solver every round, or immediately on submit.
3. **Agents** on each node long-poll the Hub, launch jobs inside their slice (`CUDA_VISIBLE_DEVICES`, CPU and VRAM budgets), and report measured usage back, which feeds the next placement.

Run the Hub on your laptop (running jobs keep going on their nodes while it sleeps; when it wakes, it connects to them again and starts the next jobs) or on any always-on Linux box for a 24/7 queue. No dedicated orchestrator machine is required.

## Comparison

x-sched is aimed at small and mid-sized labs with mixed, user-space hardware and no ops team. Other tools fit other shapes better:

| | No root needed | Shared hosts with outside users | Multi-node training | Cloud provisioning | Best fit |
|---|:---:|:---:|:---:|:---:|---|
| **x-sched** | ✅ | ✅ PID attribution, live lending | ⚠️ single-host `--gpus N` | ⚠️ via `Shell`/`Colab` providers | One user-space queue over workstations, shared servers, and cloud overflow |
| **Slurm** | ❌ | ⚠️ manual partitions | ✅ | ⚠️ plugins | Dedicated HPC clusters, multi-node MPI/NCCL |
| **Kubernetes / Volcano** | ❌ | ❌ | ✅ | ✅ autoscaler | Containerized multi-tenant fleets and serving |
| **SkyPilot** | ✅ | ❌ | ✅ | ✅ multi-cloud, spot | Cost-optimized multi-cloud jobs |
| **dstack** | ✅ | ⚠️ SSH fleets | ✅ | ✅ | Cloud GPU fleets and dev environments |
| **Ray** | ✅ | ❌ | ✅ | ✅ cluster launcher | Distributed Python apps, RL, serving |
| **pueue / task-spooler** | ✅ | ❌ single machine | ❌ | ❌ | A local FIFO queue on one box |

If your main need is multi-node distributed training, automated multi-cloud provisioning, or strict container isolation, pick one of the others.

## Dashboard

`x-sched up` prints a sign-in link. If your Hub runs on a server, forward the port first: `ssh -L 8791:127.0.0.1:8791 <hub-host>`.

| Dark (default) | Light |
|:---:|:---:|
| ![Overview, dark theme](docs/screenshots/overview-dark.png) | ![Overview, light theme](docs/screenshots/overview-light.png) |
| **24h GPU / CPU timeline** | **Bilingual UI (EN / ZH toggle)** |
| ![Timeline, dark theme](docs/screenshots/timeline-dark.png) | ![Overview, Chinese UI](docs/screenshots/overview-zh.png) |

<details>
<summary><b>Policy, GPU lending, and fair-share rules</b></summary>
<br/>

![Rules page, dark theme](docs/screenshots/rules-dark.png)

</details>

## Documentation

| Guide | What's inside |
|---|---|
| [Concepts](docs/concepts.md) | Pools, lines, families, kinds, pins, slots, artifacts, policy profiles, task lifecycle |
| [Job headers](docs/job-headers.md) | `# gpus=`, `# kind=`, `# after=`, `# needs=`, `# outputs=`, `# env=`, `# items=` and more |
| [Architecture](docs/architecture.md) | Solver filter/score pipeline, Hub subsystems, lifecycle FSM, providers, agent build |
| [Cost model](docs/cost-model.md) | `scoring='cost'`, shadow mode, synthetic and trace validation |
| [Simulator](docs/simulator.md) | `x-sched sim`, trace format, multi-GPU, `--compare` sweeps |
| [Configuration](docs/configuration.md) | `cluster.json`, `hub.json`, `agent.json`, `policy.json`, profiles, privacy lists |
| [HTTP API](docs/api.md) | HMAC-signed `/v1/submit`, `/v1/snapshot`, `/v1/why`, `/v1/metrics`, `/v1/policy`, ... |
| [Operations](docs/operations.md) | Production deployment, monitoring, shadow rollout, troubleshooting |
| [Changelog](CHANGELOG.md) | Release history |

## Supported platforms

| Role | Linux | macOS | WSL2 | Native Windows |
|---|:---:|:---:|:---:|:---:|
| Hub, dashboard, CLI, MCP, simulator | ✅ | ✅ | ✅ | ❌ |
| Compute node (`agent.py`) | ✅ NVIDIA via `nvidia-smi`, CPU via `/proc` | ⚠️ CPU-only, for development | ✅ includes `bwrap` netns guard | ❌ |

On WSL2, keep the Hub's SQLite files on the Linux filesystem (not `/mnt/c`) for reliable `flock` and WAL. Native Windows lacks POSIX process groups and `fcntl`; use WSL2.

## FAQ

<details>
<summary><b>Will x-sched ever kill my colleagues' jobs?</b></summary>
<br/>
No. It only manages processes it launched. Other users' GPU processes are attributed by PID and counted as occupied memory, and GPUs you mark <i>Lent</i> are excluded from placement immediately. Even its own running jobs are not stopped by the waste guard; only queued siblings are held.
</details>

<details>
<summary><b>Does my laptop have to stay on?</b></summary>
<br/>
Jobs already running on remote nodes keep running while the Hub sleeps. When it wakes, it connects to the nodes again on its own and starts queued jobs. For a 24/7 queue, run <code>x-sched up</code> on any always-on Linux machine instead.
</details>

<details>
<summary><b>Is this a Slurm replacement?</b></summary>
<br/>
For a handful of mixed machines without root, often yes. For dedicated HPC clusters or jobs that span several hosts, no: x-sched schedules multi-GPU jobs within a single host only.
</details>

<details>
<summary><b>Is it safe for untrusted users?</b></summary>
<br/>
No. x-sched is a trusted-lab scheduler, not a sandbox. Jobs run as your Unix user and are expected to respect <code>CUDA_VISIBLE_DEVICES</code>, <code>XP_CPU</code>, and <code>XP_GPU_GIB</code>. API calls are HMAC-signed, and all hostnames, keys, and policies stay outside the repository (by default in <code>~/.xkernel/</code>). See <a href="SECURITY.md">SECURITY.md</a>.
</details>

## Contributing

Issues and pull requests are welcome; start with [CONTRIBUTING.md](CONTRIBUTING.md). The full check suite runs offline in about two minutes:

```bash
python3 -W ignore::ResourceWarning -m unittest discover -s tests -p "test_*.py"
python3 scripts/build_agent.py --check      # standalone agent matches x_sched/agent_src/
python3 scripts/scan_hygiene.py .           # secrets, personal paths, private IPs
python3 scripts/release/check_release.py    # version, wheel/sdist, agent bundle, hygiene
```

## License

[MIT](LICENSE)

<div align="center">
<br/>
<sub>Built for research labs that would rather train models than babysit GPUs.</sub>
</div>
