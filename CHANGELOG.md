# Changelog

All notable changes to `x-sched` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.5.0] - Unreleased

### Security

- **Agents, CLI, MCP server and dashboard accept only replies signed by their own Hub.** Requests were already signed, replies were not. On a shared server another account could listen on the Hub's port while the Hub or its SSH tunnel was down and have agents run commands or install code as you.
- **The dashboard needs a sign-in link.** `x-sched up` prints it. Before, every account on the machine that runs the Hub could open the dashboard, see job commands and change policy. `hub.panel_login: false` turns this off. `x-sched demo` still opens without it.
- The state directory, `~/.xkernel` by default, is readable only by its owner. It holds job commands, logs and the job database. `up` warns when a custom `state_dir` also holds other files and therefore stays open.

### Changed

- `x-sched up` restarts the parts whose version, configuration or key changed: Hub, dashboard, agents and tunnels. Before, a change in `cluster.json` had no effect until `down` and `up`. Running jobs continue. Array items in progress on a restarted agent start again.
- Local agents run from `~/.xkernel/agent.py`. Self-update no longer rewrites the installed package.
- The dashboard's Scheduler Core page is hidden unless `core_page` is set in the dashboard config. The endpoints it needs are not part of x-sched.

### Fixed

- **`x-sched node add` works while the cluster is running.** The Hub did not learn about the new node, which stayed "waiting for heartbeat" until `down` and `up`.
- **Jobs run on remote nodes that have a `~/workspace`.** The agent took the `~` in its state path literally, so every job there failed with "No such file or directory". On other nodes it kept its state in a directory named `~`, which the new agent moves to `~/.xkernel`.
- `x-sched up` reports why it failed. It printed "x-sched is up" even when the Hub could not start.
- `x-sched up` explains when another program uses the Hub's or the dashboard's port.
- `x-sched up`, `down` and `node rm` recognize their processes by command line. After a reboot they could take another process with the same PID for an agent, or stop it.
- The dashboard counted nodes without a GPU as offline.

## [3.4.1] - 2026-12-26

- Wait for a committed policy revision before reloading the browser in release verification. A preview alone cannot satisfy the check.
- Exclude explicitly unattributable GPU samples from automatic family decisions.

## [3.4.0] - 2026-12-26

- Apply machine modes, VRAM limits and headroom, sharing thresholds and line weights from the dashboard with revision checks.
- Run a batch with `x-sched run --sweep`, preview with `--dry-run` and inspect per-job submission and completion results.
- CPU-only CLI and MCP jobs default to one core. Explicit reservations remain in effect.
- Enable opt-in single-GPU cooperative checkpoint handoff under measured external memory pressure.
- Monitor idle GPU families automatically on `up`, with cold-start and ownership checks. Use `--no-guard` to opt out.
- Verify the installed wheel, browser controls, CLI, MCP, demo and public distribution at release time.

## [3.3.1] - 2026-12-10

### Added

- **Dense 24h multi-task / co-located live-demo history & hydrated short-window ring**: `x-sched demo --live` pre-seeds 24 hours of overlapping GPU + CPU runs (`--history-hours 24`) across 4 research lines (`nlp`, `vision`, `speech`, `bio`) and submits a 25-job catalog with `--after` DAG chains; `History._hydrate_ring()` preloads the last 2 hours from SQLite on panel startup so `Trends 30m` and KPI sparklines retain continuity across restarts.
- **Emulated CPU/memory telemetry (`host_override.emulate_cpu` / `emulate_mem`)**: virtual/emulated lab nodes on macOS report realistic job-derived CPU and host RAM utilization instead of `0%`.

### Fixed

- **Dynamic VRAM progress bar colors for custom lines (`x_sched/panel/static/index.html`)**: generated `.r4-memory-bar .line-${id}` dynamically from cluster line config (and removed stale hardcoded line selectors), fixing transparent dark gaps in the `VRAM · Ours` KPI bar and per-GPU memory bars for user-defined research lines, with deterministic line ordering.
- **Multi-GPU gang VRAM & Timeline attribution (`x_sched/panel/server.py`)**: `Adapter.job()`, `Adapter.machine()`, and `History.observe()` now attribute every GPU in a gang attempt's `slots` (e.g. `gpu-node-b/0,1`) to `Ours`, preventing secondary gang GPUs from leaking into `Others` or showing `Busy` on `Policy & Rules`, and recording all gang GPU lanes in the Timeline.
- **Eliminated cold-start sparkline cliff**: `History._hydrate_ring()` defers the first live sample briefly after hydrating recent SQLite rows, and the live demo aligns seeded history with steady-state VRAM and removes idle-GPU 420 MiB phantom overhead.
- **Test stability**: `HubShadowModeTests` now uses hex-encoded HMAC keys to prevent a 4.6% random whitespace-stripping flake.

## [3.3.0] - 2026-12-10

### Added

- **Live demo lab (`x-sched demo --live`)**: starts the real Hub, web panel and four real node agents on one machine with emulated GPUs (1× RTX 5090, 8× A800 shared with simulated colleagues, 2× H200, 4× RTX 4090) published through the standard `statusfile:` GPU source, pre-seeds 24 hours of dense multi-line/co-located history (`--history-hours 24`), and runs a realistic 4-line ML workload (GPU training, co-locatable evals, CPU prep, and `--after` DAG chains) submitted with the real CLI. Jobs are placed by the real solver and launched by the real agents; only the GPUs are simulated (`x_sched/lab/`).
- **Real recordings**: `scripts/record_demos.py` now records every README GIF and screenshot from the live lab: a real terminal session, real MCP tool calls next to the live cluster state, the real panel during a submission burst, and lending a GPU from the Rules page (written to the Hub policy).
- **Human-friendly `x-sched why`**: per-node verdicts in plain English (fits now / why not / when a GPU frees up), slot and progress bar with ETA for running jobs; `--json` keeps the raw solver explanation.
- **Colored `x-sched ps`** (TTY only; honors `NO_COLOR` / `FORCE_COLOR`) and gang jobs shown as `gpu-node-b/0,1`.
- `cluster.json` nodes accept `env` (job environment) and `agent_extra` (any `agent.json` key); agents accept `cpu_phys` and `host_override`.

### Fixed

- **GPUs probed by `x-sched node add` never reached the agent**: `render_cluster` dropped the node `gpus` inventory, so agents registered zero GPU slots and GPU jobs could not be placed.
- **Panel crashed in real (non-demo) mode**: an i18n extraction had produced `return_I(...)` calls (`ReferenceError`), and the Rules page required demo-only data (`Cannot read properties of undefined`). The panel now derives its Rules model from the Hub policy, and GPU lending from the panel is written to the Hub.
- **Panel showed empty KPIs for real clusters**: the generated `dashboard.config.json` lacked machine order, GPU counts and line colors; it now includes order, subtitles (`8× A800 80G · 128 cores · 1024 GB RAM`), GPU counts and a colored line legend.
- `x-sched up` started the panel with the default `~/.xkernel` history database and without the cluster's dashboard config; both now come from the cluster's state directory.
- Hub snapshots and the MCP `cluster_status` tool now account for every slot of a multi-GPU (gang) job, not just the first.
- Panel version badge is read from the installed package instead of a hard-coded `v3.0`; several untranslated strings in the English Rules page.

## [3.2.1] - 2026-12-09

### Fixed

- **Immediate read-after-write snapshot consistency in Hub (`x_sched/kernel/hub.py`)**: `op_submit`, `op_cancel`, and `op_retry` now publish `self.view` synchronously before returning, eliminating the up-to-2s stale snapshot window when running `x-sched run && x-sched ps` or calling MCP `run_job` immediately followed by `list_jobs`.
- **Clean Hub loop shutdown (`Hub.stop()`) and safe `save_hv()` teardown**: prevents background loop threads from racing with temporary directory cleanup during tests and short-lived runs.

## [3.2.0] - 2026-12-09

### Added

- **Zero-dependency stdlib MCP server (`x_sched/mcp_server.py`, `x-sched mcp`)**: speaks JSON-RPC 2.0 over stdio (both newline-delimited and `Content-Length` framed) and exposes 8 structured tools (`cluster_status`, `run_job`, `list_jobs`, `job_logs`, `why_job`, `cancel_job`, `add_node`, `set_gpu_access`) for Claude Code, Codex, Cursor, Windsurf, and Antigravity.
- **One-command agent integration (`x-sched install-agent`)**: installs bundled skills and safely merges the `x-sched` MCP server entry into `~/.claude.json` (`--claude`), `~/.cursor/mcp.json` (`--cursor`), and `~/.codex/config.toml` (`--codex`), with `--dry-run` and `--json` support.

### Changed

- Upgraded bundled `x-sched` and `x-sched-deploy` skills to the zero-friction Agent-Native workflow (MCP-first with `x-sched up` / `node add` / `run` / `ps` / `logs` CLI fallback, no `source env.sh` boilerplate, and clear 2-tier laptop vs lab-Linux deployment options without requiring a dedicated orchestrator box).
- Updated `README.md` and `README.zh.md` to highlight the Agent-Native setup alongside the 4-command CLI Quickstart.

## [3.1.0] - 2026-12-09

### Added

- **Zero-friction everyday CLI (`x-sched run / ps / logs / cancel / why / node`)**:
  - `x-sched run [--gpu 12G] [--gpus N] [--cpu-only] [--wait] -- <cmd...>` submits commands or `.sh` scripts with auto-generated readable job names and human-friendly size parsing (`12G`, `4096M`).
  - `x-sched ps` displays a clean table of running, pending, and recent jobs (pass `--all` for full history or `--json` for scripts).
  - `x-sched logs <job> [-n LINES] [-f]` views or follows job stdout/stderr logs seamlessly for both local and remote SSH nodes.
  - `x-sched cancel <job...>` and `x-sched why <job>` expose everyday job control directly under `x-sched`.
  - `x-sched node add <ssh-host>` auto-probes remote GPUs, CPU cores, RAM, and workspace over SSH, updates `cluster.json`, and deploys the node immediately; `x-sched node rm <name>` cleanly removes a remote node.
- **Zero-`env.sh` client config auto-discovery**: `render_cluster()` now writes `~/.xkernel/xctl.json` (mode `0600`), and `xctl.client()` automatically resolves Hub URL and admin key from `~/.xkernel/xctl.json` or `cluster.json` across new terminals (explicit `XK_*` environment variables still take precedence).
- **Auto-initializing `x-sched up`**: running `x-sched up` on a fresh machine automatically probes local GPUs, scaffolds `~/.xkernel/cluster.json`, and launches Hub, Panel, and Agent in one command.

### Changed

- Reorganized `x-sched --help` with progressive disclosure: 10 everyday commands up front and advanced/ops commands grouped separately.
- Switched `x-sched init`, `up`, `down`, `node`, `run`, `ps`, and `install-skill` to crisp human-readable output by default, with `--json` for scripting and automation.

## [3.0.0] - 2026-12-09

### Added

- **Single-host multi-GPU gang scheduling (`--gpus N` / `# gpus=N`)**: atomic multi-slot reservation on a single host (`Req.gpus`, `Decision.slots`, `RunV.slots`, `Attempt.slots`), simulator gang-slot support, and automatic agent launch environment injection (`CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, `MASTER_PORT`).
- **Unified seconds-based cost model (`scoring='cost'`) and Hub shadow mode**: `cost_score` in `x_sched/kernel/solver_plugins.py` expresses finish time, co-location contention, opportunity cost, and host-baseline policy penalties in seconds (`docs/cost-model.md`). Hub `"solver_shadow"` evaluates an alternate scorer in isolation on every round without affecting live dispatch and exposes rolling diff counters (`rounds`, `diff_rounds`, `diff_rate`, `recent_diffs`) at `GET /v1/metrics`.
- **Named policy profiles and pluggable submission gates**: `x_sched/gates/profiles.py` introduces permissive `default` (alias `open`, `off`/`off`), advisory `warn`, and `strict-lab` (`enforce`/`enforce`) presets; `x_sched/gates/registry.py` provides the `Gate` protocol and `GateRegistry` loadable via config (`gates`), `XK_GATES`, Python entry points (`x_sched.gates`), or programmatic registration.
- **Explicit Task lifecycle FSM and spec/status separation**: `x_sched/kernel/lifecycle.py` validates every Hub state transition via `transition_task()` (`VALID_TRANSITIONS`, `InvalidTransitionError`) and separates immutable user headers (`Task.hdr`) from mutable runtime state (`Task.status: TaskStatus`) with transparent SQLite migration.
- **Elastic compute Provider plugin interface**: `x_sched/providers/` (`Provider`, `ProviderRegistry`, `ColabProvider`, `ShellProvider`) extracts backend eligibility, expiry/urgency planning, run payload preparation, and quota-locked `acquire_cmd` / `release_cmd` lifecycle hooks out of `hub.py`.
- **Modular agent source and deterministic single-file builder**: decomposed the node agent into six modules under `x_sched/agent_src/` (`_header.py`, `telemetry.py`, `protect.py`, `code_sync.py`, `runner.py`, `core.py`) with `scripts/build_agent.py` (and `--check` parity verification) generating the standalone stdlib-only `x_sched/kernel/agent.py`.
- **Explicit Filter/Score placement pipeline**: `x_sched/kernel/solver_plugins.py` unifies `HOST_FILTERS` and `SLOT_FILTERS` across `solver.solve()` and `solver.explain()`, backed by 300-seed stdlib property-based tests (`tests/test_solver_properties.py`).
- **Offline trace-driven discrete-event simulator (`x_sched/sim/`, `x-sched sim`)**: deterministic replay of synthetic workloads and `.jsonl`/`.jsonl.gz` traces, multi-GPU gang accounting, pluggable co-location slowdown models, `--compare` parameter sweeps, and JSON/Markdown reports (`docs/simulator.md`).
- **Pluggable notification and audit hooks (`x_sched/kernel/hooks.py`)**: programmatic registration (`hooks.register(...)`), `$XK_HOOKS_MODULE` lazy loading, and optional JSONL sinks (`notify.jsonl`, `audit.jsonl`).
- **Configuration-driven site policy rules**: `privacy_hard_exclude`, `colab.red_patterns`, `restricted_compute_pools`, and agent `protected_processes` with unit coverage in `tests/test_config_rules.py`, `tests/test_hooks.py`, and `tests/test_plan_specs.py`.
- **Reference documentation and MkDocs site config**: added `docs/concepts.md`, `docs/job-headers.md`, `docs/api.md`, `docs/cost-model.md`, `docs/simulator.md`, and `mkdocs.yml`, and rewrote `README.md`, `README.zh.md`, `docs/architecture.md`, `docs/configuration.md`, and `docs/operations.md` with measured benchmarks.
- **Open-source community, CI, and release tooling**: `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, GitHub issue/PR templates, optional-dependencies CI job (`optional-deps`), `.github/workflows/release.yml`, `scripts/release/check_release.py`, and `scripts/release/export_public.sh`.

### Changed

- Decomposed Hub subsystems into focused modules: `hub_breaker.py` (`FamilyBreaker`), `hub_drive.py` (`DriveLeaseCoordinator`), `hub_array.py` (`HubArrayMixin`), `hub_metrics.py` (`HubMetricsMixin`), and `hub_http.py`.
- Changed default cluster initialization (`x-sched init`) to `policy_profile: "default"` (permissive out of the box), with `--policy-profile strict-lab` or `--policy-profile warn` as opt-in governance modes.
- Standardized internal imports across `x_sched/` to package-relative imports and updated `tests/` to package imports (`from x_sched...`), eliminating `sys.path.insert` path manipulation.
- Standardized Python source code, docstrings, logs, error messages, test names, and fixtures to English with neutral example identifiers (`gpu-node-a`, `line-a`), keeping all Chinese strings isolated to `README.zh.md` and panel i18n resources (`x_sched/panel/i18n.json`, `i18n-runtime.js`).
- Renamed ticket-numbered test modules to behavior-oriented names (including `test_checkpoint_contract_and_why.py`, `test_high_sm_spread.py`, `test_pool_normalization.py`, `test_output_verification_and_transfer.py`, `test_outputs_home_sync_and_accounting.py`, `test_quota_release_drain_and_transfer.py`, `test_relay_oom_breaker_and_staging.py`, and `test_remote_timeout_and_zombie_scan.py`).
- Made `perf_gate` active immediately when enabled without hardcoded rollout timestamps.
- Switched `pyproject.toml` to dynamic version sourcing from `x_sched.__version__` (`3.0.0`).

### Fixed

- Hardened container/co-located GPU busy sampling (`unknown_foreign_pid` / `unknown_colocated` instead of stale `0.0`), shared-card external VRAM attribution (`ext_known` + `torch_mem` preference + `vram_unattributed` filtering), `measured_estimates_exempt` header propagation, coarse cross-size VRAM guard, and per-pool remote upload size caps (`direct_upload_max_bytes`).

### Removed

- Removed the legacy migration path and hardcoded internal deployment rules/defaults from the core scheduler, agent, and gates.
- Removed `tests/conftest.py` and `sys.path.insert` shims from `x_sched/kernel/__init__.py`.

## [2.2.0] - 2026-11-24

### Changed

- Visual updates for the dashboard and documentation: dark/light SVG branding, architecture diagrams, synthetic demo recordings, and refined dashboard CSS.

## [2.1.0] - 2026-11-23

### Fixed

- Relaxed solver microbenchmark timing margin for shared CI runners.

## [2.0.0] - 2026-11-23

### Added

- Microkernel GPU/CPU compute scheduler (`x_sched.kernel`), performance toolkit (`x_sched.perf_kit`), GPU waste guard and efficiency gates (`x_sched.gates`), and single-process Hub-direct bilingual web dashboard (`x_sched.panel`).
