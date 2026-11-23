# Architecture

Compute Scheduler v2 separates **scheduling decisions**, **node execution**, **efficiency governance**, and **visualization** into four clean, zero-dependency stdlib packages under `compute_scheduler/`.

## 1. Microkernel (`compute_scheduler/kernel/`)

- **`schema.py`**: Immutable `Snapshot` / `Decision` / `Req` views passed to the solver, SQLite WAL persistence (6 tables + periodic `VACUUM` + JSONL archive), and job-script header parsing (`# gpu_gib=`, `# cpu=`, `# needs=`, `# outputs=`, `# env=`, `# pin_reason=`, `# items=`, `# after=`).
- **`solver.py`**: Strictly pure function `solve(snapshot, now) -> list[Decision]`. No I/O, no wall clock, deterministic output, **~3.7 ms median** for 50 GPUs / 1,000 queued tasks.
  - **Heavy vs. light GPU placement**: Heavy training prefers empty cards over stacking past host baselines; lightweight eval/inference fills spare VRAM on active cards.
  - **Best-Fit & large-VRAM protection**: Softly steers small jobs away from `≥100 GiB` cards when smaller cards are available, while allowing overflow instead of leaving GPUs idle.
  - **Smart CPU routing (`cpu_host_cost`)**: Scores CPU slots using live `load1m / cpu_phys`, booked CPU/RAM ratios, core capacity, and configurable control-plane / low-RAM penalties.
  - **Foreign process awareness**: Scales estimated runtime by observed GPU utilization when external non-pool processes occupy a shared card.
- **`hub.py`**: Single-writer control loop over an HTTP+HMAC server. Handles long-polling agents, task arrays (`/v1/items/<task>`), measured family calibration (VRAM, RAM, CPU down/upward adjustments), smart pin softening (`pin_soften`), pure-gate `--after` relaxation (`is_pure_gate_after`), `quota_group` cooldowns, family circuit breakers (`import` and `perf`), and zero-downtime agent rolling updates.
- **`agent.py`**: Single-file node worker. Runs isolated process groups, enforces `memory_protect()` (sacrificing CPU jobs before GPU jobs), monitors multi-mount `extra_disk_floors`, injects runtime accelerators (`TF32`, BLAS/OpenMP thread caps, `OMP_WAIT_POLICY=PASSIVE`, child-process CUDA context leak warnings), emits 30s/120s host receipts, and supports read-only `telemetry_statusfile` bridging for elastic cloud GPUs.
- **`relay.py` & `portable.py`**: Cross-pool artifact, code, and environment transport with `tar -T` (immune to `ARG_MAX`), SHA-256 verification, measured-bandwidth routing, and verified replica tracking.
- **`xctl.py`**: CLI client (`xctl`) with automatic `perf_kit` code bundling and `xctl receipt <task>` generation from live Hub telemetry.

## 2. Efficiency Gates (`compute_scheduler/gates/`)

- **`pin_policy.py`**: Structured enum validation for hard pins (`hw_timing_fairness`, `vram_physical_min`, `vllm_whole_card`, `debug_single_host`, `checkpoint_resume`, `huge_data`, `sealed_data`).
- **`perf_gate.py`**: Pre-submission performance receipt checks, VRAM anti-inflation / anti-cross-tier guardrails, and per-kind rules (`train-small` packing, `eval` multi-checkpoint batching, `cpu` worker matching).
- **`gpu_idle_guard.py`**: 4-minute running guard + 1-hour short-batch detector. Automatically triggers `POST /v1/family` `hold (kind=perf)` on queued siblings once `≥2` distinct tasks confirm severe waste (never interrupts running jobs), and auto-resumes once a fixed run reaches `gpu_busy ≥ 50%`.
- **`halving.py` & `goodput.py` & `audit.py`**: Successive halving for hyperparameter sweeps, BF16 MFU / goodput accounting, and weekly cluster efficiency auditing.

## 3. Reusable Performance Kit (`compute_scheduler/perf_kit/`)

Drop-in primitives automatically bundled whenever imported by job scripts:
- `packed_dataset.py`: Zero-decode contiguous binary sharded dataset I/O.
- `cpu_gpu_pipeline.py`: Bounded multiprocessing producer/consumer pipeline with BLAS thread guards and zero worker CUDA context leaks.
- `shared_vllm.py`: Explicit KV-cache budget calculator and bounded `$XP_CPU` worker pools.
- `torch_fast.py`: Fast-path PyTorch setup, vectorized batch signal helpers, and numerical equivalence checks.

## 4. Hub-Direct Real-Time Panel (`compute_scheduler/panel/`)

- **`server.py`**: Lightweight HTTP + SSE server polling `/v1/snapshot`, `/v1/telemetry`, and `/v1/policy`, recording 10s ring + 1m SQLite history (`:memory:` in `--demo` mode), and forwarding policy mutations atomically to Hub `/v1/policy`.
- **`demo.py`**: Self-contained 4-node synthetic cluster generator powering `compute-scheduler demo`.
- **`static/`**: Zero-build dark/light dashboard UI with config-driven dynamic line & host palettes.
