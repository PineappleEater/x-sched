# Core Concepts

This document defines the domain objects and lifecycle rules used across `x-sched` v3.

## 1. Storage Pools (`pool:<id>`)

A **pool** represents a shared filesystem boundary (for example `pool:local`, `pool:a800`, `pool:lab-nas`, or `pool:drive` for cloud storage).

- Each host has one primary local pool (`pool`) and zero or more directly readable `shared_pools` (for example a lab NAS mounted on two servers).
- Two hosts in the same pool can read each other's artifacts with zero transfer time (`stage_s = 0`).
- Moving an artifact between different pools is handled by `x_sched/kernel/relay.py` using measured inter-pool bandwidth (`Snapshot.bw`).
- `pool:drive` is the canonical pool name for elastic Colab/Drive slots.

## 2. Project Lines (`line`)

A **line** is a research project or team queue used for fair-share accounting and home-storage routing.

- Fair-share weights live in `policy.json -> line_weights` (configured via `cluster.json -> lines`).
- `cluster.json` supports automatic line normalization via `line_rules`, `line_exact`, and `line_prefixes`.
- `line_home` maps each line to its default home storage pool for portable output synchronization (`# outputs=` / `# home=`).

## 3. Job Families (`family`)

A **family** groups repeated runs of the same workload (such as folds, seeds, or parameter sweeps).

- Derived automatically from task names by stripping trailing `-(f|s|p|v|r|seed|fold|rep)<digits>` suffixes and replacing standalone numeric segments with `N` (`x_sched/kernel/schema.py:family()`).
- Calibration keys (`calib_key`) further normalize numeric indices while preserving revision tokens (`v2`, `r3`, `p3r3`) and `:packK` suffixes so packed jobs do not reuse single-run resource estimates.
- Used for:
  - Per-family P95 VRAM, host RAM, and CPU calibration (`hub_metrics.py`).
  - Per-tier paired co-location slowdown tables (`Snapshot.paired_slowdown`).
  - Family circuit breakers (`x_sched/kernel/hub_breaker.py`), which pause only queued siblings on repeated identical failures (`import`, `code_missing`, `quick`, `repeat`, or `perf` waste holds).

## 4. Job Kinds (`kind`)

The `# kind=` header (or `--kind` flag) classifies how a job uses hardware and how the solver and `perf_gate` treat it:

| Kind | Resource | Solver Behavior | `strict-lab` Gate Rules |
|---|---|---|---|
| `train-small` | GPU | Always treated as heavy (`HEAVY_KINDS`); prefers empty cards over stacking past baseline | `# packed=K` (`8 <= K <= 16`) + `# pack_rng=per-run\|init-only` (or `# pack_exempt=`); receipt required at `>= 15 GPU-h` |
| `train-large` | GPU | Always heavy; requesting `>= whole_frac` (0.60) VRAM runs whole-card without heavy peers (`WHOLE_KINDS`) | Receipt with `bf16`, `compile`, `fusion` at `>= 15 GPU-h` |
| `eval` | GPU | `FILL_KINDS`: fills spare VRAM on occupied cards when heavy jobs wait; spreads to empty cards if `>= eval_spread_gib` and idle cards exist | `# ckpts=N` (`N >= 4` when batch has `>= 4` checkpoints) or `# ckpt_exempt=`; receipt at `>= 15 GPU-h` |
| `llm-serve` | GPU | Always heavy and `WHOLE_KINDS` (whole-card isolation when `>= whole_frac` VRAM) | Receipt with `concurrency`, `prefix_cache`, `tp_instances` at `>= 15 GPU-h` |
| `cpu` | CPU-only | Routed by `cpu_host_cost` using live `load1m`, booked CPU/RAM, and control-plane penalties | `# workers=` must match `--cpu` or `$XP_CPU` |
| `api` | CPU / Network | `FILL_KINDS`; dispatch retries are capped (`api_dispatches`) to avoid duplicate external billing | `# concurrency=N` (`N >= 8`) or `# concurrency_exempt=` |

When `policy_profile` is `"default"`, `# kind=` is optional; when provided, it is always honored by the solver.

## 5. Slots (`Slot` / `SlotV`)

A **slot** is the schedulable unit on a host:

- GPU slots have IDs `<host>/<index>` (for example `gpu-node-a/0`), a hardware `tier` (`24g`, `32g`, `80g`, `141g`, `l4`, `a100`), usable `vram` (GiB), and optional `quota_group`.
- CPU-only capacity is represented by a single `<host>/cpu` slot (`index=None`, `tier='cpu'`).
- Slot states:
  - `up`: online and ready to accept dispatches.
  - `acquirable`: elastic/on-demand slot (e.g., cloud VM) that the solver can request via an `acquire` decision.
  - `booting`: acquisition in progress.
  - `reclaim`: marked for reclamation (no new tasks; draining).
  - `down`: offline or disabled via `gpu_access` (`off` or `lent`).
- **Single-host multi-GPU (`--gpus N`)**: A task requesting `req.gpus = N > 1` reserves `N` slots on the same host atomically. The primary slot is `attempt.slot` (`slots[0]`), and all occupied slots are listed in `attempt.slots` / `RunV.slots`.

## 6. Pins and Preferences (`pools`, `prefer`, `pin_reason`)

- **Soft preference (`prefer`)**: Passing `--machines` with `--anywhere` (or after pin softening) steers the solver toward those pools (`prefer_mismatch_frac` penalty elsewhere) without blocking placement on idle pools.
- **Hard pin (`pools` / `pin=hard`)**: Restricts placement to the listed pools only. Under `strict-lab` (`pin_gate_mode="enforce"`), hard pins and `exclusive_gpu=1` require a structured `# pin_reason=<enum>[: note]` from `x_sched/gates/pin_policy.py`:
  - `hw_timing_fairness`, `vram_physical_min`, `vllm_whole_card`, `debug_single_host`, `checkpoint_resume`, `huge_data` (`>= 300 GB` registered needs), `sealed_data`, `eval_holdout`, `shared_fs_pool`, `host_credentials`.
  - `data_local_only` is retired; declare `# needs=` / `# outputs=` / `# env=` instead.
- **Smart pin softening (`pin_soften`)**: When enabled in `hub.json`, the Hub can soften eligible hard pins (for example converting `hw_timing_fairness` into a dynamic `fairness_group` hardware-tier lock) so jobs run across equivalent hardware without waiting on a single busy host.

## 7. Artifacts and Replicas

An **artifact** (`Artifact` in `x_sched/kernel/schema.py`) is any versioned input or output tracked by the Hub across storage pools:

- `dataset` / `weights` / `thin` / `checkpoint`: registered via `xctl stage register <id> <path> --pool <pool>` and referenced in jobs with `# needs=<id>`.
- `code:<sha256>`: immutable tarball of source paths declared via `# code=`, uploaded to the Hub and fetched by agents on launch.
- `work:<task>` and `work-static:<line>:<rel_path>`: job outputs declared via `# outputs=` and static workspace inputs, relayed between pools automatically.
- `env:<tag>`: reproducible Python environment defined under `envs/<tag>/` (`lock.txt`, `python_version`, `probe.py`, `hosts.json`).
- **Privacy tiers**: `normal` (may be staged across reachable pools, including `pool:drive`) vs `restricted` (limited to explicit `whitelist` pools; never copied to `pool:drive`).

## 8. Policy Profiles (`default`, `warn`, `strict-lab`)

Submission-time governance is configured via `policy_profile` (`x_sched/gates/profiles.py`):

| Profile | Alias | `perf_gate_mode` | `pin_gate_mode` | Intended Use |
|---|---|---|---|---|
| `default` | `open` | `off` | `off` | Out-of-the-box setup; hard pins and scripts without `# kind=` or `# perf_receipt=` are accepted immediately (optional headers are still honored when present) |
| `warn` | — | `warn` | `warn` | Advisory rollout; emits warnings on missing receipts, kinds, or pin reasons without rejecting submissions (retired pin tokens remain rejected) |
| `strict-lab` | — | `enforce` | `enforce` | Full lab efficiency enforcement (`perf_gate` receipts/packing/anti-pattern lint + `pin_policy` enum validation) |

Precedence (highest to lowest): explicit API/CLI profile argument > environment variables (`XK_PERF_GATE_MODE` / `XK_PIN_GATE_MODE` > `XK_POLICY_PROFILE`) > `hub.json` > `cluster.json -> defaults` > fallback (`default`). Custom gates can be registered via `x_sched/gates/registry.py`, `cluster.json -> gates`, `XK_GATES`, or Python entry points (`x_sched.gates`).

## 9. Task Lifecycle State Machine

Every Task state mutation in the Hub (`hub.py`, `hub_array.py`, `portable.py`) goes through `transition_task()` in `x_sched/kernel/lifecycle.py`, which validates `VALID_TRANSITIONS`, updates `finished_ts`, and records audit metadata (`last_transition_ts`, `last_transition_from`, `last_transition_reason`, `transitions`) in `Task.status`.

```mermaid
stateDiagram-v2
    [*] --> pending : submit
    pending --> running : dispatch attempt
    pending --> verifying_outputs : TaskArray all items done (with outputs)
    pending --> done : TaskArray all items done (no outputs)
    pending --> failed : static doom / TaskArray item failure
    pending --> cancelled : xctl cancel / halving elim

    running --> pending : preempt / lost / OOM requeue / retryable failure
    running --> verifying_outputs : attempt rc=0 (declared outputs)
    running --> done : attempt rc=0 (no outputs to verify)
    running --> failed : retries exhausted / fatal error
    running --> cancelled : xctl cancel / halving elim

    verifying_outputs --> done : outputs verified & synced
    verifying_outputs --> outputs_missing : missing files / verify timeout
    verifying_outputs --> cancelled : xctl cancel

    outputs_missing --> verifying_outputs : re-verify / late sync
    outputs_missing --> pending : xctl retry

    failed --> pending : xctl retry
    cancelled --> pending : xctl retry
    done --> pending : xctl retry (explicit retry=True when post-sync missing)

    done --> [*] : archived after 24h
    failed --> [*] : archived after 24h
    cancelled --> [*] : archived after 24h
```

### Spec vs. Runtime Status Separation

v3 separates immutable user-declared spec metadata (`Task.hdr`) from mutable scheduler runtime state (`Task.status`, dataclass `TaskStatus`):

- **`Task.hdr`**: User headers (`kind`, `card`, `outputs`, `code`, `code_sha`, `pin_reason`, `perf_receipt`, `env`, `home`, `packed`, `halving`, etc.).
- **`Task.status`**: Runtime tracking (`sync`, `drive_archive`, `gpu_oom_n`, `gpu_oom`, `co_loc_oom`, `co_loc_avoid_slots`, `excluded`, `pin_softened`, `halving_elim`, `rc0_attempts`, `api_dispatches`, `last_transition_*`, `transitions`).
- SQLite persists clean spec-only `hdr` alongside `status` and transparently migrates legacy rows on load.
