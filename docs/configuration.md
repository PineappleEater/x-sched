# Policy and CLI reference

JSON is the only supported policy encoding in this release. See the complete
[portable schema example](../examples/laboratory.json). Unknown fields are rejected.
Runtime policy apply accepts the complete document and permits machine `mode`,
`gpu_priority`, `cpu`, `cpu_hard_max` and mode `cpu_margin`, `yield_mem_frac` edits.
All must remain within deployment bounds. Other fields and `hard_limits` cannot change through
CLI/HTTP; an administrator changes them offline and restarts/revalidates a deployment.

| Field | Meaning |
| --- | --- |
| `version`, `revision` | Schema and compare-and-swap revision |
| `machines.<name>.adapter` | `local`, `ssh_nvidia`, `colab` |
| `work`, `python`, `ssh` | Existing node working directory, interpreter, SSH alias |
| `data` | Label-to-path map exported as normalized uppercase `XP_DATA_*` |
| `gpus`, `gpu_priority` | Allowed device capacities in GiB and preference 1–9 |
| `cpu`, `cpu_hard_max` | Base allocation target and absolute admission ceiling |
| `memory_floor_gib`, `disk_min_gib` | Minimum free node resources before launch |
| `swap_check_below_gib`, `swap_min_free_gib` | Check swap headroom only below this physical RAM threshold; zero swap minimum disables that branch |
| `shared`, `base_cards`, `max_cards` | Keeper-managed base/excess permission |
| `probe_rank` | Relative speed class for probe placement; larger means slower, independent of machine preference |
| `priority`, `mode`, `allow_jobs` | Machine preference, preset and submission permission |
| `colab_cli`, `ledger` | Read-only CLI executable and optional JSONL CU ledger |
| `modes` | All three presets: GPU fraction/margin, CPU fraction/margin, launch gap, stack limit, idle thresholds and yield fraction |
| `hard_limits` | Per-machine allowed GPUs, GPU/CPU/card ceilings and excess resumability |
| `gates` | Probe scale/family threshold, freshness, efficiency, peak safety/accounting factors and recent-launch horizon |

The minimal example intentionally contains no GPU. For GPU work, explicitly add
the permitted device to both machine and hard-limit sets; configure physical
capacity and margins. There is no auto-discovery that grants new GPU permissions.
`hard_limits.excess_resumable_only` is always enforced for shared excess work in
this release even if disabled in config; base/non-resumable work never moves.

## Commands

```sh
compute-scheduler --policy policy.json --state .pool submit --name JOB --script job.sh \
  --needs demo_train --gpu-gib 12 --cpu 4 --processes 4 --est-h 2 \
  --probe PROBE --entrypoint train.py --model tiny
compute-scheduler status
compute-scheduler show JOB
compute-scheduler cancel JOB
compute-scheduler retry JOB --cascade
compute-scheduler set-cpu JOB 4
compute-scheduler backlog add --name OPTIONAL --script optional.sh --priority 9
compute-scheduler policy diff proposed.json
compute-scheduler policy apply proposed.json
compute-scheduler policy rollback
```

All pool verbs also work under `compute-scheduler pool ...`. Dependencies use
comma-separated `--after`; data uses comma-separated `--needs`. Default dependencies
pin consumers to the producer machine. `--anywhere` is an explicit statement that
outputs are accessible on other candidates or no upstream artifact is consumed.
CPU-only jobs can set `--cpu-max` to borrow idle CPU within policy; GPU jobs use
fixed CPU. `set-cpu` adjusts accounting, not live process thread settings.
The base CPU target never overrides external load or the physical CPU limit.
CPU admission uses active time from two `/proc/stat` readings; I/O wait and guest
double counting are excluded. Affinity and cgroup CPU quotas bound capacity;
quota-limited collectors use cgroup usage time instead of host busy time. Owned
CPU credit requires tagged processes with matching PID/start identity (and the
same cgroup when quota-limited). Unreadable attribution grants no CPU credit.
Recent allocations already visible in active time are not charged twice. Legacy
adapter snapshots without active counters use conservative load-based admission;
partial or inconsistent active counters reject placement.
After the policy's continuous underuse window, CPU accounting may borrow above
the current physical target up to the configured accounting factor, bounded by
the machine's absolute ceiling. New work's estimated CPU demand, observed pool
CPU and unseen recent starts must still fit physical headroom. A telemetry gap
resets the underuse window. Launch guards recheck fresh counters and controller
evidence; this changes admission only, never an active process's thread count.
Missing/nonfinite resource telemetry and explicit node memory pressure reject
placement. Recent starts reserve requested host memory until the policy telemetry
catch-up horizon; this deliberately favors safety while allocations become visible.
The local/SSH collector sets memory pressure when effective available RAM falls
below its floor, or when physical RAM is below `swap_check_below_gib` and a
configured swap reserve is exhausted. Full swap with ample RAM does not block
jobs. Container memory floors remain independent of the host swap check.

A GPU probe uses `--is-probe`, actual `--perf-probe` in its script, entrypoint and
model identity. Record `gpu_busy_ratio`, `util_pct` and `peak_gib` with the progress
metrics helper. Large/family runs require successful fresh matching evidence from
the slowest candidate, or an explicitly authorized `--util-waiver` reason. Waivers
are visible in retained queue records and never override hard limits.

`router` runs until stopped; `router --once` performs one admission pass. `node`
is the same controller-side local dispatch spelling, not a separately writable
remote queue. Remote guards are invoked only by the controller over SSH; they
recheck the policy payload and fresh telemetry. Only one router owns a state dir.
Invalid/unavailable policy grants zero new placements; a running router records
the actionable error in `router-health.json`, remains alive and reloads on its
next pass. One-shot CLI calls return the rejection. Node guards reject malformed
policy before collecting resources or starting a job.
A controller crash does not kill its independent supervisors. Losing a supervisor's
SSH input channel makes the remote guard clean up its owned child process group.

## Job contract

Environment: `XP_WORK`, `XP_PY`, `XP_CPU`, `XP_GPU_FRACTION`, `XP_DATA_*`,
`CUDA_VISIBLE_DEVICES`, `JOB_PROGRESS`, `JOB_METRICS`. CUDA memory fractions and
worker counts are cooperative; no per-job cgroup sandbox is installed.

```python
from compute_scheduler.progress import update, report_metrics
update(done=25, total=100, stage="train")
# Call from the measurement/owning process, using actual measured values.
report_metrics(gpu_busy_ratio=0.85, util_pct=90, peak_gib=8)
```

Single-controller queue JSON uses file locks and durable atomic replacement.
Attempt history is retained on retry; scripts remain immutable. Explicit cancellation
is terminal. A failed upstream holds downstream work until `retry --cascade`.
Resumable work interrupted for a shared-card yield returns to pending with an
archived yielded attempt, including when a cooperative checkpoint exits
successfully. Its consumers continue waiting; only a successful resumed attempt
releases them. Stale metrics and the incomplete marker are cleared for the new
placement. Explicit cancellation remains terminal and is never auto-requeued.

GPU process ownership that cannot be read is marked unknown. It cannot justify an
external-owner yield; high unexplained usage also prevents new excess admission.
Shared excess cards with small external jobs remain usable. Yielding requires
known external work and total device usage strictly above the policy fraction
for `gates.yield_samples` fresh consecutive readings. Signal only the most recent
owned resumable job, preserve its incomplete marker first, and allow
`gates.yield_grace_s` for checkpoints. Wait for that job and a new reading before
another yield; usage at or below the threshold clears pressure.

Progress/metrics may report `samples_per_s` or `tokens_per_s`, plus matching
`best_samples_per_s` or `best_tokens_per_s`. The monitor displays measured values
and their ratio; it never derives throughput from utilization. `batch_scan`
measurements are available in GPU tooltips. Sustained optimization opportunities
use `opportunity_*` gates and require a running pool job and known GPU ownership.
CPU timeline areas show sampled pool/external usage, idle core-hours and a dashed
booked-CPU line. GPU counts exclude CPU lanes; machine groups retain collapse state.

Optional PyTorch helpers in `compute_scheduler.performance` profile steps and
report peaks in the owning process. GPU compute time uses the union of kernel
intervals across streams; overlapping kernels are not counted twice. The runtime
package does not install PyTorch or invoke CUDA during monitoring.
