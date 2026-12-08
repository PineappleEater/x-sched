# Offline Trace-Driven Simulator (`x_sched.sim`)

`x_sched.sim` is a pure, deterministic discrete-event simulator for evaluating changes to `x_sched.kernel.solver.solve()` offline before deploying them to a live cluster. It never imports `x_sched.kernel.hub`, performs no network or subprocess I/O, and requires only the Python 3.10+ standard library.

## Quick Start

Run a 200-task heterogeneous synthetic workload:

```bash
x-sched sim --synthetic 200
```

Compare two solver configurations side by side and export JSON + Markdown reports:

```bash
x-sched sim --synthetic 200 \
  --params '{"pack": 0.92, "stack_heavy": true}' \
  --compare '{"stack_heavy": false}' \
  --out report.json \
  --md report.md
```

Replay a recorded cluster trace (plain `.jsonl` or gzipped `.jsonl.gz`) over a 24-hour window:

```bash
x-sched sim --trace cluster-trace.jsonl.gz --until 24 --compare candidate-params.json
```

## CLI Reference

```
x-sched sim (--trace FILE | --synthetic N)
            [--seed INT]
            [--params JSON|FILE]
            [--compare JSON|FILE]
            [--until HOURS]
            [--round-s SECONDS]
            [--out report.json]
            [--md report.md]
            [--save-trace trace.jsonl.gz]
```

- `--trace FILE`: Load a recorded trace (`.jsonl` or `.jsonl.gz`).
- `--synthetic N`: Generate a deterministic synthetic trace with `N` mixed `train-large`, `train-small`, `eval`, and `cpu` tasks across heterogeneous `24g` / `80g` / `141g` / `cpu` tiers.
- `--params JSON|FILE`: Baseline configuration overrides (inline JSON object or path to a JSON file). Top-level keys `tier_speed`, `line_weights`, `quotas`, and `round_s` configure the `Snapshot`/engine; all other keys pass directly into `Snapshot.params`.
- `--compare JSON|FILE`: Candidate configuration merged on top of `--params`. Prints a side-by-side comparison table with absolute and percentage deltas.
- `--until HOURS`: Truncate simulation at `t0 + HOURS * 3600` seconds (in-flight metrics are integrated cleanly up to the horizon).
- `--round-s SECONDS`: Solver polling interval (default `2.0` seconds). Idle stretches and unchanged queue periods are skipped analytically without wasting solver rounds.
- `--out FILE` / `--md FILE`: Export structured JSON or Markdown reports.

## Trace Format (JSONL)

Each line is a JSON object with a `"type"` discriminator:

1. **`slot` row** — cluster GPU and CPU slots:
   ```json
   {"type": "slot", "slot": "gpu-node-a/0", "host": "gpu-node-a", "pool": "pool:alpha", "tier": "80g", "vram": 78.0, "gpu": true}
   ```
2. **`host` row (optional)** — explicit host CPU/RAM/capabilities (when omitted, sensible defaults are inferred from each host's GPU count and task demands):
   ```json
   {"type": "host", "host": "gpu-node-a", "pool": "pool:alpha", "cpu": 96.0, "ram": 512.0, "cpu_phys": 96.0}
   ```
3. **`task` row** — submitted job specification:
   ```json
   {
     "type": "task", "id": "t0001-train", "family": "line-a-tr-vit-sm", "line": "line-a",
     "kind": "train-small", "req": {"vram": 16.0, "sm": 0.0, "cpu": 4.0, "ram": 16.0},
     "priority": 5, "filler": false, "est_s": 900.0, "submit_ts": 1700000000.0,
     "pools": null, "after": [], "items": null, "exclusive": false, "resumable": true
   }
   ```
4. **`attempt` row** — historical execution telemetry:
   ```json
   {
     "type": "attempt", "task": "t0001-train", "slot": "gpu-node-a/0", "tier": "80g",
     "started_ts": 1700000002.0, "finished_ts": 1700000842.0, "rc": 0,
     "D": {"vram": 16.0, "sm": 0.0, "cpu": 4.0, "ram": 16.0}, "gpu_busy": 0.84
   }
   ```

## Execution Model

- **Virtual clock & events**: Task submissions, attempt completions, and solver rounds aligned to `round_s` (default `2s`). When the ready queue is empty or no state/timer transition occurs, the virtual clock jumps directly to the next event while integrating all continuous-time metrics analytically.
- **Decisions**: `run` starts a simulated attempt; `kill` and `drain` preempt running attempts (resumable tasks preserve completed work fraction; TaskArray workers drain at item boundaries). `stage`, `acquire`, and `release` decisions are ignored in the offline model.
- **Dependencies**: `after=` parent tasks must complete before a child enters the ready queue. Transitive unfinished descendant counts (`Snapshot.desc`) are supplied to the solver for critical-path priority boosts.
- **Causal `fam_sm` telemetry**: Each completed GPU task with a measured `gpu_busy` in the trace appends to its family's sample history. Once a family reaches `>= 2` completions, its running mean is exposed in `Snapshot.fam_sm` — matching what the live hub sees without future lookahead.
- **Tier speed scaling**: A task's solo runtime is taken from its successful (`rc == 0`) trace attempt duration (falling back to `est_s`), normalized by `tier_speed[measured_tier]` and scaled by `tier_speed[simulated_tier]`.

## Pluggable Co-Location Slowdown Model

When multiple GPU jobs share a card, progress is governed by a pluggable function `slowdown_fn(sm_demands: Sequence[float]) -> float` returning a slowdown factor `>= 1.0` (each job advances at rate `1.0 / slowdown` solo-seconds per simulated wall second).

The built-in default (`x_sched.sim.proportional_slowdown`) is proportional SM contention:

```python
def proportional_slowdown(sm_demands: Sequence[float]) -> float:
    total = sum(max(0.0, float(x)) for x in sm_demands)
    return max(1.0, total)
```

- If `sum(sm_demands) <= 1.0`, jobs run at full speed (`1.0x`).
- If `sum(sm_demands) = 1.6` (e.g., two `0.80`-SM jobs stacked on one card), every job on that card slows to `1.6x` while co-located.

Supply a custom model via the Python API:

```python
from x_sched.sim import SimConfig, generate_synthetic_trace, simulate

def quadratic_contention(sm_demands):
    total = sum(sm_demands)
    return 1.0 if total <= 1.0 else total ** 1.5

trace = generate_synthetic_trace(100, seed=42)
result = simulate(trace, SimConfig(slowdown_fn=quadratic_contention))
print(result.metrics)
```

## Metrics

| Metric | Definition |
|---|---|
| `queue_wait_p50_s`, `queue_wait_p95_s` | 50th / 95th percentile of `first_start_ts - ready_ts` across started tasks (`ready_ts` is when all `after=` parents completed). |
| `jct_p50_s`, `jct_p95_s` | 50th / 95th percentile of `finish_ts - submit_ts` across completed tasks. |
| `makespan_h` | Total simulated duration from first submission to last completion (or `--until` horizon). |
| `gpu_busy_hours` | Total GPU card-hours with at least one running job. |
| `idle_card_hours_while_waiting` | **Key waste metric**: GPU card-hours where an online GPU sat idle while at least one ready GPU task waited in the queue (e.g., due to pool pins, VRAM fragmentation, or stacking gates). |
| `mean_coloc_slowdown` | Mean `wall_run_s / solo_work_s` across completed GPU tasks (`1.0` means zero contention). |
| `per_line_gpu_hours`, `per_line_gpu_share` | Per-line attributed GPU card-hours (split equally among co-located jobs on a card) and fraction of total `gpu_busy_hours`. |
| `solver_time_per_round_ms` | Mean wall-clock milliseconds spent inside `solver.solve()` per round. |
