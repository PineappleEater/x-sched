# Unified Seconds-Based Cost Model (`scoring='cost'`)

`x-sched` supports two pluggable soft-scoring backends in `x_sched/kernel/solver_plugins.py`, selected via `Snapshot.params['scoring']` (or `hub.json -> solver.scoring`):

- **`scoring='legacy'` (default)**: The historical multiplicative heuristic scorer (`legacy_score`), kept bit-for-bit unchanged for safe rollout and shadow comparison.
- **`scoring='cost'`**: A unified seconds-based cost model (`cost_score`) where every placement term has physical units of **seconds**, making trade-offs between hardware speed, data staging, co-location contention, opportunity cost, and policy penalties directly comparable and interpretable.

Hard placement constraints (`HOST_FILTERS` and `SLOT_FILTERS`) are shared identically between `'legacy'`, `'cost'`, and `solver.explain()`.

---

## 1. Formulation

For every candidate slot (and aggregated across slots for multi-GPU gangs via `max(scores) + 0.01 * sum(scores)`), `cost_score` computes:

```text
total_s = finish_time_s + opportunity_cost_s + policy_cost_s
```

1. **`finish_time_s`** (expected runtime + startup overhead in seconds):
   - GPU slots:
     `stage_s + boot_s + est1 * tier_speed * sharing_factor(task, slot, load) * (1 + acquire_cost)`
     where `est1 = task.est_s or 3600.0`.
     - On occupied cards with headroom (`slot_util < stack_util_max`), **proven-light** jobs (`not heavy` and `req.sm` or `fam_sm < heavy_sm`) model contention physically via summed-SM overflow `max(0, cur_sm + job_sm - 1.0) + 0.10 * job_sm * max(cur_sm, 0.1)` rather than assuming full heavy-on-heavy slowdown, while still respecting measured `paired_slowdown` entries whenever present.
     - External GPU utilization (`foreign_util_penalty`) and external VRAM shortfall (`foreign_vram_gib`) are reflected in `load`.
   - CPU-only slots:
     `stage_s + boot_s + est1 * cpu_host_cost(host) * (1 + acquire_cost)`.

2. **`opportunity_cost_s`** (wait seconds imposed on pending heavy or oversized jobs):
   - **Needed empty-card protection (`_max_fit`)**: When a `fill` task (`eval` / `api`, non-heavy) considers an empty card needed by pending heavy jobs (`card_needed`), add `empty_opp_weight * est1 * 2.0`. When it considers a saturated occupied card (`slot_util >= stack_util_max`), add `empty_opp_weight * est1`.
   - **Big-card protection (`>= big_card_gib`)**: When a small job (`req.vram <= big_card_small_gib`) considers a large card:
     - If an eligible empty smaller card exists (`has_empty_small`), add `big_card_opp_s`.
     - Else if an oversized job (`> h200_only_gib`) is waiting on this host (`host in ov_hosts`), add `big_card_opp_s + est1`.
     - Otherwise, add `0.0` (zero-penalty overflow onto idle large cards).

3. **`policy_cost_s`** (host/pool preferences and baseline discipline in seconds):
   - Off preferred pool (`task.prefer`): `+ prefer_mismatch_frac * est1`.
   - Non-prime shared host (`host not in prime_hosts`): `+ shared_host_frac * est1`.
   - Over shared-host baseline (`used_cards >= host_baseline[group]`):
     - Empty cards add `over_baseline_s` (scaled by `host_mode_params` when a host overrides `over_baseline_s` or `tier_over`).
     - Occupied cards hosting heavy/high-SM jobs, unmeasured or large/crowded evals when surplus empty cards exist (`has_unres_empty`), or saturated cards (`slot_util >= stack_util_max`) **also** add `over_baseline_s`. This strict symmetry ensures high-SM jobs always prefer empty cards over stacking, while proven-light small evals (`< eval_spread_gib`, `< 2` peers) pack cleanly past baseline.
   - Light job opening an empty card on an already-occupied host (when not `fill` surplus): `+ open_card_s`.
   - Colab urgency / burn mode: scales `total_s` by `colab_score_mult` (or `0.01` in explicit `colab_burn` mode) so expiring cloud credits drain first while preserving ordering across cloud tiers.
   - Soft co-location OOM avoidance (`task.avoid_slots`): `+ avoid_slot_s` added after urgency scaling.

---

## 2. Parameters (`solver.DEFAULTS`)

| Parameter | Default | Units | Description |
|---|---:|---|---|
| `scoring` | `'legacy'` | enum | Active soft scorer: `'legacy'` or `'cost'`. |
| `over_baseline_s` | `1800.0` | seconds | Penalty per card beyond shared-host baseline (symmetric for high-SM/saturated stacking). |
| `open_card_s` | `300.0` | seconds | Preference for proven-light jobs to pack onto an occupied card with headroom. |
| `empty_opp_weight` | `1.0` | multiplier | Weight on wait seconds imposed on pending heavy jobs when taking a needed empty card. |
| `big_card_opp_s` | `1200.0` | seconds | Base opportunity cost when a small job takes a `>= big_card_gib` card while smaller empty cards exist or oversized jobs wait. |
| `avoid_slot_s` | `86400.0` | seconds | Soft penalty steering re-queued tasks away from recent co-location OOM slots. |
| `prefer_mismatch_frac` | `0.25` | fraction of `est1` | Time penalty when placed outside `task.prefer` pools. |
| `shared_host_frac` | `0.30` | fraction of `est1` | Time penalty for non-prime shared hosts. |

---

## 3. Safe Rollout via Hub Shadow Mode

Before you switch a live cluster from `'legacy'` to `'cost'`, let the Hub compare both for a while ([step by step](operations.md#shadow-mode-rollout-guide-switching-legacy---cost)). With `"solver_shadow": "cost"`, on every `Hub.round(now)`:
- The active scorer produces live decisions as usual.
- When `solver_shadow` is non-empty and differs from the active `scoring` mode, the Hub evaluates `solver.solve(shadow_snap, now)` inside an isolated `try/except` block (saving and restoring `solver.LAST_STARVE` so zero live state is mutated).
- Dispatched `(task, slot, slots)` sets are compared; any difference emits a `SOLVER_SHADOW_DIFF` event and records a compact diff entry (capped at the 50 most recent diffs).
- Rolling counters (`rounds`, `diff_rounds`, `error_rounds`, `diff_rate`, `active_ms_sum`, `shadow_ms_sum`, `active_ms_avg`, `shadow_ms_avg`, `recent_diffs`) are exposed via `hub.shadow_stats()` and `GET /v1/metrics`.

---

## 4. Simulator Validation (`legacy` vs `cost`)

### A. Synthetic 300-Task Heterogeneous Workload (`seed=42`)

Command:

```bash
x-sched sim --synthetic 300 --params '{"scoring":"legacy"}' --compare '{"scoring":"cost"}'
```

| Metric | `legacy` | `cost` | Delta |
|---|---:|---:|---:|
| Tasks completed | 300 | 300 | 0 (+0.0%) |
| Queue wait p50 (s) | 1.3 | 1.2 | -0.1 (-4.4%) |
| Queue wait p95 (s) | 509.4 | 410.9 | -98.5 (-19.3%) |
| JCT p50 (s) | 686.6 | 677.2 | -9.4 (-1.4%) |
| JCT p95 (s) | 2909.4 | 3073.8 | +164.4 (+5.6%) |
| Makespan (h) | 5.677 | 5.588 | -0.089 (-1.6%) |
| GPU utilization | 80.4% | 81.9% | +1.5pp (+1.8%) |
| Idle card-h while waiting | 6.909 | 7.187 | +0.278 (+4.0%) |
| Mean co-loc slowdown | 1.110 | 1.113 | +0.003 (+0.3%) |
| Preemptions | 129 | 37 | -92 (-71.3%) |
| Solver time/round (ms) | 0.122 | 0.120 | -0.002 (-1.4%) |

Across 5 synthetic seeds (`seed=42..46`, 300 tasks each), `cost` improves mean p95 queue wait by **-22.1%** (793.4s → 617.8s), reduces mean idle card-hours while waiting by **-5.7%** (7.275 → 6.863 card-h), reduces mean co-location slowdown (**1.1268 → 1.1246**), and cuts total preemptions by **-47.4%** (215 → 113).

### B. Anonymized Multi-Node Lab Trace (9 hosts, 48 GPUs, 48-hour window, 19,739 submitted tasks)

Command:

```bash
x-sched sim --trace <anonymized-lab-trace.jsonl.gz> --until 48 \
  --params '{"scoring":"legacy"}' --compare '{"scoring":"cost"}'
```

| Metric | `legacy` | `cost` | Delta |
|---|---:|---:|---:|
| Tasks completed | 18,387 | 18,298 | -89 (-0.5%) |
| Queue wait p50 (s) | 1.7 | 1.7 | +0.0 (+0.3%) |
| Queue wait p95 (s) | 8402.6 | 7991.7 | -410.9 (-4.9%) |
| JCT p50 (s) | 2683.7 | 3247.1 | +563.4 (+21.0%) |
| JCT p95 (s) | 35288.3 | 35622.6 | +334.3 (+0.9%) |
| GPU busy (card-h) | 1453.414 | 1453.747 | +0.332 (+0.0%) |
| GPU utilization | 63.1% | 63.1% | +0.0pp (+0.0%) |
| Idle card-h while waiting | 823.855 | 823.523 | -0.333 (-0.0%) |
| Mean co-loc slowdown | 1.202 | 1.131 | -0.071 (-5.9%) |
| Preemptions | 53 | 45 | -8 (-15.1%) |
| Solver rounds | 12,775 | 12,528 | -247 (-1.9%) |
| Solver time/round (ms) | 1.233 | 1.292 | +0.059 (+4.8%) |

### C. Single-Round Solver Latency Benchmark (50 GPUs / 1,000 tasks / 40 running)

- `scoring='legacy'`: **5.57 ms** median (budget `< 10 ms`)
- `scoring='cost'`: **5.57 ms** median (budget `< 10 ms`)
