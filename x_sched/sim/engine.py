"""Discrete-event scheduling simulator driven by `x_sched.kernel.solver.solve()`.

Strictly pure and offline: never imports `x_sched.kernel.hub`, performs no network or
subprocess I/O, and executes deterministically for any given trace and configuration.
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..kernel import solver, solver_plugins
from ..kernel.schema import Req, RunV, SlotV, Snapshot, TaskV
from .metrics import SimMetrics, TaskRecord, compute_metrics
from .trace import Trace, TraceTask

SlowdownFn = Callable[[Sequence[float]], float]

_CKPT_INTERVAL_S = 600.0
_MIN_WORK_S = 1e-3
_EPS = 1e-9


def proportional_slowdown(sm_demands: Sequence[float]) -> float:
    """Default co-location slowdown model for a GPU card.

    When the summed SM demand of co-located jobs on a card is <= 1.0, each job runs
    at full speed (slowdown = 1.0). When the sum exceeds 1.0, every job on that card
    slows proportionally to `sum(sm_demands)` (progress rate = `1 / sum(sm_demands)`).
    """
    total = 0.0
    for x in sm_demands:
        if x > 0.0:
            total += float(x)
    return total if total > 1.0 else 1.0


@dataclass(slots=True)
class SimConfig:
    """Configuration for a simulation run."""
    round_s: float = 2.0
    until_hours: float | None = None
    params: dict = field(default_factory=dict)
    tier_speed: dict[str, float] = field(default_factory=dict)
    line_weights: dict[str, float] = field(default_factory=dict)
    quotas: dict[str, int] = field(default_factory=dict)
    slowdown_fn: SlowdownFn = proportional_slowdown

    @classmethod
    def from_params(
        cls,
        raw_params: dict | None = None,
        *,
        round_s: float | None = None,
        until_hours: float | None = None,
        slowdown_fn: SlowdownFn = proportional_slowdown,
    ) -> "SimConfig":
        """Build a `SimConfig` from a unified parameter dictionary.

        Extracts top-level Snapshot/engine keys (`tier_speed`, `line_weights`, `quotas`,
        `round_s`) and passes all remaining keys directly to `Snapshot.params`.
        """
        raw = dict(raw_params or {})
        tier_speed = {str(k): float(v) for k, v in (raw.pop("tier_speed", None) or {}).items()}
        line_weights = {str(k): float(v) for k, v in (raw.pop("line_weights", None) or {}).items()}
        quotas = {str(k): int(v) for k, v in (raw.pop("quotas", None) or {}).items()}
        cfg_round = raw.pop("round_s", None)
        eff_round = float(round_s if round_s is not None else (cfg_round if cfg_round is not None else 2.0))
        return cls(
            round_s=eff_round,
            until_hours=until_hours,
            params=raw,
            tier_speed=tier_speed,
            line_weights=line_weights,
            quotas=quotas,
            slowdown_fn=slowdown_fn,
        )


@dataclass(slots=True)
class SimResult:
    """Full output of a simulation run."""
    metrics: SimMetrics
    tasks: dict[str, TaskRecord]
    fam_sm_final: dict[str, float]
    decisions_count: int


@dataclass(slots=True)
class _TaskState:
    spec: TraceTask
    parents: tuple[str, ...]
    norm_dur_s: float
    sm_true: float
    measured_gpu_busy: float | None
    is_array: bool
    todo: int
    leased: int = 0
    workers: int = 0
    rem_norm_frac: float = 1.0
    state: str = "unsubmitted"  # unsubmitted | waiting_deps | ready | running | done
    ready_ts: float = 0.0
    first_start_ts: float | None = None
    finish_ts: float | None = None
    slots_used: list[str] = field(default_factory=list)
    solo_work_s: float = 0.0
    wall_run_s: float = 0.0
    preemptions: int = 0
    attempt_seq: int = 0


@dataclass(slots=True)
class _ActiveRun:
    run_id: str
    task_id: str
    slot_id: str
    host: str
    line: str
    tier: str
    is_gpu: bool
    started_ts: float
    base_work_s: float
    rem_work_s: float
    sm_true: float
    D: Req
    est_s: float
    priority: int
    filler: bool
    exclusive: bool
    resumable: bool
    array: bool
    fairness_group: str
    family: str
    kind: str
    slots: tuple[str, ...] = ()
    draining: bool = False
    stopping: bool = False


def _next_grid(ts: float, t0: float, round_s: float) -> float:
    if round_s <= 0.0:
        return ts
    steps = (ts - t0) / round_s
    k = math.ceil(steps - _EPS)
    return t0 + k * round_s


def _true_sm(task: TraceTask, measured_gb: float | None, eff_params: dict) -> float:
    if not task.is_gpu:
        return 0.0
    if measured_gb is not None:
        return max(0.0, min(1.0, float(measured_gb)))
    if task.req.sm > 0.0:
        return max(0.0, min(1.0, float(task.req.sm)))
    if task.kind in solver.HEAVY_KINDS:
        return float(eff_params["default_compute_sm"])
    if task.kind in solver_plugins.FILL_KINDS:
        return 0.35
    return float(eff_params["sm_unknown"])


def _compute_descendants(
    active_children: dict[str, set[str]],
) -> dict[str, int]:
    """Count unfinished transitive downstream tasks via `after` (cycle-safe)."""
    if not active_children:
        return {}
    memo: dict[str, set[str]] = {}

    def walk(tid: str) -> set[str]:
        if tid in memo:
            return memo[tid]
        acc: set[str] = set()
        memo[tid] = acc
        for cid in active_children.get(tid, ()):
            acc.add(cid)
            if cid in active_children:
                acc |= walk(cid)
        return acc

    out: dict[str, int] = {}
    for tid in active_children:
        cnt = len(walk(tid))
        if cnt > 0:
            out[tid] = cnt
    return out


def simulate(
    trace: Trace,
    config: SimConfig | None = None,
    *,
    params: dict | None = None,
    round_s: float | None = None,
    until_hours: float | None = None,
    slowdown_fn: SlowdownFn | None = None,
) -> SimResult:
    """Run a deterministic discrete-event simulation of `trace` against `solver.solve()`."""
    wall_t0 = time.perf_counter()

    if config is None:
        config = SimConfig.from_params(
            params,
            round_s=round_s,
            until_hours=until_hours,
            slowdown_fn=slowdown_fn or proportional_slowdown,
        )
    else:
        if params is not None or round_s is not None or until_hours is not None or slowdown_fn is not None:
            merged_params = {
                **config.params,
                **(params or {}),
            }
            if config.tier_speed and "tier_speed" not in merged_params:
                merged_params["tier_speed"] = dict(config.tier_speed)
            if config.line_weights and "line_weights" not in merged_params:
                merged_params["line_weights"] = dict(config.line_weights)
            if config.quotas and "quotas" not in merged_params:
                merged_params["quotas"] = dict(config.quotas)
            config = SimConfig.from_params(
                merged_params,
                round_s=round_s if round_s is not None else config.round_s,
                until_hours=until_hours if until_hours is not None else config.until_hours,
                slowdown_fn=slowdown_fn or config.slowdown_fn,
            )

    eff_params = {**solver.DEFAULTS, **config.params}
    tier_speed = config.tier_speed
    sfn = config.slowdown_fn
    round_interval = max(0.0, float(config.round_s))

    slot_views, host_views = trace.build_cluster_views()
    slots_by_id: dict[str, SlotV] = {s.id: s for s in slot_views}
    gpu_slot_ids: tuple[str, ...] = tuple(s.id for s in slot_views if s.index is not None)
    up_gpu_slot_ids: tuple[str, ...] = tuple(s.id for s in slot_views if s.index is not None and s.state == "up")
    cpu_slot_ids: tuple[str, ...] = tuple(s.id for s in slot_views if s.index is None)
    drive_hosts: set[str] = {n for n, h in host_views.items() if h.pool in solver.DRIVE}

    measured_dur, measured_gb = trace.extract_task_measurements()
    sorted_tasks = sorted(trace.tasks, key=lambda t: (t.submit_ts, t.id))
    known_ids = {t.id for t in sorted_tasks}

    # Prepare per-task runtime state and static TaskV cache for non-array tasks.
    tstates: dict[str, _TaskState] = {}
    static_task_v: dict[str, TaskV] = {}
    children_of: dict[str, list[str]] = collections.defaultdict(list)
    for t in sorted_tasks:
        parents = tuple(p for p in t.after if p in known_ids and p != t.id)
        for p in parents:
            children_of[p].append(t.id)
        if t.id in measured_dur:
            raw_dur, meas_tier = measured_dur[t.id]
            ref_sp = float(tier_speed.get(meas_tier, 1.0)) if meas_tier else 1.0
            norm_dur = raw_dur / max(ref_sp, 1e-6)
        else:
            norm_dur = t.est_s
        norm_dur = max(_MIN_WORK_S, float(norm_dur))
        mgb = measured_gb.get(t.id)
        sm_val = _true_sm(t, mgb, eff_params)
        is_arr = bool(t.items is not None and t.items > 1)
        todo = int(t.items) if is_arr else 1
        tstates[t.id] = _TaskState(
            spec=t,
            parents=parents,
            norm_dur_s=norm_dur,
            sm_true=sm_val,
            measured_gpu_busy=mgb,
            is_array=is_arr,
            todo=todo,
        )
        if not is_arr:
            static_task_v[t.id] = TaskV(
                id=t.id,
                line=t.line,
                priority=t.priority,
                req=t.req,
                submit_ts=t.submit_ts,
                filler=t.filler,
                exclusive=t.exclusive,
                resumable=t.resumable,
                fairness_group=t.fairness_group,
                pools=frozenset(t.pools) if t.pools is not None else None,
                prefer=frozenset(t.prefer),
                requires_cap=frozenset(t.requires_cap),
                est_s=t.est_s,
                array=False,
                todo=1,
                leased=0,
                workers=0,
                max_workers=t.max_workers,
                family=t.family,
                kind=t.kind,
                hosts=frozenset(t.hosts) if t.hosts is not None else None,
            )

    n_tasks = len(sorted_tasks)
    if n_tasks == 0:
        metrics = compute_metrics(
            task_records=[],
            tasks_total=0,
            tasks_submitted=0,
            gpu_slots=len(gpu_slot_ids),
            cpu_slots=len(cpu_slot_ids),
            hosts=len(host_views),
            makespan_s=0.0,
            gpu_busy_s=0.0,
            idle_while_waiting_s=0.0,
            per_line_gpu_s={},
            preemptions=0,
            solver_round_ms=[],
            sim_wall_s=time.perf_counter() - wall_t0,
        )
        return SimResult(metrics=metrics, tasks={}, fam_sm_final={}, decisions_count=0)

    t0 = sorted_tasks[0].submit_ts
    horizon_ts = (t0 + config.until_hours * 3600.0) if config.until_hours is not None else math.inf

    # Dynamic simulation state.
    now = t0
    sub_idx = 0
    tasks_submitted = 0
    submitted_unfinished: set[str] = set()
    ready_ids: set[str] = set()
    ready_gpu_count = 0

    active_runs: dict[str, _ActiveRun] = {}
    slot_runs: dict[str, list[_ActiveRun]] = {s.id: [] for s in slot_views}
    task_runs: dict[str, list[_ActiveRun]] = collections.defaultdict(list)

    # Causal family SM telemetry (>=2 completions).
    fam_sm_samples: dict[str, list[float]] = collections.defaultdict(list)
    fam_sm_cache: dict[str, float] = {}

    # Active unfinished DAG edges (parent -> set of submitted unfinished children).
    active_children: dict[str, set[str]] = {}
    desc_cache: dict[str, int] = {}
    desc_dirty = False

    # Counters for metrics.
    gpu_busy_s = 0.0
    idle_while_waiting_s = 0.0
    per_line_gpu_s: dict[str, float] = collections.defaultdict(float)
    preemptions = 0
    decisions_count = 0
    solver_round_ms: list[float] = []
    max_finish_ts = t0

    def _add_ready(ts_obj: _TaskState, ready_at: float) -> None:
        nonlocal ready_gpu_count
        if ts_obj.spec.id not in ready_ids:
            ts_obj.state = "ready"
            ts_obj.ready_ts = ready_at
            ready_ids.add(ts_obj.spec.id)
            if ts_obj.spec.is_gpu:
                ready_gpu_count += 1

    def _remove_ready(tid: str) -> None:
        nonlocal ready_gpu_count
        if tid in ready_ids:
            ready_ids.remove(tid)
            if tstates[tid].spec.is_gpu:
                ready_gpu_count -= 1

    def _has_waiting_gpu_task() -> bool:
        return ready_gpu_count > 0

    def _slot_slowdown(runs: list[_ActiveRun], is_gpu: bool) -> float:
        if not is_gpu or len(runs) <= 1:
            return 1.0
        val = float(sfn([r.sm_true for r in runs]))
        return val if val >= 1.0 else 1.0

    def _advance_time(dt: float) -> None:
        nonlocal gpu_busy_s, idle_while_waiting_s
        if dt <= 0.0:
            return
        waiting_gpu = _has_waiting_gpu_task()
        slot_sd: dict[str, float] = {}

        for sid in up_gpu_slot_ids:
            runs = slot_runs[sid]
            if not runs:
                if waiting_gpu:
                    idle_while_waiting_s += dt
                continue
            gpu_busy_s += dt
            sd = _slot_slowdown(runs, True)
            slot_sd[sid] = sd
            share_dt = dt / len(runs)
            for r in runs:
                per_line_gpu_s[r.line] += share_dt

        for r in active_runs.values():
            if r.is_gpu:
                sd = max((slot_sd.get(sid, _slot_slowdown(slot_runs[sid], True)) for sid in r.slots), default=1.0)
                prog = dt / sd
            else:
                prog = dt
            r.rem_work_s -= prog
            ts_obj = tstates[r.task_id]
            ts_obj.solo_work_s += prog
            ts_obj.wall_run_s += dt

    def _earliest_finish_ts() -> float:
        best = math.inf
        slot_sd: dict[str, float] = {}
        for sid, runs in slot_runs.items():
            if runs and slots_by_id[sid].index is not None:
                slot_sd[sid] = _slot_slowdown(runs, True)
        for r in active_runs.values():
            sd = max((slot_sd.get(sid, 1.0) for sid in r.slots), default=1.0) if r.is_gpu else 1.0
            rem = max(0.0, r.rem_work_s)
            fin = now + rem * sd
            if fin < best:
                best = fin
        return best

    def _next_solver_unlock_ts() -> float | None:
        """Earliest future timer inside `solver.solve()` that could unlock a blocked ready task."""
        if not ready_ids or not active_runs:
            return None
        best = math.inf
        settle_s = float(eff_params["stack_util_settle_s"])
        probe_s = float(eff_params["stack_probe_s"])
        res_s = float(eff_params["reserve_after_s"])
        h200_gib = float(eff_params["h200_only_gib"])
        h200_res_s = float(eff_params["h200_reserve_after_s"])

        for r in active_runs.values():
            if not r.is_gpu:
                continue
            for delta in (settle_s, probe_s):
                cand = r.started_ts + delta
                if cand > now + _EPS and cand < best:
                    best = cand
            if drive_hosts and r.host in drive_hosts:
                cand = r.started_ts + solver_plugins.COLAB_STABLE_S
                if cand > now + _EPS and cand < best:
                    best = cand

        for tid in ready_ids:
            t = tstates[tid].spec
            if not t.is_gpu or t.filler:
                continue
            wait_thr = h200_res_s if t.req.vram > h200_gib else res_s
            cand = t.submit_ts + wait_thr
            if cand > now + _EPS and cand < best:
                best = cand

        return best if best < math.inf else None

    def _start_run(tid: str, sid: str, sids: tuple[str, ...] = ()) -> bool:
        ts_obj = tstates[tid]
        run_slots = tuple(sids) if sids else (sid,)
        if not run_slots or any(x not in slots_by_id for x in run_slots) or ts_obj.state == "done":
            return False
        sl = slots_by_id[run_slots[0]]
        t = ts_obj.spec
        if ts_obj.is_array:
            if ts_obj.todo <= 0:
                return False
            if t.max_workers and ts_obj.workers >= t.max_workers:
                return False
            ts_obj.todo -= 1
            ts_obj.leased += 1
            ts_obj.workers += 1
            item_dur = ts_obj.norm_dur_s / float(t.items or 1)
            work_s = max(_MIN_WORK_S, item_dur * float(tier_speed.get(sl.tier, 1.0)))
            if ts_obj.todo <= 0 or (t.max_workers and ts_obj.workers >= t.max_workers):
                _remove_ready(tid)
        else:
            if ts_obj.workers > 0:
                return False
            ts_obj.workers = 1
            _remove_ready(tid)
            work_s = max(_MIN_WORK_S, ts_obj.rem_norm_frac * ts_obj.norm_dur_s * float(tier_speed.get(sl.tier, 1.0)))

        ts_obj.state = "running"
        if ts_obj.first_start_ts is None:
            ts_obj.first_start_ts = now
        for s_id in run_slots:
            if s_id not in ts_obj.slots_used:
                ts_obj.slots_used.append(s_id)
        ts_obj.attempt_seq += 1
        rid = f"{tid}~{ts_obj.attempt_seq}"
        run = _ActiveRun(
            run_id=rid,
            task_id=tid,
            slot_id=run_slots[0],
            host=sl.host,
            line=t.line,
            tier=sl.tier,
            is_gpu=(sl.index is not None),
            started_ts=now,
            base_work_s=work_s,
            rem_work_s=work_s,
            sm_true=ts_obj.sm_true,
            D=t.req,
            est_s=t.est_s,
            priority=t.priority,
            filler=t.filler,
            exclusive=t.exclusive,
            resumable=t.resumable,
            array=ts_obj.is_array,
            fairness_group=t.fairness_group,
            family=t.family,
            kind=t.kind,
            slots=run_slots,
        )
        active_runs[rid] = run
        for s_id in run_slots:
            slot_runs[s_id].append(run)
        task_runs[tid].append(run)
        return True

    def _finish_run(run: _ActiveRun) -> None:
        nonlocal desc_dirty, max_finish_ts
        tid = run.task_id
        ts_obj = tstates[tid]
        t = ts_obj.spec

        if ts_obj.is_array:
            ts_obj.leased = max(0, ts_obj.leased - 1)
            if not run.draining and ts_obj.todo > 0:
                # Worker picks up the next item immediately on the same slot.
                ts_obj.todo -= 1
                ts_obj.leased += 1
                item_dur = ts_obj.norm_dur_s / float(t.items or 1)
                work_s = max(_MIN_WORK_S, item_dur * float(tier_speed.get(run.tier, 1.0)))
                run.base_work_s = work_s
                run.rem_work_s = work_s
                if ts_obj.todo <= 0:
                    _remove_ready(tid)
                return
            # Worker exits.
            active_runs.pop(run.run_id, None)
            for s_id in run.slots:
                slot_runs[s_id].remove(run)
            task_runs[tid].remove(run)
            ts_obj.workers = max(0, ts_obj.workers - 1)
            if ts_obj.todo > 0:
                if not t.max_workers or ts_obj.workers < t.max_workers:
                    _add_ready(ts_obj, ts_obj.ready_ts or now)
                return
            if ts_obj.workers > 0:
                return
        else:
            active_runs.pop(run.run_id, None)
            for s_id in run.slots:
                slot_runs[s_id].remove(run)
            task_runs[tid].remove(run)
            ts_obj.workers = 0
            ts_obj.todo = 0
            ts_obj.rem_norm_frac = 0.0

        # Task completed!
        _remove_ready(tid)
        ts_obj.state = "done"
        ts_obj.finish_ts = now
        if now > max_finish_ts:
            max_finish_ts = now
        submitted_unfinished.discard(tid)
        if tid in active_children:
            del active_children[tid]
            desc_dirty = True
        for p in ts_obj.parents:
            pset = active_children.get(p)
            if pset is not None:
                pset.discard(tid)
                if not pset:
                    del active_children[p]
                desc_dirty = True

        # Causal fam_sm update: record measured gpu_busy upon completion (>=2 samples).
        if t.is_gpu and ts_obj.measured_gpu_busy is not None:
            fam_key = t.family or t.id
            samples = fam_sm_samples[fam_key]
            samples.append(ts_obj.measured_gpu_busy)
            if len(samples) >= 2:
                fam_sm_cache[fam_key] = round(sum(samples) / len(samples), 3)

        # Unblock dependent children whose parents are all complete.
        if children_of.get(tid):
            for cid in children_of[tid]:
                cts = tstates[cid]
                if cts.state == "waiting_deps":
                    if all(tstates[p].state == "done" for p in cts.parents):
                        _add_ready(cts, now)

    def _preempt_run(run_id: str, is_drain: bool) -> bool:
        nonlocal preemptions
        run = active_runs.get(run_id)
        if run is None:
            return False
        tid = run.task_id
        ts_obj = tstates[tid]

        if run.array and is_drain:
            if not run.draining:
                run.draining = True
                preemptions += 1
                ts_obj.preemptions += 1
                return True
            return False

        # Immediate preemption (kill or non-array drain).
        preemptions += 1
        ts_obj.preemptions += 1
        active_runs.pop(run_id, None)
        for s_id in run.slots:
            slot_runs[s_id].remove(run)
        task_runs[tid].remove(run)
        ts_obj.workers = max(0, ts_obj.workers - 1)
        if run.array:
            ts_obj.leased = max(0, ts_obj.leased - 1)
            ts_obj.todo += 1
        else:
            if ts_obj.spec.resumable and run.base_work_s > 0.0:
                ts_obj.rem_norm_frac = max(0.0, min(1.0, run.rem_work_s / run.base_work_s))
            else:
                ts_obj.rem_norm_frac = 1.0
        _add_ready(ts_obj, ts_obj.ready_ts or now)
        return True

    def _build_snapshot() -> Snapshot:
        nonlocal desc_cache, desc_dirty
        if desc_dirty:
            desc_cache = _compute_descendants(active_children)
            desc_dirty = False

        task_views = []
        for tid in sorted(ready_ids):
            stv = static_task_v.get(tid)
            if stv is not None:
                task_views.append(stv)
                continue
            ts_obj = tstates[tid]
            t = ts_obj.spec
            task_views.append(
                TaskV(
                    id=t.id,
                    line=t.line,
                    priority=t.priority,
                    req=t.req,
                    submit_ts=t.submit_ts,
                    filler=t.filler,
                    exclusive=t.exclusive,
                    resumable=t.resumable,
                    fairness_group=t.fairness_group,
                    pools=frozenset(t.pools) if t.pools is not None else None,
                    prefer=frozenset(t.prefer),
                    requires_cap=frozenset(t.requires_cap),
                    est_s=t.est_s,
                    array=ts_obj.is_array,
                    todo=ts_obj.todo,
                    leased=ts_obj.leased,
                    workers=ts_obj.workers,
                    max_workers=t.max_workers,
                    family=t.family,
                    kind=t.kind,
                    hosts=frozenset(t.hosts) if t.hosts is not None else None,
                )
            )

        run_views = []
        slot_util: dict[str, float] = {}
        for sid, runs in slot_runs.items():
            if not runs:
                continue
            sl = slots_by_id[sid]
            if sl.index is not None:
                u = min(1.0, sum(r.sm_true for r in runs))
                slot_util[sid] = round(u, 3)
        for r in active_runs.values():
            ckpt_ts = None
            if r.resumable:
                age = now - r.started_ts
                if age >= _CKPT_INTERVAL_S:
                    ckpt_ts = r.started_ts + math.floor(age / _CKPT_INTERVAL_S) * _CKPT_INTERVAL_S
            run_views.append(
                RunV(
                    id=r.run_id,
                    task=r.task_id,
                    slot=r.slot_id,
                    host=r.host,
                    line=r.line,
                    priority=r.priority,
                    D=r.D,
                    started_ts=r.started_ts,
                    est_s=r.est_s,
                    filler=r.filler,
                    exclusive=r.exclusive,
                    resumable=r.resumable,
                    ckpt_ts=ckpt_ts,
                    array=r.array,
                    draining=r.draining,
                    stopping=r.stopping,
                    fairness_group=r.fairness_group,
                    family=r.family,
                    est_known=True,
                    kind=r.kind,
                    slots=r.slots,
                )
            )

        return Snapshot(
            slots=slot_views,
            hosts=host_views,
            tasks=tuple(task_views),
            running=tuple(run_views),
            quotas=config.quotas,
            line_weights=config.line_weights,
            tier_speed=tier_speed,
            params=config.params,
            fam_sm=dict(fam_sm_cache),
            slot_util=slot_util,
            desc=desc_cache,
        )

    # ---------------------------------------------------------------- Main discrete-event loop
    last_round_ts = -math.inf
    pending_round_ts: float | None = None
    dirty = False

    while True:
        # 1. Process all arrivals up to `now` (and within horizon).
        while sub_idx < n_tasks:
            t = sorted_tasks[sub_idx]
            if t.submit_ts > now + _EPS or t.submit_ts > horizon_ts + _EPS:
                break
            sub_idx += 1
            tasks_submitted += 1
            ts_obj = tstates[t.id]
            submitted_unfinished.add(t.id)
            for p in ts_obj.parents:
                if p in submitted_unfinished:
                    active_children.setdefault(p, set()).add(t.id)
                    desc_dirty = True
            for cid in children_of.get(t.id, ()):
                if cid in submitted_unfinished:
                    active_children.setdefault(t.id, set()).add(cid)
                    desc_dirty = True
            if all(tstates[p].state == "done" for p in ts_obj.parents):
                _add_ready(ts_obj, t.submit_ts)
                dirty = True
            else:
                ts_obj.state = "waiting_deps"

        # 2. Process all attempt completions at `now`.
        finishing = [r for r in active_runs.values() if r.rem_work_s <= _EPS]
        if finishing:
            finishing.sort(key=lambda r: (r.task_id, r.run_id))
            for r in finishing:
                if r.run_id in active_runs:
                    _finish_run(r)
                    dirty = True

        # 3. Stop if we have reached the simulation horizon.
        if now >= horizon_ts - _EPS:
            break

        # 4. Schedule a solver round if state changed and ready tasks exist.
        if dirty:
            dirty = False
            if ready_ids:
                cand = _next_grid(now, t0, round_interval)
                if cand <= last_round_ts + _EPS:
                    cand = last_round_ts + (round_interval if round_interval > 0.0 else 1e-6)
                if pending_round_ts is None or cand < pending_round_ts:
                    pending_round_ts = cand

        # 5. Execute solver round if due at `now`.
        if pending_round_ts is not None and now >= pending_round_ts - _EPS:
            pending_round_ts = None
            if ready_ids:
                snap = _build_snapshot()
                st0 = time.perf_counter()
                decisions = solver.solve(snap, now)
                solver_round_ms.append((time.perf_counter() - st0) * 1000.0)
                last_round_ts = now
                decisions_count += len(decisions)

                preempted_any = False
                for d in decisions:
                    if d.kind == "run":
                        _start_run(d.task, d.slot, d.slots)
                    elif d.kind == "kill":
                        if _preempt_run(d.attempt, is_drain=False):
                            preempted_any = True
                    elif d.kind == "drain":
                        if _preempt_run(d.attempt, is_drain=True):
                            preempted_any = True
                    # Ignore stage / acquire / release decisions in the offline simulator.

                if preempted_any and ready_ids:
                    pending_round_ts = now + (round_interval if round_interval > 0.0 else 1e-6)
                elif ready_ids and active_runs:
                    unlock = _next_solver_unlock_ts()
                    if unlock is not None:
                        cand = _next_grid(unlock, t0, round_interval)
                        if cand <= now + _EPS:
                            cand = now + (round_interval if round_interval > 0.0 else 1e-6)
                        pending_round_ts = cand

        # 6. Jump virtual clock to next event (skipping idle stretches exactly).
        next_sub = (
            sorted_tasks[sub_idx].submit_ts
            if (sub_idx < n_tasks and sorted_tasks[sub_idx].submit_ts <= horizon_ts + _EPS)
            else math.inf
        )
        next_fin = _earliest_finish_ts() if active_runs else math.inf
        next_rnd = pending_round_ts if pending_round_ts is not None else math.inf
        next_event = min(next_sub, next_fin, next_rnd)

        if not math.isfinite(next_event):
            break

        target = min(next_event, horizon_ts)
        dt = target - now
        if dt > 0.0:
            _advance_time(dt)
            now = target
        elif target > now:
            now = target
        else:
            # Guard against zero-delta spin if a numerical boundary lands on `now`.
            if next_fin <= now + _EPS and active_runs:
                for r in list(active_runs.values()):
                    if r.rem_work_s <= 1e-6:
                        r.rem_work_s = 0.0
            else:
                break

    # Finalize per-task records and aggregate metrics.
    records: dict[str, TaskRecord] = {}
    for tid, ts_obj in tstates.items():
        if ts_obj.state == "unsubmitted":
            continue
        t = ts_obj.spec
        records[tid] = TaskRecord(
            task_id=tid,
            family=t.family,
            line=t.line,
            kind=t.kind,
            is_gpu=t.is_gpu,
            submit_ts=t.submit_ts,
            ready_ts=ts_obj.ready_ts,
            first_start_ts=ts_obj.first_start_ts,
            finish_ts=ts_obj.finish_ts,
            slots_used=tuple(ts_obj.slots_used),
            solo_work_s=round(ts_obj.solo_work_s, 4),
            wall_run_s=round(ts_obj.wall_run_s, 4),
            preemptions=ts_obj.preemptions,
        )

    end_ts = min(horizon_ts, max(now, max_finish_ts)) if math.isfinite(horizon_ts) else max(now, max_finish_ts)
    makespan_s = max(0.0, end_ts - t0)

    metrics = compute_metrics(
        task_records=list(records.values()),
        tasks_total=n_tasks,
        tasks_submitted=tasks_submitted,
        gpu_slots=len(gpu_slot_ids),
        cpu_slots=len(cpu_slot_ids),
        hosts=len(host_views),
        makespan_s=makespan_s,
        gpu_busy_s=gpu_busy_s,
        idle_while_waiting_s=idle_while_waiting_s,
        per_line_gpu_s=dict(per_line_gpu_s),
        preemptions=preemptions,
        solver_round_ms=solver_round_ms,
        sim_wall_s=time.perf_counter() - wall_t0,
    )
    return SimResult(
        metrics=metrics,
        tasks=records,
        fam_sm_final=dict(fam_sm_cache),
        decisions_count=decisions_count,
    )
