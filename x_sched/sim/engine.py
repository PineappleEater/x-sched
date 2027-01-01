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

        def numbers(key: str, kind: type) -> dict:
            try:
                return {str(name): kind(value) for name, value in dict(raw.pop(key, None) or {}).items()}
            except (TypeError, ValueError):
                raise ValueError(f'{key} needs a number for each name, such as {{"a": 2}}') from None

        tables = dict(tier_speed=numbers("tier_speed", float), line_weights=numbers("line_weights", float), quotas=numbers("quotas", int))
        given = next(value for value in (round_s, raw.pop("round_s", None), 2.0) if value is not None)
        try:
            seconds = float(given)
        except (TypeError, ValueError):
            seconds = -1.0
        if not 0 <= seconds < math.inf:
            raise ValueError(f"round_s has to be a number of seconds, and not {given!r}")
        return cls(round_s=seconds, until_hours=until_hours, params=raw, slowdown_fn=slowdown_fn, **tables)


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

    def at_worker_limit(self) -> bool:
        return bool(self.spec.max_workers) and self.workers >= self.spec.max_workers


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


def _resolve_config(config: SimConfig | None, params: dict | None, round_s: float | None, until_hours: float | None, slowdown_fn: SlowdownFn | None) -> SimConfig:
    """The configuration of a run: `config` with the keyword arguments of `simulate` on top of it."""
    if config is None:
        return SimConfig.from_params(params, round_s=round_s, until_hours=until_hours, slowdown_fn=slowdown_fn or proportional_slowdown)
    if params is None and round_s is None and until_hours is None and slowdown_fn is None:
        return config
    merged_params = {**config.params, **(params or {})}
    for key, value in (("tier_speed", config.tier_speed), ("line_weights", config.line_weights), ("quotas", config.quotas)):
        if value and key not in merged_params:
            merged_params[key] = dict(value)
    return SimConfig.from_params(
        merged_params,
        round_s=round_s if round_s is not None else config.round_s,
        until_hours=until_hours if until_hours is not None else config.until_hours,
        slowdown_fn=slowdown_fn or config.slowdown_fn,
    )


def _task_view(t: TraceTask, *, array: bool, todo: int, leased: int, workers: int) -> TaskV:
    """A task as the solver sees it."""
    return TaskV(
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
        array=array,
        todo=todo,
        leased=leased,
        workers=workers,
        max_workers=t.max_workers,
        family=t.family,
        kind=t.kind,
        hosts=frozenset(t.hosts) if t.hosts is not None else None,
    )


def _prepare_tasks(
    trace: Trace, submissions: list[TraceTask], tier_speed: dict[str, float], eff_params: dict,
) -> tuple[dict[str, _TaskState], dict[str, TaskV], dict[str, list[str]]]:
    """What the trace alone says: each task's start state, the views that never change (no arrays), and who waits for whom."""
    measured_dur, measured_gb = trace.extract_task_measurements()
    known_ids = {t.id for t in submissions}
    states: dict[str, _TaskState] = {}
    fixed_views: dict[str, TaskV] = {}
    children_of: dict[str, list[str]] = collections.defaultdict(list)
    for t in submissions:
        parents = tuple(p for p in t.after if p in known_ids and p != t.id)
        for p in parents:
            children_of[p].append(t.id)
        # Durations are stored as on a tier of speed 1.0.
        if t.id in measured_dur:
            raw_dur, meas_tier = measured_dur[t.id]
            ref_sp = float(tier_speed.get(meas_tier, 1.0)) if meas_tier else 1.0
            norm_dur = raw_dur / max(ref_sp, 1e-6)
        else:
            norm_dur = t.est_s
        gpu_busy = measured_gb.get(t.id)
        is_array = bool(t.items is not None and t.items > 1)
        states[t.id] = _TaskState(
            spec=t,
            parents=parents,
            norm_dur_s=max(_MIN_WORK_S, float(norm_dur)),
            sm_true=_true_sm(t, gpu_busy, eff_params),
            measured_gpu_busy=gpu_busy,
            is_array=is_array,
            todo=int(t.items) if is_array else 1,
        )
        if not is_array:
            fixed_views[t.id] = _task_view(t, array=False, todo=1, leased=0, workers=0)
    return states, fixed_views, children_of


def _run_view(r: _ActiveRun, now: float) -> RunV:
    """A run as the solver sees it; a resumable one has its last checkpoint at a multiple of `_CKPT_INTERVAL_S`."""
    ckpt_ts = None
    if r.resumable:
        age = now - r.started_ts
        if age >= _CKPT_INTERVAL_S:
            ckpt_ts = r.started_ts + math.floor(age / _CKPT_INTERVAL_S) * _CKPT_INTERVAL_S
    return RunV(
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
        fairness_group=r.fairness_group,
        family=r.family,
        est_known=True,
        kind=r.kind,
        slots=r.slots,
    )


def _task_record(state: _TaskState) -> TaskRecord:
    t = state.spec
    return TaskRecord(
        task_id=t.id,
        family=t.family,
        line=t.line,
        kind=t.kind,
        is_gpu=t.is_gpu,
        submit_ts=t.submit_ts,
        ready_ts=state.ready_ts,
        first_start_ts=state.first_start_ts,
        finish_ts=state.finish_ts,
        slots_used=tuple(state.slots_used),
        solo_work_s=round(state.solo_work_s, 4),
        wall_run_s=round(state.wall_run_s, 4),
        preemptions=state.preemptions,
    )


class _Simulation:
    """One run: the virtual clock, the tasks, what runs on which slot, and the counters for the metrics."""

    def __init__(self, trace: Trace, config: SimConfig):
        self.config = config
        self.eff_params = {**solver.DEFAULTS, **config.params}
        self.tier_speed = config.tier_speed
        self.round_s = max(0.0, float(config.round_s))
        self.retry_s = self.round_s if self.round_s > 0.0 else 1e-6      # least time between two rounds

        self.slot_views, self.host_views = trace.build_cluster_views()
        self.slots_by_id: dict[str, SlotV] = {s.id: s for s in self.slot_views}
        self.gpu_slot_count = sum(1 for s in self.slot_views if s.index is not None)
        self.up_gpu_slot_ids = tuple(s.id for s in self.slot_views if s.index is not None and s.state == "up")
        self.drive_hosts: set[str] = {n for n, h in self.host_views.items() if h.pool in solver.DRIVE}

        self.submissions = sorted(trace.tasks, key=lambda t: (t.submit_ts, t.id))
        self.tasks, self.fixed_views, self.children_of = _prepare_tasks(trace, self.submissions, self.tier_speed, self.eff_params)
        self.t0 = self.submissions[0].submit_ts if self.submissions else 0.0
        self.horizon_ts = (self.t0 + config.until_hours * 3600.0) if config.until_hours is not None and self.submissions else math.inf

        self.now = self.t0
        self.submitted = 0                      # how many of `submissions` have arrived
        self.unfinished: set[str] = set()       # submitted and not done
        self.ready_ids: set[str] = set()
        self.ready_gpu_count = 0
        self.active_runs: dict[str, _ActiveRun] = {}
        self.slot_runs: dict[str, list[_ActiveRun]] = {s.id: [] for s in self.slot_views}

        # Causal family SM telemetry (>=2 completions).
        self.fam_sm_samples: dict[str, list[float]] = collections.defaultdict(list)
        self.fam_sm: dict[str, float] = {}

        # Active unfinished DAG edges (parent -> set of submitted unfinished children).
        self.active_children: dict[str, set[str]] = {}
        self.desc_cache: dict[str, int] = {}
        self.desc_dirty = False

        self.state_changed = False              # an arrival or the end of a run, not yet seen by a solver round
        self.last_round_ts = -math.inf
        self.pending_round_ts: float | None = None

        # Counters for metrics.
        self.gpu_busy_s = 0.0
        self.idle_while_waiting_s = 0.0
        self.per_line_gpu_s: dict[str, float] = collections.defaultdict(float)
        self.preemptions = 0
        self.decisions_count = 0
        self.solver_round_ms: list[float] = []
        self.max_finish_ts = self.t0

    # ---------------------------------------------------------------- jobs arrive

    def take_arrivals(self) -> None:
        """Submit every task whose time has come, up to the horizon."""
        while self.submitted < len(self.submissions):
            t = self.submissions[self.submitted]
            if t.submit_ts > self.now + _EPS or t.submit_ts > self.horizon_ts + _EPS:
                break
            self.submitted += 1
            self._submit(t)

    def _submit(self, t: TraceTask) -> None:
        state = self.tasks[t.id]
        self.unfinished.add(t.id)
        for p in state.parents:
            if p in self.unfinished:
                self.active_children.setdefault(p, set()).add(t.id)
                self.desc_dirty = True
        for cid in self.children_of.get(t.id, ()):
            if cid in self.unfinished:
                self.active_children.setdefault(t.id, set()).add(cid)
                self.desc_dirty = True
        if self._parents_done(state):
            self._add_ready(state, t.submit_ts)
            self.state_changed = True
        else:
            state.state = "waiting_deps"

    def _parents_done(self, state: _TaskState) -> bool:
        return all(self.tasks[p].state == "done" for p in state.parents)

    def _add_ready(self, state: _TaskState, ready_at: float) -> None:
        if state.spec.id not in self.ready_ids:
            state.state = "ready"
            state.ready_ts = ready_at
            self.ready_ids.add(state.spec.id)
            if state.spec.is_gpu:
                self.ready_gpu_count += 1

    def _remove_ready(self, tid: str) -> None:
        if tid in self.ready_ids:
            self.ready_ids.remove(tid)
            if self.tasks[tid].spec.is_gpu:
                self.ready_gpu_count -= 1

    # ---------------------------------------------------------------- runs end

    def finish_runs(self) -> None:
        """End every run that has no work left."""
        finishing = [r for r in self.active_runs.values() if r.rem_work_s <= _EPS]
        if finishing:
            finishing.sort(key=lambda r: (r.task_id, r.run_id))
            for r in finishing:
                self._finish(r)
                self.state_changed = True

    def _finish(self, run: _ActiveRun) -> None:
        """An array worker takes its next item or leaves; any other task is complete."""
        state = self.tasks[run.task_id]
        if state.is_array:
            state.leased = max(0, state.leased - 1)
            if not run.draining and state.todo > 0:
                # Worker picks up the next item immediately on the same slot.
                run.base_work_s = run.rem_work_s = self._lease_item(state, run.tier)
                if state.todo <= 0:
                    self._remove_ready(run.task_id)
                return
            self._release(run)
            state.workers = max(0, state.workers - 1)
            if state.todo > 0:
                self._add_ready(state, state.ready_ts or self.now)
                return
            if state.workers > 0:
                return
        else:
            self._release(run)
            state.workers = 0
            state.todo = 0
            state.rem_norm_frac = 0.0
        self._complete(state)

    def _release(self, run: _ActiveRun) -> None:
        """Take the run off its slots."""
        self.active_runs.pop(run.run_id, None)
        for sid in run.slots:
            self.slot_runs[sid].remove(run)

    def _complete(self, state: _TaskState) -> None:
        """Mark the task done and make ready the children that waited only for it."""
        tid = state.spec.id
        self._remove_ready(tid)
        state.state = "done"
        state.finish_ts = self.now
        if self.now > self.max_finish_ts:
            self.max_finish_ts = self.now
        self.unfinished.discard(tid)
        self._drop_edges(state)
        self._record_family_sm(state)
        for cid in self.children_of.get(tid, ()):
            child = self.tasks[cid]
            if child.state == "waiting_deps" and self._parents_done(child):
                self._add_ready(child, self.now)

    def _drop_edges(self, state: _TaskState) -> None:
        """Take a finished task out of the dependency edges that `desc` is counted from."""
        tid = state.spec.id
        if tid in self.active_children:
            del self.active_children[tid]
            self.desc_dirty = True
        for p in state.parents:
            children = self.active_children.get(p)
            if children is not None:
                children.discard(tid)
                if not children:
                    del self.active_children[p]
                self.desc_dirty = True

    def _record_family_sm(self, state: _TaskState) -> None:
        """Causal `fam_sm`: the mean measured gpu_busy of a family, known once two of its GPU tasks are done."""
        t = state.spec
        if t.is_gpu and state.measured_gpu_busy is not None:
            family = t.family or t.id
            samples = self.fam_sm_samples[family]
            samples.append(state.measured_gpu_busy)
            if len(samples) >= 2:
                self.fam_sm[family] = round(sum(samples) / len(samples), 3)

    # ---------------------------------------------------------------- a round of the solver

    def plan_round(self) -> None:
        """After a change, book a round on the `round_s` grid, later than the last one."""
        if not self.state_changed:
            return
        self.state_changed = False
        if self.ready_ids:
            cand = _next_grid(self.now, self.t0, self.round_s)
            if cand <= self.last_round_ts + _EPS:
                cand = self.last_round_ts + self.retry_s
            if self.pending_round_ts is None or cand < self.pending_round_ts:
                self.pending_round_ts = cand

    def run_due_round(self) -> None:
        """If a round is due, ask the solver, apply its decisions and book the round that should follow."""
        if self.pending_round_ts is None or not self.now >= self.pending_round_ts - _EPS:
            return
        self.pending_round_ts = None
        if not self.ready_ids:
            return
        snap = self._snapshot()
        started = time.perf_counter()
        decisions = solver.solve(snap, self.now)
        self.solver_round_ms.append((time.perf_counter() - started) * 1000.0)
        self.last_round_ts = self.now
        self.decisions_count += len(decisions)

        if self._apply(decisions) and self.ready_ids:
            self.pending_round_ts = self.now + self.retry_s
        elif self.ready_ids and self.active_runs:
            unlock = self._next_unlock_ts()
            if unlock is not None:
                cand = _next_grid(unlock, self.t0, self.round_s)
                if cand <= self.now + _EPS:
                    cand = self.now + self.retry_s
                self.pending_round_ts = cand

    def _snapshot(self) -> Snapshot:
        """What the solver is shown at this moment."""
        if self.desc_dirty:
            self.desc_cache = _compute_descendants(self.active_children)
            self.desc_dirty = False

        task_views = []
        for tid in sorted(self.ready_ids):
            view = self.fixed_views.get(tid)
            if view is None:
                state = self.tasks[tid]
                view = _task_view(state.spec, array=state.is_array, todo=state.todo, leased=state.leased, workers=state.workers)
            task_views.append(view)

        slot_util: dict[str, float] = {}
        for sid, runs in self.slot_runs.items():
            if runs and self.slots_by_id[sid].index is not None:
                slot_util[sid] = round(min(1.0, sum(r.sm_true for r in runs)), 3)

        return Snapshot(
            slots=self.slot_views,
            hosts=self.host_views,
            tasks=tuple(task_views),
            running=tuple([_run_view(r, self.now) for r in self.active_runs.values()]),
            quotas=self.config.quotas,
            line_weights=self.config.line_weights,
            tier_speed=self.tier_speed,
            params=self.config.params,
            fam_sm=dict(self.fam_sm),
            slot_util=slot_util,
            desc=self.desc_cache,
        )

    def _apply(self, decisions: list) -> bool:
        """Carry out the decisions; True if a run was preempted."""
        preempted = False
        for d in decisions:
            if d.kind == "run":
                self._start(d.task, d.slot, d.slots)
            elif d.kind in ("kill", "drain"):
                if self._preempt(d.attempt, is_drain=d.kind == "drain"):
                    preempted = True
            # Ignore stage / acquire / release decisions in the offline simulator.
        return preempted

    def _start(self, tid: str, sid: str, sids: tuple[str, ...]) -> None:
        """Start a run on `sid`, or on all of `sids` for a job with several GPUs, unless the task or the slots do not allow it."""
        state = self.tasks[tid]
        run_slots = tuple(sids) if sids else (sid,)
        if any(x not in self.slots_by_id for x in run_slots) or state.state == "done":
            return
        slot = self.slots_by_id[run_slots[0]]
        work_s = self._take_work(state, slot.tier)
        if work_s is None:
            return

        state.state = "running"
        if state.first_start_ts is None:
            state.first_start_ts = self.now
        for s_id in run_slots:
            if s_id not in state.slots_used:
                state.slots_used.append(s_id)
        state.attempt_seq += 1
        t = state.spec
        run = _ActiveRun(
            run_id=f"{tid}~{state.attempt_seq}",
            task_id=tid,
            slot_id=run_slots[0],
            host=slot.host,
            line=t.line,
            tier=slot.tier,
            is_gpu=(slot.index is not None),
            started_ts=self.now,
            base_work_s=work_s,
            rem_work_s=work_s,
            sm_true=state.sm_true,
            D=t.req,
            est_s=t.est_s,
            priority=t.priority,
            filler=t.filler,
            exclusive=t.exclusive,
            resumable=t.resumable,
            array=state.is_array,
            fairness_group=t.fairness_group,
            family=t.family,
            kind=t.kind,
            slots=run_slots,
        )
        self.active_runs[run.run_id] = run
        for s_id in run_slots:
            self.slot_runs[s_id].append(run)

    def _take_work(self, state: _TaskState, tier: str) -> float | None:
        """Book one item of an array, or what is left of another task: its seconds on `tier`, or None if it may not start."""
        tid = state.spec.id
        if state.is_array:
            if state.todo <= 0 or state.at_worker_limit():
                return None
            work_s = self._lease_item(state, tier)
            state.workers += 1
            if state.todo <= 0 or state.at_worker_limit():
                self._remove_ready(tid)
            return work_s
        if state.workers > 0:
            return None
        state.workers = 1
        self._remove_ready(tid)
        return max(_MIN_WORK_S, state.rem_norm_frac * state.norm_dur_s * float(self.tier_speed.get(tier, 1.0)))

    def _lease_item(self, state: _TaskState, tier: str) -> float:
        """Take the next item of an array and return its seconds on `tier`."""
        state.todo -= 1
        state.leased += 1
        item_s = state.norm_dur_s / float(state.spec.items)
        return max(_MIN_WORK_S, item_s * float(self.tier_speed.get(tier, 1.0)))

    def _preempt(self, run_id: str, is_drain: bool) -> bool:
        """Kill or drain a run; False if it is gone or already draining."""
        run = self.active_runs.get(run_id)
        if run is None:
            return False
        drains_later = run.array and is_drain      # an array worker leaves when its item ends
        if drains_later and run.draining:
            return False
        state = self.tasks[run.task_id]
        self.preemptions += 1
        state.preemptions += 1
        if drains_later:
            run.draining = True
            return True

        # Immediate preemption (kill or non-array drain).
        self._release(run)
        state.workers = max(0, state.workers - 1)
        if run.array:
            state.leased = max(0, state.leased - 1)
            state.todo += 1
        elif state.spec.resumable:
            state.rem_norm_frac = max(0.0, min(1.0, run.rem_work_s / run.base_work_s))
        else:
            state.rem_norm_frac = 1.0
        self._add_ready(state, state.ready_ts or self.now)
        return True

    def _next_unlock_ts(self) -> float | None:
        """Earliest future timer inside `solver.solve()` that could unlock a blocked ready task."""
        settle_s = float(self.eff_params["stack_util_settle_s"])
        probe_s = float(self.eff_params["stack_probe_s"])
        res_s = float(self.eff_params["reserve_after_s"])
        h200_gib = float(self.eff_params["h200_only_gib"])
        h200_res_s = float(self.eff_params["h200_reserve_after_s"])

        timers: list[float] = []
        for r in self.active_runs.values():
            if r.is_gpu:
                timers += (r.started_ts + settle_s, r.started_ts + probe_s)
                if r.host in self.drive_hosts:
                    timers.append(r.started_ts + solver_plugins.COLAB_STABLE_S)
        for tid in self.ready_ids:
            t = self.tasks[tid].spec
            if t.is_gpu and not t.filler:
                timers.append(t.submit_ts + (h200_res_s if t.req.vram > h200_gib else res_s))

        best = min((ts for ts in timers if ts > self.now + _EPS), default=math.inf)
        return best if best < math.inf else None

    # ---------------------------------------------------------------- time passes until the next event

    def advance_clock(self) -> bool:
        """Jump to the next arrival, end of a run or solver round, not past the horizon; False if nothing is left to happen."""
        next_sub = math.inf
        if self.submitted < len(self.submissions) and self.submissions[self.submitted].submit_ts <= self.horizon_ts + _EPS:
            next_sub = self.submissions[self.submitted].submit_ts
        next_fin = self._earliest_finish_ts() if self.active_runs else math.inf
        next_rnd = self.pending_round_ts if self.pending_round_ts is not None else math.inf
        next_event = min(next_sub, next_fin, next_rnd)

        if not math.isfinite(next_event):
            return False

        target = min(next_event, self.horizon_ts)
        dt = target - self.now
        if dt > 0.0:
            self._pass_time(dt)
            self.now = target
        elif next_fin <= self.now + _EPS and self.active_runs:
            # Guard against zero-delta spin if a numerical boundary lands on `now`.
            for r in self.active_runs.values():
                if r.rem_work_s <= 1e-6:
                    r.rem_work_s = 0.0
        else:
            return False
        return True

    def _slowdown(self, sid: str) -> float:
        """Factor (>= 1) by which the runs that share this GPU slot slow each other down."""
        runs = self.slot_runs[sid]
        if len(runs) <= 1:
            return 1.0
        val = float(self.config.slowdown_fn([r.sm_true for r in runs]))
        return val if val >= 1.0 else 1.0

    def _earliest_finish_ts(self) -> float:
        """When the first run ends if nothing else happens."""
        slot_sd: dict[str, float] = {}
        for sid, runs in self.slot_runs.items():
            if runs and self.slots_by_id[sid].index is not None:
                slot_sd[sid] = self._slowdown(sid)
        best = math.inf
        for r in self.active_runs.values():
            sd = max([slot_sd.get(sid, 1.0) for sid in r.slots]) if r.is_gpu else 1.0
            fin = self.now + max(0.0, r.rem_work_s) * sd
            if fin < best:
                best = fin
        return best

    def _pass_time(self, dt: float) -> None:
        """Count `dt` seconds of card time and move each run forward at the speed of its slowest card."""
        slot_sd = self._count_card_time(dt)
        for r in self.active_runs.values():
            if r.is_gpu:
                prog = dt / max([slot_sd.get(sid, self._slowdown(sid)) for sid in r.slots])
            else:
                prog = dt
            r.rem_work_s -= prog
            state = self.tasks[r.task_id]
            state.solo_work_s += prog
            state.wall_run_s += dt

    def _count_card_time(self, dt: float) -> dict[str, float]:
        """Add `dt` to the busy and idle-while-waiting counters; return the slowdown of each busy card that is up."""
        waiting_gpu = self.ready_gpu_count > 0
        slot_sd: dict[str, float] = {}
        for sid in self.up_gpu_slot_ids:
            runs = self.slot_runs[sid]
            if not runs:
                if waiting_gpu:
                    self.idle_while_waiting_s += dt
                continue
            self.gpu_busy_s += dt
            slot_sd[sid] = self._slowdown(sid)
            share_dt = dt / len(runs)
            for r in runs:
                self.per_line_gpu_s[r.line] += share_dt
        return slot_sd

    # ---------------------------------------------------------------- the outcome

    def result(self, wall_t0: float) -> SimResult:
        """Records of the submitted tasks and the metrics over the simulated time."""
        records = {tid: _task_record(state) for tid, state in self.tasks.items() if state.state != "unsubmitted"}
        end_ts = max(self.now, self.max_finish_ts)
        if math.isfinite(self.horizon_ts):
            end_ts = min(self.horizon_ts, end_ts)

        metrics = compute_metrics(
            task_records=list(records.values()),
            tasks_total=len(self.submissions),
            tasks_submitted=self.submitted,
            gpu_slots=self.gpu_slot_count,
            cpu_slots=len(self.slot_views) - self.gpu_slot_count,
            hosts=len(self.host_views),
            makespan_s=max(0.0, end_ts - self.t0),
            gpu_busy_s=self.gpu_busy_s,
            idle_while_waiting_s=self.idle_while_waiting_s,
            per_line_gpu_s=dict(self.per_line_gpu_s),
            preemptions=self.preemptions,
            solver_round_ms=self.solver_round_ms,
            sim_wall_s=time.perf_counter() - wall_t0,
        )
        return SimResult(metrics=metrics, tasks=records, fam_sm_final=dict(self.fam_sm), decisions_count=self.decisions_count)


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
    sim = _Simulation(trace, _resolve_config(config, params, round_s, until_hours, slowdown_fn))
    while True:
        sim.take_arrivals()
        sim.finish_runs()
        if sim.now >= sim.horizon_ts - _EPS:
            break
        sim.plan_round()
        sim.run_due_round()
        if not sim.advance_clock():
            break
    return sim.result(wall_t0)
