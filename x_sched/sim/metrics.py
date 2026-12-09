"""Simulation metrics aggregation and text/Markdown/JSON report formatters."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile `pct` in [0, 100] (returns 0.0 when empty)."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (pct / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] + frac * (xs[hi] - xs[lo]))


@dataclass(slots=True)
class TaskRecord:
    """Per-task execution summary produced by the simulator."""
    task_id: str
    family: str
    line: str
    kind: str
    is_gpu: bool
    submit_ts: float
    ready_ts: float
    first_start_ts: float | None = None
    finish_ts: float | None = None
    slots_used: tuple[str, ...] = ()
    solo_work_s: float = 0.0
    wall_run_s: float = 0.0
    preemptions: int = 0

    @property
    def queue_wait_s(self) -> float | None:
        if self.first_start_ts is None:
            return None
        return max(0.0, self.first_start_ts - self.ready_ts)

    @property
    def jct_s(self) -> float | None:
        if self.finish_ts is None:
            return None
        return max(0.0, self.finish_ts - self.submit_ts)

    @property
    def coloc_slowdown(self) -> float:
        if self.solo_work_s <= 0.0 or self.wall_run_s <= 0.0:
            return 1.0
        return max(1.0, self.wall_run_s / self.solo_work_s)


@dataclass(slots=True)
class SimMetrics:
    """Headline metrics from one simulation run."""
    tasks_total: int = 0
    tasks_submitted: int = 0
    tasks_completed: int = 0
    tasks_unfinished: int = 0
    gpu_tasks_completed: int = 0
    cpu_tasks_completed: int = 0
    preemptions: int = 0

    gpu_slots: int = 0
    cpu_slots: int = 0
    hosts: int = 0

    queue_wait_p50_s: float = 0.0
    queue_wait_p95_s: float = 0.0
    queue_wait_mean_s: float = 0.0

    jct_p50_s: float = 0.0
    jct_p95_s: float = 0.0
    jct_mean_s: float = 0.0

    makespan_s: float = 0.0
    makespan_h: float = 0.0

    gpu_busy_hours: float = 0.0
    gpu_utilization: float = 0.0
    idle_card_hours_while_waiting: float = 0.0

    mean_coloc_slowdown: float = 1.0
    weighted_coloc_slowdown: float = 1.0
    coloc_job_fraction: float = 0.0

    per_line_gpu_hours: dict[str, float] = field(default_factory=dict)
    per_line_gpu_share: dict[str, float] = field(default_factory=dict)

    solver_rounds: int = 0
    solver_time_per_round_ms: float = 0.0
    solver_p95_round_ms: float = 0.0
    solver_total_s: float = 0.0
    sim_wall_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    *,
    task_records: list[TaskRecord],
    tasks_total: int,
    tasks_submitted: int,
    gpu_slots: int,
    cpu_slots: int,
    hosts: int,
    makespan_s: float,
    gpu_busy_s: float,
    idle_while_waiting_s: float,
    per_line_gpu_s: dict[str, float],
    preemptions: int,
    solver_round_ms: list[float],
    sim_wall_s: float,
) -> SimMetrics:
    """Aggregate raw simulator counters and per-task records into `SimMetrics`."""
    completed = [r for r in task_records if r.finish_ts is not None]
    started = [r for r in task_records if r.first_start_ts is not None]
    gpu_done = [r for r in completed if r.is_gpu]
    cpu_done = [r for r in completed if not r.is_gpu]

    waits = [r.queue_wait_s for r in started if r.queue_wait_s is not None]
    jcts = [r.jct_s for r in completed if r.jct_s is not None]

    makespan_s = max(0.0, float(makespan_s))
    makespan_h = makespan_s / 3600.0
    gpu_busy_h = gpu_busy_s / 3600.0
    idle_wait_h = idle_while_waiting_s / 3600.0
    total_card_h = gpu_slots * makespan_h
    gpu_util = (gpu_busy_h / total_card_h) if total_card_h > 0.0 else 0.0

    if gpu_done:
        slowdowns = [r.coloc_slowdown for r in gpu_done]
        mean_sd = sum(slowdowns) / len(slowdowns)
        tot_solo = sum(r.solo_work_s for r in gpu_done)
        tot_wall = sum(r.wall_run_s for r in gpu_done)
        weighted_sd = max(1.0, tot_wall / tot_solo) if tot_solo > 0.0 else 1.0
        coloc_frac = sum(1 for s in slowdowns if s > 1.001) / len(slowdowns)
    else:
        mean_sd = 1.0
        weighted_sd = 1.0
        coloc_frac = 0.0

    line_hours = {k: round(v / 3600.0, 4) for k, v in sorted(per_line_gpu_s.items())}
    tot_line_s = sum(per_line_gpu_s.values())
    line_share = {
        k: round(v / tot_line_s, 4) if tot_line_s > 0.0 else 0.0
        for k, v in sorted(per_line_gpu_s.items())
    }

    rounds = len(solver_round_ms)
    solver_tot_s = sum(solver_round_ms) / 1000.0
    solver_mean_ms = (sum(solver_round_ms) / rounds) if rounds else 0.0
    solver_p95_ms = percentile(solver_round_ms, 95.0)

    return SimMetrics(
        tasks_total=tasks_total,
        tasks_submitted=tasks_submitted,
        tasks_completed=len(completed),
        tasks_unfinished=max(0, tasks_submitted - len(completed)),
        gpu_tasks_completed=len(gpu_done),
        cpu_tasks_completed=len(cpu_done),
        preemptions=preemptions,
        gpu_slots=gpu_slots,
        cpu_slots=cpu_slots,
        hosts=hosts,
        queue_wait_p50_s=round(percentile(waits, 50.0), 3),
        queue_wait_p95_s=round(percentile(waits, 95.0), 3),
        queue_wait_mean_s=round(sum(waits) / len(waits), 3) if waits else 0.0,
        jct_p50_s=round(percentile(jcts, 50.0), 3),
        jct_p95_s=round(percentile(jcts, 95.0), 3),
        jct_mean_s=round(sum(jcts) / len(jcts), 3) if jcts else 0.0,
        makespan_s=round(makespan_s, 3),
        makespan_h=round(makespan_h, 4),
        gpu_busy_hours=round(gpu_busy_h, 4),
        gpu_utilization=round(gpu_util, 4),
        idle_card_hours_while_waiting=round(idle_wait_h, 4),
        mean_coloc_slowdown=round(mean_sd, 4),
        weighted_coloc_slowdown=round(weighted_sd, 4),
        coloc_job_fraction=round(coloc_frac, 4),
        per_line_gpu_hours=line_hours,
        per_line_gpu_share=line_share,
        solver_rounds=rounds,
        solver_time_per_round_ms=round(solver_mean_ms, 4),
        solver_p95_round_ms=round(solver_p95_ms, 4),
        solver_total_s=round(solver_tot_s, 4),
        sim_wall_s=round(sim_wall_s, 4),
    )


_METRIC_ROWS = (
    ("Tasks completed", "tasks_completed", "int", ""),
    ("Tasks unfinished", "tasks_unfinished", "int", ""),
    ("Queue wait p50 (s)", "queue_wait_p50_s", "float1", "s"),
    ("Queue wait p95 (s)", "queue_wait_p95_s", "float1", "s"),
    ("JCT p50 (s)", "jct_p50_s", "float1", "s"),
    ("JCT p95 (s)", "jct_p95_s", "float1", "s"),
    ("Makespan (h)", "makespan_h", "float3", "h"),
    ("GPU busy (card-h)", "gpu_busy_hours", "float3", "h"),
    ("GPU utilization", "gpu_utilization", "pct", ""),
    ("Idle card-h while waiting", "idle_card_hours_while_waiting", "float3", "h"),
    ("Mean co-loc slowdown", "mean_coloc_slowdown", "float3", "x"),
    ("Preemptions", "preemptions", "int", ""),
    ("Solver rounds", "solver_rounds", "int", ""),
    ("Solver time/round (ms)", "solver_time_per_round_ms", "float3", "ms"),
    ("Sim wall time (s)", "sim_wall_s", "float3", "s"),
)


def _fmt_val(val: float | int, kind: str) -> str:
    if kind == "int":
        return f"{int(val)}"
    if kind == "pct":
        return f"{val * 100.0:.1f}%"
    if kind == "float1":
        return f"{val:.1f}"
    return f"{val:.3f}"


def _fmt_delta(base: float | int, cand: float | int, kind: str) -> str:
    diff = cand - base
    sign = "+" if diff > 0 else ""
    if kind == "int":
        abs_s = f"{sign}{int(diff)}"
    elif kind == "pct":
        abs_s = f"{sign}{diff * 100.0:.1f}pp"
    elif kind == "float1":
        abs_s = f"{sign}{diff:.1f}"
    else:
        abs_s = f"{sign}{diff:.3f}"
    if abs(base) > 1e-12:
        pct = (diff / abs(base)) * 100.0
        return f"{abs_s} ({pct:+.1f}%)"
    return abs_s


def format_text_report(
    base: SimMetrics,
    compare: SimMetrics | None = None,
    *,
    label_base: str = "Baseline",
    label_compare: str = "Compare",
) -> str:
    """Render a compact plain-text report (or side-by-side comparison table)."""
    lines: list[str] = []
    hdr = (
        f"x-sched simulator — {base.hosts} hosts, {base.gpu_slots} GPUs, "
        f"{base.cpu_slots} CPU slots, {base.tasks_submitted}/{base.tasks_total} tasks submitted"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    if compare is None:
        w = max(len(name) for name, *_ in _METRIC_ROWS) + 2
        for name, key, kind, _unit in _METRIC_ROWS:
            lines.append(f"{name:<{w}} {_fmt_val(getattr(base, key), kind):>12}")
        if base.per_line_gpu_hours:
            lines.append("")
            lines.append("Per-line GPU-hours share:")
            for ln, hrs in base.per_line_gpu_hours.items():
                sh = base.per_line_gpu_share.get(ln, 0.0) * 100.0
                lines.append(f"  {ln:<20} {hrs:>8.3f} h  ({sh:5.1f}%)")
        return "\n".join(lines)

    w = max(len(name) for name, *_ in _METRIC_ROWS) + 2
    col = 15
    lines.append(f"{'Metric':<{w}} {label_base:>{col}} {label_compare:>{col}}   {'Delta':<18}")
    lines.append(f"{'-' * w} {'-' * col} {'-' * col}   {'-' * 18}")
    for name, key, kind, _unit in _METRIC_ROWS:
        bv = getattr(base, key)
        cv = getattr(compare, key)
        lines.append(
            f"{name:<{w}} {_fmt_val(bv, kind):>{col}} {_fmt_val(cv, kind):>{col}}   {_fmt_delta(bv, cv, kind)}"
        )

    all_lines = sorted(set(base.per_line_gpu_hours) | set(compare.per_line_gpu_hours))
    if all_lines:
        lines.append("")
        lines.append(f"{'Line GPU share':<{w}} {label_base:>{col}} {label_compare:>{col}}   {'Delta':<18}")
        lines.append(f"{'-' * w} {'-' * col} {'-' * col}   {'-' * 18}")
        for ln in all_lines:
            bs = base.per_line_gpu_share.get(ln, 0.0)
            cs = compare.per_line_gpu_share.get(ln, 0.0)
            bh = base.per_line_gpu_hours.get(ln, 0.0)
            ch = compare.per_line_gpu_hours.get(ln, 0.0)
            lines.append(
                f"{ln:<{w}} {f'{bs*100:.1f}% ({bh:.2f}h)':>{col}} "
                f"{f'{cs*100:.1f}% ({ch:.2f}h)':>{col}}   {_fmt_delta(bs, cs, 'pct')}"
            )
    return "\n".join(lines)


def format_markdown_report(
    base: SimMetrics,
    compare: SimMetrics | None = None,
    *,
    label_base: str = "Baseline",
    label_compare: str = "Compare",
) -> str:
    """Render a Markdown report suitable for `--md report.md`."""
    out = [
        "# x-sched Simulation Report",
        "",
        f"- Cluster: **{base.hosts}** hosts, **{base.gpu_slots}** GPUs, **{base.cpu_slots}** CPU slots",
        f"- Workload: **{base.tasks_submitted}** / **{base.tasks_total}** tasks submitted",
        "",
    ]
    if compare is None:
        out.append("| Metric | Value |")
        out.append("|---|---:|")
        for name, key, kind, _ in _METRIC_ROWS:
            out.append(f"| {name} | {_fmt_val(getattr(base, key), kind)} |")
        if base.per_line_gpu_hours:
            out += ["", "## Per-line GPU Share", "", "| Line | GPU-hours | Share |", "|---|---:|---:|"]
            for ln, hrs in base.per_line_gpu_hours.items():
                sh = base.per_line_gpu_share.get(ln, 0.0) * 100.0
                out.append(f"| `{ln}` | {hrs:.3f} | {sh:.1f}% |")
        return "\n".join(out) + "\n"

    out.append(f"| Metric | {label_base} | {label_compare} | Delta |")
    out.append("|---|---:|---:|---:|")
    for name, key, kind, _ in _METRIC_ROWS:
        bv = getattr(base, key)
        cv = getattr(compare, key)
        out.append(f"| {name} | {_fmt_val(bv, kind)} | {_fmt_val(cv, kind)} | {_fmt_delta(bv, cv, kind)} |")

    all_lines = sorted(set(base.per_line_gpu_hours) | set(compare.per_line_gpu_hours))
    if all_lines:
        out += [
            "",
            "## Per-line GPU Share",
            "",
            f"| Line | {label_base} | {label_compare} | Delta |",
            "|---|---:|---:|---:|",
        ]
        for ln in all_lines:
            bs = base.per_line_gpu_share.get(ln, 0.0)
            cs = compare.per_line_gpu_share.get(ln, 0.0)
            bh = base.per_line_gpu_hours.get(ln, 0.0)
            ch = compare.per_line_gpu_hours.get(ln, 0.0)
            out.append(
                f"| `{ln}` | {bs*100:.1f}% ({bh:.2f}h) | {cs*100:.1f}% ({ch:.2f}h) | {_fmt_delta(bs, cs, 'pct')} |"
            )
    return "\n".join(out) + "\n"


def to_json_report(
    base: SimMetrics,
    compare: SimMetrics | None = None,
    *,
    params_base: dict | None = None,
    params_compare: dict | None = None,
) -> dict:
    """Build a JSON-serializable report dict (single run or baseline vs compare)."""
    if compare is None:
        return {
            "params": params_base or {},
            "metrics": base.to_dict(),
        }
    deltas = {}
    for _name, key, _kind, _ in _METRIC_ROWS:
        bv = getattr(base, key)
        cv = getattr(compare, key)
        if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
            deltas[key] = round(cv - bv, 4)
    return {
        "baseline": {"params": params_base or {}, "metrics": base.to_dict()},
        "compare": {"params": params_compare or {}, "metrics": compare.to_dict()},
        "deltas": deltas,
    }
