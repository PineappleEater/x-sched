#!/usr/bin/env python3
"""How well the GPUs were used in the last days: `x-sched audit`.

It reads the Hub's database and its archive, and writes a report (`YYYY-MM-DD.md` and `.json`) and a line in `trend.tsv`. They tell how many GPU
hours each line of work and each family of jobs had, how many of them were wasted, and which families are worth speeding up first.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import sqlite3
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Any
from urllib.parse import quote

from ..cluster import cluster_json
from ..kernel.runstats import lost_category
from ..kernel.schema import ALIVE
from .audit_report import markdown
from .directives import fam_root

TARGET = 0.70                            # a family should use this part of its GPU hours
UNMEASURED = 0.50                        # how busy a GPU counts if its load is not known


@dataclass
class Run:
    """One attempt, with what the report needs from it and from its job."""
    family: str
    line: str
    kind: str
    card: str
    host: str
    state: str
    reason: str
    begin: float
    hours: float                         # in the days of the report
    lasted_h: float                      # in all
    on_gpu: bool
    gpus: int
    gpu_gib: float                       # asked for, on each GPU
    cpu: float                           # cores that it asked for
    wasted: bool                         # nothing is left of what it computed
    receipt: dict[str, Any]

    @property
    def gpu_h(self) -> float:
        return self.hours * self.gpus if self.on_gpu else 0.0

    @property
    def effective_h(self) -> float:
        """Its GPU hours times how busy the GPU was. The report has those of jobs that made room for others on a line of its own."""
        busy = self.busy if self.busy is not None else UNMEASURED
        return 0.0 if self.wasted or self.state == "preempted" else self.gpu_h * min(1.0, max(0.0, busy))

    @property
    def busy(self) -> float | None:
        return self.measured("gpu_busy_ratio", "card_util_avg")

    def measured(self, *names: str) -> float | None:
        """The first of these numbers that its receipt has."""
        return next((float(self.receipt[name]) for name in names if isinstance(self.receipt.get(name), (int, float))), None)


def _read(db_path: str, since: float) -> tuple[dict[str, dict], dict[str, dict], int]:
    """The jobs and the attempts by their id, and how many of the attempts come from the archive. The Hub moves jobs there a day after their end."""
    if not os.path.isfile(db_path):
        raise SystemExit(f"There is no database of the Hub at {db_path}. Run x-sched audit on the machine where the Hub runs, or name the file with --db.")
    jobs, attempts = {}, {}
    with contextlib.closing(sqlite3.connect(f"file:{quote(db_path)}?mode=ro", uri=True)) as con:
        for table, records in (("tasks", jobs), ("attempts", attempts)):
            records.update((name, json.loads(doc)) for name, doc in con.execute(f"SELECT id, doc FROM {table}"))
    recent = len(attempts)
    first = time.strftime("archive-%Y-%m-%d", time.gmtime(since - 86400))
    for path in sorted(Path(db_path).parent.glob("archive/archive-*.jsonl")):
        if path.name >= first:
            with path.open(encoding="utf-8", errors="replace") as lines:
                for line in lines:
                    with contextlib.suppress(ValueError):                    # a line that was not written to its end
                        row = json.loads(line)
                        if row["kind"] in ("task", "attempt"):
                            (jobs if row["kind"] == "task" else attempts).setdefault(row["id"], row)
    return jobs, attempts, len(attempts) - recent


def _runs(jobs: dict[str, dict], attempts: dict[str, dict], since: float, now: float) -> Iterator[Run]:
    """What ran after `since`. If a run began earlier, the time before it does not count."""
    for attempt in attempts.values():
        begin, end = attempt.get("started_ts") or attempt.get("dispatched_ts") or 0, attempt.get("finished_ts") or now
        if not begin or end < since:
            continue
        job, lasted_s, begin = jobs.get(attempt["task"]) or {}, end - begin, max(begin, since)
        header, asked, slot = job.get("hdr") or {}, job.get("req") or {}, attempt.get("slot") or ""
        state, reason = attempt.get("state") or "", str(attempt.get("reason") or "")
        goes_on = job.get("resumable") and not any(words in reason.lower() for words in ("cancelled", "not booked", "acquire failed"))
        yield Run(family=fam_root(attempt["task"]), line=job.get("line") or "unknown", kind=header.get("kind") or "", card=header.get("card") or "",
                  host=attempt.get("host") or "unknown", state=state, reason=reason, begin=begin, hours=max(0.0, end - begin) / 3600, lasted_h=max(0.0, lasted_s) / 3600,
                  on_gpu=bool(asked.get("vram")) or bool(slot) and not slot.endswith("/cpu"), gpus=len(attempt.get("slots") or ()) or 1,
                  gpu_gib=float(asked.get("vram") or 0), cpu=float(asked.get("cpu") or 0),
                  wasted=state in ("failed", "lost") or state == "preempted" and not goes_on, receipt=attempt.get("receipt") or {})


def _groups(runs: Iterable[Run], key: Callable[[Run], str]) -> dict[str, list[Run]]:
    groups: dict[str, list[Run]] = {}
    for run in runs:
        groups.setdefault(key(run), []).append(run)
    return groups


def _median(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(statistics.median(known), 3) if known else None


def _pct(part: float, whole: float) -> float:
    return round(100 * part / max(whole, 1e-9), 1)


def _first(values: Iterable[str]) -> str:
    return next(filter(None, values), "")


def _gpu_row(family: str, runs: list[Run], total_h: float) -> dict[str, Any]:
    gpu_h, wasted = fsum(run.gpu_h for run in runs), fsum(run.gpu_h for run in runs if run.wasted)
    busy = _median(run.busy for run in runs)
    effective = (gpu_h - wasted) * min(1.0, max(0.0, UNMEASURED if busy is None else busy))
    states = collections.Counter(run.state for run in runs)
    row = {
        "family": family,
        "line": _first(run.line for run in runs),
        "kind": _first(run.kind for run in runs) or "?",
        "card": _first(run.card for run in runs),
        "n": len(runs),
        "ok": states["done"],
        "fail": states["failed"] + states["lost"],
        "preempted": states["preempted"],
        "running": sum(states[state] for state in ALIVE),
        "gpu_h": round(gpu_h, 2),
        "pct": _pct(gpu_h, total_h),
        "wasted_gpu_h": round(wasted, 2),
        "waste_pct": _pct(wasted, gpu_h),
        "eff_gpu_h": round(effective, 2),
        "eff_pct": _pct(effective, gpu_h),
        "recoverable_gpu_h": round(max(0.0, gpu_h * TARGET - effective), 2),
        "busy_med": busy,
        "busy_n": sum(run.busy is not None for run in runs),
        "cores_med": _median(run.measured("cpu_cores_avg") for run in runs),
        "granted_med": _median(run.measured("cpu_granted") for run in runs),
        "vram_pk_med": _median(run.measured("vram_peak_gib") for run in runs),
        "vram_req_med": _median(run.gpu_gib or None for run in runs),
        "dur_med_m": _median(run.lasted_h * 60 for run in runs),
        "cuda_procs_max": max(int(run.measured("cuda_procs_peak", "cuda_procs") or 0) for run in runs),
        "hosts": dict(collections.Counter(run.host for run in runs).most_common(3)),
    }
    return {**row, "tags": _tags(row)}


def _tags(row: dict[str, Any]) -> list[str]:
    """What probably keeps a family from using its GPUs better. The report explains the tags."""
    busy, cores, peak, asked = row["busy_med"], row["cores_med"], row["vram_pk_med"], row["vram_req_med"]
    waits = busy is not None and busy < 0.30 and cores is not None
    found = {
        "E1_EVAL_DECODE_BOUND": waits and cores >= 6 and row["kind"] == "eval",
        "E1_CPU_BOUND_GPU": waits and cores >= 6 and row["kind"] != "eval",
        "E2_SINGLE_CORE_STARVED": waits and cores < 2,
        "E3_FAILURE_WASTE": row["wasted_gpu_h"] >= max(1.0, 0.25 * row["gpu_h"]),
        "E4_VRAM_OVERBOOK": peak is not None and asked is not None and asked >= max(1.4 * max(peak, 1.0), peak + 8),
        "E5_CUDA_CTX_BLOAT": row["cuda_procs_max"] > 4,
    }
    found["E6_PSEUDO_BUSY_CHECK"] = not any(found.values()) and row["gpu_h"] >= 10 and (busy is None or busy >= 0.70)
    return [tag for tag, applies in found.items() if applies]


def _cpu_row(family: str, runs: list[Run]) -> dict[str, Any]:
    return {
        "family": family,
        "line": _first(run.line for run in runs),
        "card": _first(run.card for run in runs),
        "n": len(runs),
        "core_h": round(fsum(run.hours * (run.measured("cpu_cores_avg") or run.cpu or 1) for run in runs), 1),
        "wall_h": round(fsum(run.hours for run in runs), 2),
        "cores_med": _median(run.measured("cpu_cores_avg") for run in runs),
        "granted_med": _median(run.measured("cpu_granted") for run in runs),
    }


def _line_row(line: str, runs: list[Run]) -> dict[str, Any]:
    gpu_h, wasted, effective = fsum(run.gpu_h for run in runs), fsum(run.gpu_h for run in runs if run.wasted), fsum(run.effective_h for run in runs)
    return {
        "line": line,
        "gpu_h": round(gpu_h, 2),
        "wasted_gpu_h": round(wasted, 2),
        "waste_pct": _pct(wasted, gpu_h),
        "eff_gpu_h": round(effective, 2),
        "eff_pct": _pct(effective, gpu_h),
        "cpu_wall_h": round(fsum(run.hours for run in runs if not run.on_gpu), 2),
    }


def _node_row(host: str, runs: list[Run]) -> dict[str, Any]:
    """`not_ready` counts the runs for which files, the code or the environment were missing on the node. Rates are for the runs that have ended."""
    states = collections.Counter(run.state for run in runs)
    lost_by = collections.Counter(lost_category(run.reason) for run in runs if run.state == "lost")
    ended, not_ready = len(runs) - sum(states[state] for state in ALIVE), lost_by["needs_files"] + lost_by["code_snapshot"] + lost_by["env_missing"]
    return {
        "host": host,
        "attempts": len(runs),
        "ended": ended,
        "done": states["done"],
        "failed": states["failed"],
        "lost": states["lost"],
        "preempted": states["preempted"],
        "lost_by": {why: n for why, n in lost_by.items() if n},
        "not_ready": not_ready,
        "not_ready_rate": round(not_ready / max(ended, 1), 4),
        "disconnect": lost_by["disconnect"],
        "disconnect_rate": round(lost_by["disconnect"] / max(ended, 1), 4),
    }


def _health(runs: list[Run]) -> dict[str, Any]:
    """How many runs of the whole cluster were lost and why, whether jobs use the cores that they ask for, and how many were very short."""
    nodes, on_gpu = _node_row("", runs), [run for run in runs if run.on_gpu]
    done = [run for run in on_gpu if run.state == "done"]
    cores = [(run.measured("cpu_cores_avg"), run.measured("cpu_granted") or run.cpu) for run in on_gpu]
    return {
        "lost_attempts": nodes["lost"],
        "lost_pct": _pct(nodes["lost"], len(runs)),
        "lost_not_ready": nodes["not_ready"],
        "not_ready_rate": nodes["not_ready_rate"],
        "lost_disconnect": nodes["disconnect"],
        "disconnect_rate": nodes["disconnect_rate"],
        "cpu_used_over_grant_med": _median(used / granted for used, granted in cores if used is not None and granted > 0),
        "done_short_under_3m_pct": _pct(sum(run.lasted_h < 0.05 for run in done), len(done)),
    }


def audit_db(db_path: str, *, days: float = 7.0, now: float | None = None) -> dict[str, Any]:
    """The report as a dictionary. audit_report.markdown() makes a text of it."""
    now = now or time.time()
    since, db_path = now - days * 86400, os.path.abspath(os.path.expanduser(db_path))
    jobs, attempts, archived = _read(db_path, since)
    runs = list(_runs(jobs, attempts, since, now))
    on_gpu, on_cpu = [run for run in runs if run.on_gpu], [run for run in runs if not run.on_gpu]
    gpu_h, total = fsum(run.gpu_h for run in runs), _line_row("", runs)

    most = lambda rows, column: sorted(rows, key=lambda row: -row[column])
    families = most((_gpu_row(family, its, gpu_h) for family, its in _groups(on_gpu, lambda run: run.family).items()), "gpu_h")
    candidates = most((row for row in families if row["recoverable_gpu_h"] >= 0.5), "recoverable_gpu_h")
    return {
        "generated_ts": round(now),
        "date": time.strftime("%Y-%m-%d", time.localtime(now)),
        "span_days": round((now - min(run.begin for run in runs)) / 86400, 2) if runs else 0.0,
        "scanned_attempts": len(runs),
        "archived_loaded": archived,
        "tot_gpu_h": total["gpu_h"],
        "tot_wasted_gpu_h": total["wasted_gpu_h"],
        "tot_waste_pct": total["waste_pct"],
        "tot_preempt_ckpt_gpu_h": round(fsum(run.gpu_h for run in runs if run.state == "preempted" and not run.wasted), 2),
        "tot_eff_gpu_h": total["eff_gpu_h"],
        "tot_eff_pct": total["eff_pct"],
        "tot_recoverable_gpu_h": round(fsum(row["recoverable_gpu_h"] for row in candidates), 2),
        "target": TARGET,
        "control_health": _health(runs),
        "nodes": [_node_row(host, its) for host, its in sorted(_groups(runs, lambda run: run.host).items())],
        "lines": most((_line_row(line, its) for line, its in _groups(runs, lambda run: run.line).items()), "gpu_h"),
        "top_gpu": families[:15],
        "top_cpu": most((_cpu_row(family, its) for family, its in _groups(on_cpu, lambda run: run.family).items()), "core_h")[:10],
        "candidates": candidates[:5],
    }


def write_outputs(rep: dict[str, Any], out_dir: str) -> tuple[str, str]:
    """Write the report, and its line in trend.tsv. Another report on the same day replaces both. Returns the paths of the .md and of trend.tsv."""
    os.makedirs(out_dir, exist_ok=True)
    report, trend = os.path.join(out_dir, rep["date"]), os.path.join(out_dir, "trend.tsv")
    earlier = []
    if os.path.isfile(trend):
        with open(trend, encoding="utf-8") as f:
            earlier = [line for line in f.read().splitlines()[1:] if line.strip() and not line.startswith(rep["date"] + "\t")]
    best = rep["candidates"][0]["family"] if rep["candidates"] else "-"
    row = "\t".join(str(rep[key]) for key in ("date", "span_days", "tot_gpu_h", "tot_waste_pct", "tot_eff_pct", "tot_recoverable_gpu_h"))
    for path, text in ((report + ".md", markdown(rep)), (report + ".json", json.dumps(rep, ensure_ascii=False, indent=2) + "\n"),
                       (trend, "\n".join(["date\tspan_days\ttot_gpu_h\twaste_pct\teff_pct\trecoverable_gpu_h\ttop_candidate", *earlier, f"{row}\t{best}", ""]))):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)
    return report + ".md", trend


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="x-sched audit", description="Report how well the GPUs were used, and which jobs are worth speeding up")
    ap.add_argument("--db", default=os.path.join(cluster_json.state_dir(), "hub.db"), help="database of the Hub (default: %(default)s)")
    ap.add_argument("--days", type=float, default=7.0, help="how far to look back (default: %(default)g)")
    ap.add_argument("--out-dir", default=os.path.join(cluster_json.state_dir(), "efficiency"), help="where the report goes (default: %(default)s)")
    ap.add_argument("--stdout", action="store_true", help="print the report, too")
    args = ap.parse_args(argv)
    rep = audit_db(args.db, days=args.days)
    md_path, trend_path = write_outputs(rep, args.out_dir)
    if args.stdout:
        print(markdown(rep))
    else:
        print(json.dumps({
            "date": rep["date"],
            "tot_gpu_h": rep["tot_gpu_h"],
            "tot_eff_pct": rep["tot_eff_pct"],
            "tot_waste_pct": rep["tot_waste_pct"],
            "recoverable_gpu_h": rep["tot_recoverable_gpu_h"],
            "md": md_path,
            "trend": trend_path,
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
