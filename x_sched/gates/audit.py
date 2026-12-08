#!/usr/bin/env python3
"""Cluster compute efficiency and hotspot audit tool.

Read-only scan of `~/.xkernel/hub.db` (and archived jsonl history, grouped by `fam_root`), producing:
1. Overall and per-line raw GPU-hours, wasted GPU-hours, effective GPU-hours, effective efficiency %, and recoverable GPU-hours;
2. Top-15 GPU job families and Top-10 CPU job families with automatic root-cause tags (E1-E6);
3. Top-5 optimization candidates ranked by recoverable GPU-hours;
4. Markdown + JSON reports (`YYYY-MM-DD.md`, `YYYY-MM-DD.json`) and an appended `trend.tsv` history row.

Usage:
    x-sched audit [--db ~/.xkernel/hub.db] [--days 7] [--out-dir experiments/plans/efficiency] [--stdout]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sqlite3
import statistics
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.environ.get("PHD_WS") or os.path.abspath(os.path.join(HERE, "..", ".."))
from .perf_gate import fam_root


def _med(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def _parse_row(cols: list[str], row: tuple[Any, ...]) -> dict[str, Any]:
    d = dict(zip(cols, row))
    for k in ("doc", "data", "json", "body", "receipt"):
        v = d.get(k)
        if isinstance(v, str) and v.startswith("{"):
            try:
                j = json.loads(v)
                if isinstance(j, dict):
                    if k == "receipt":
                        d["receipt"] = j
                    else:
                        d.update(j)
            except ValueError:
                pass
    return d


def tag_family(f: dict[str, Any]) -> list[str]:
    """Assign engineering root-cause tags (E1-E6) from measured family telemetry."""
    tags: list[str] = []
    busy = f["busy_med"]
    cores = f["cores_med"]
    vpk, vreq = f["vram_pk_med"], f["vram_req_med"]
    waste_frac = f["wasted_gpu_h"] / max(f["gpu_h"], 1e-9)
    if f["kind"] == "eval" and busy is not None and busy < 0.30 and cores is not None and cores >= 6.0:
        tags.append("E1_EVAL_DECODE_BOUND")
    elif busy is not None and busy < 0.30 and cores is not None and cores >= 6.0:
        tags.append("E1_CPU_BOUND_GPU")
    if busy is not None and busy < 0.30 and cores is not None and cores < 2.0:
        tags.append("E2_SINGLE_CORE_STARVED")
    if waste_frac >= 0.25 and f["wasted_gpu_h"] >= 1.0:
        tags.append("E3_FAILURE_WASTE")
    if vpk is not None and vreq is not None and vreq >= 1.4 * max(vpk, 1.0) and (vreq - vpk) >= 8.0:
        tags.append("E4_VRAM_OVERBOOK")
    if (f.get("cuda_procs_max") or 0) > 4:
        tags.append("E5_CUDA_CTX_BLOAT")
    if not tags and f["gpu_h"] >= 10.0 and (busy is None or busy >= 0.70):
        tags.append("E6_PSEUDO_BUSY_CHECK")
    return tags


def _load_archive_records(archive_dir: str, cutoff: float, tasks: dict[str, dict[str, Any]], attempts: dict[str, dict[str, Any]]) -> int:
    """Backfill historical records from archive-*.jsonl beyond the hot DB retention window (hot DB takes precedence)."""
    if not archive_dir or not os.path.isdir(archive_dir):
        return 0
    added = 0
    # Pad date pre-filter by 2 days to cover timezone boundaries and cross-day archiving.
    cut_day = time.strftime("%Y-%m-%d", time.gmtime(cutoff - 2 * 86400))
    for fp in sorted(glob.glob(os.path.join(archive_dir, "archive-*.jsonl"))):
        bn = os.path.basename(fp)
        day_s = bn[len("archive-"):-len(".jsonl")]
        if len(day_s) == 10 and day_s < cut_day:
            continue
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    k = obj.get("kind")
                    if k == "task" or ("script" in obj or ("req" in obj and "slot" not in obj)):
                        tid = obj.get("id")
                        if tid and str(tid) not in tasks:
                            tasks[str(tid)] = obj
                    elif k == "attempt" or ("slot" in obj and "task" in obj):
                        aid = obj.get("id")
                        if aid and str(aid) not in attempts:
                            attempts[str(aid)] = obj
                            added += 1
        except OSError:
            continue
    return added


def _lost_cat(reason: str) -> str:
    """Categorize lost attempts consistently with runstats.lost_category (readiness gating vs. real disconnects)."""
    r = str(reason or "").lower()
    if "needs_files" in r:
        return "needs_files"
    if "code snapshot" in r:
        return "code_snapshot"
    if "env " in r and "missing" in r:
        return "env_missing"
    if "remote session" in r or "colab" in r:
        return "remote_session"
    return "disconnect"


def _is_preempt_loss(d: dict[str, Any], t: dict[str, Any]) -> bool:
    """Distinguish pure-loss preemptions (cancelled/unbooked/non-resumable) from clean checkpointed yields."""
    rsn = str(d.get("reason") or "").lower()
    if "cancelled" in rsn or "not booked" in rsn or "acquire failed" in rsn:
        return True
    return not bool(t.get("resumable"))


def audit_db(db_path: str, *, days: float = 7.0, now: float | None = None, target_eff: float = 0.70,
             archive_dir: str | None = None) -> dict[str, Any]:
    """Read-only analysis of `hub.db` and `archive-*.jsonl`, returning a structured efficiency report dict."""
    now = float(now or time.time())
    cutoff = now - float(days) * 86400.0
    db_abs = os.path.abspath(os.path.expanduser(db_path))
    con = sqlite3.connect(f"file:{db_abs}?mode=ro", uri=True)
    cur = con.cursor()
    tcols = [r[1] for r in cur.execute("PRAGMA table_info(tasks)")]
    acols = [r[1] for r in cur.execute("PRAGMA table_info(attempts)")]

    tasks: dict[str, dict[str, Any]] = {}
    for row in cur.execute("SELECT * FROM tasks"):
        d = _parse_row(tcols, row)
        tid = d.get("id") or d.get("task") or d.get("name")
        if tid:
            tasks[str(tid)] = d

    hot_attempts: dict[str, dict[str, Any]] = {}
    for row in cur.execute("SELECT * FROM attempts"):
        d = _parse_row(acols, row)
        aid = d.get("id")
        if aid:
            hot_attempts[str(aid)] = d
    con.close()

    arch_dir = archive_dir if archive_dir is not None else os.path.join(os.path.dirname(db_abs), "archive")
    archived_added = _load_archive_records(arch_dir, cutoff, tasks, hot_attempts)

    fams: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {
        "line": "", "kind": "", "card": "", "n": 0, "ok": 0, "fail": 0, "cancel": 0, "running": 0,
        "gpu_h": 0.0, "wasted_gpu_h": 0.0, "busy": [], "cores": [], "granted": [],
        "vram_pk": [], "vram_req": [], "dur_m": [], "cuda_procs_max": 0, "hosts": collections.Counter(),
    })
    cpu_fams: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {
        "line": "", "card": "", "n": 0, "wall_h": 0.0, "core_h": 0.0, "cores": [], "granted": [],
    })
    by_line: dict[str, dict[str, float]] = collections.defaultdict(lambda: {
        "gpu_h": 0.0, "wasted_gpu_h": 0.0, "preempt_ckpt_gpu_h": 0.0, "eff_gpu_h": 0.0, "measured_gpu_h": 0.0, "cpu_wall_h": 0.0,
    })
    by_node: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {
        "attempts": 0, "ended": 0, "done": 0, "failed": 0, "lost": 0, "preempted": 0,
        "lost_by": collections.Counter(),
    })

    min_ts = 1e18
    scanned = 0
    lost_n = 0
    lost_not_ready_n = 0
    lost_disconnect_n = 0
    done_short_n = 0
    done_gpu_n = 0
    all_cpu_ratios: list[float] = []
    for d in hot_attempts.values():
        st = float(d.get("started_ts") or d.get("dispatched_ts") or 0)
        if not st or st < cutoff:
            continue
        en = float(d.get("finished_ts") or now)
        dur_h = max(0.0, (en - st) / 3600.0)
        if dur_h > 72.0:
            continue
        scanned += 1
        min_ts = min(min_ts, st)
        tid = str(d.get("task") or "")
        t = tasks.get(tid) or {}
        req = t.get("req") or {}
        gpu_gib = float(req.get("vram") or t.get("gpu_gib") or 0)
        slot = str(d.get("slot") or "")
        is_gpu = gpu_gib > 0 or (bool(slot) and not slot.endswith("/cpu"))
        line = str(t.get("line") or d.get("line") or "unknown")
        state = str(d.get("state") or "")
        host_name = str(d.get("host") or "unknown")
        nd = by_node[host_name]
        nd["attempts"] += 1
        if state not in ("running", "starting"):
            nd["ended"] += 1
        if state == "done":
            nd["done"] += 1
        elif state in ("failed", "cancelled", "killed"):
            nd["failed"] += 1
        elif state == "preempted":
            nd["preempted"] += 1
        elif state == "lost":
            lost_n += 1
            nd["lost"] += 1
            lcat = _lost_cat(str(d.get("reason") or ""))
            nd["lost_by"][lcat] += 1
            if lcat in ("needs_files", "code_snapshot", "env_missing"):
                lost_not_ready_n += 1
            elif lcat == "disconnect":
                lost_disconnect_n += 1
        preempt_ckpt = state == "preempted" and not _is_preempt_loss(d, t)
        wasted = state in ("failed", "cancelled", "lost", "killed") or (state == "preempted" and not preempt_ckpt)
        r = d.get("receipt") if isinstance(d.get("receipt"), dict) else {}
        fr = fam_root(tid)

        if not is_gpu:
            by_line[line]["cpu_wall_h"] += dur_h
            cf = cpu_fams[fr]
            cf["line"] = cf["line"] or line
            cf["card"] = cf["card"] or str((t.get("hdr") or {}).get("card") or t.get("card") or "")
            cf["n"] += 1
            cf["wall_h"] += dur_h
            c_use = r.get("cpu_cores_avg") or req.get("cpu") or t.get("cpu") or 1
            cf["core_h"] += dur_h * float(c_use)
            if isinstance(r.get("cpu_cores_avg"), (int, float)):
                cf["cores"].append(float(r["cpu_cores_avg"]))
            if isinstance(r.get("cpu_granted"), (int, float)):
                cf["granted"].append(float(r["cpu_granted"]))
            continue

        if state == "done":
            done_gpu_n += 1
            if dur_h * 3600.0 < 180.0:
                done_short_n += 1
        cg = r.get("cpu_granted") or req.get("cpu") or 0
        ca = r.get("cpu_cores_avg")
        if isinstance(cg, (int, float)) and cg > 0 and isinstance(ca, (int, float)):
            all_cpu_ratios.append(float(ca) / float(cg))

        b = r.get("gpu_busy_ratio")
        if b is None:
            b = r.get("card_util_avg")
        by_line[line]["gpu_h"] += dur_h
        if wasted:
            by_line[line]["wasted_gpu_h"] += dur_h
        elif preempt_ckpt:
            by_line[line]["preempt_ckpt_gpu_h"] += dur_h
        else:
            if isinstance(b, (int, float)):
                by_line[line]["eff_gpu_h"] += dur_h * min(1.0, max(0.0, float(b)))
                by_line[line]["measured_gpu_h"] += dur_h
            else:
                # Use a conservative 0.50 busy factor when unmeasured so blind spots are not counted as 100%.
                by_line[line]["eff_gpu_h"] += dur_h * 0.50

        f = fams[fr]
        f["line"] = f["line"] or line
        f["kind"] = f["kind"] or str(t.get("kind") or (t.get("hdr") or {}).get("kind") or "")
        f["card"] = f["card"] or str((t.get("hdr") or {}).get("card") or t.get("card") or "")
        f["n"] += 1
        if state == "done":
            f["ok"] += 1
        elif state in ("running", "starting"):
            f["running"] += 1
        elif state == "cancelled":
            f["cancel"] += 1
        else:
            f["fail"] += 1
        f["gpu_h"] += dur_h
        if wasted:
            f["wasted_gpu_h"] += dur_h
        f["dur_m"].append(dur_h * 60.0)
        f["hosts"][str(d.get("host") or "?")] += 1
        if isinstance(b, (int, float)):
            f["busy"].append(float(b))
        if isinstance(r.get("cpu_cores_avg"), (int, float)):
            f["cores"].append(float(r["cpu_cores_avg"]))
        if isinstance(r.get("cpu_granted"), (int, float)):
            f["granted"].append(float(r["cpu_granted"]))
        if isinstance(r.get("vram_peak_gib"), (int, float)):
            f["vram_pk"].append(float(r["vram_peak_gib"]))
        if gpu_gib > 0:
            f["vram_req"].append(gpu_gib)
        cp = r.get("cuda_procs_peak") or r.get("cuda_procs") or 0
        if isinstance(cp, int) and cp > f["cuda_procs_max"]:
            f["cuda_procs_max"] = cp

    tot_gpu_h = sum(v["gpu_h"] for v in by_line.values())
    tot_waste_h = sum(v["wasted_gpu_h"] for v in by_line.values())
    tot_preempt_ckpt_h = sum(v["preempt_ckpt_gpu_h"] for v in by_line.values())
    tot_eff_h = sum(v["eff_gpu_h"] for v in by_line.values())

    gpu_rows = []
    for fr, f in fams.items():
        b_med = _med(f["busy"])
        eff_busy = b_med if b_med is not None else 0.50
        ok_h = max(0.0, f["gpu_h"] - f["wasted_gpu_h"])
        eff_h = ok_h * min(1.0, max(0.0, eff_busy))
        recov_h = max(0.0, f["gpu_h"] * target_eff - eff_h)
        row = {
            "family": fr,
            "line": f["line"],
            "kind": f["kind"] or "?",
            "card": f["card"],
            "n": f["n"],
            "ok": f["ok"],
            "fail": f["fail"],
            "cancel": f["cancel"],
            "running": f["running"],
            "gpu_h": round(f["gpu_h"], 2),
            "pct": round(100 * f["gpu_h"] / max(tot_gpu_h, 1e-9), 1),
            "wasted_gpu_h": round(f["wasted_gpu_h"], 2),
            "waste_pct": round(100 * f["wasted_gpu_h"] / max(f["gpu_h"], 1e-9), 1),
            "eff_gpu_h": round(eff_h, 2),
            "eff_pct": round(100 * eff_h / max(f["gpu_h"], 1e-9), 1),
            "recoverable_gpu_h": round(recov_h, 2),
            "busy_med": b_med,
            "busy_n": len(f["busy"]),
            "cores_med": _med(f["cores"]),
            "granted_med": _med(f["granted"]),
            "vram_pk_med": _med(f["vram_pk"]),
            "vram_req_med": _med(f["vram_req"]),
            "dur_med_m": _med(f["dur_m"]),
            "cuda_procs_max": f["cuda_procs_max"],
            "hosts": dict(f["hosts"].most_common(3)),
        }
        row["tags"] = tag_family(row)
        gpu_rows.append(row)

    gpu_rows.sort(key=lambda r: -r["gpu_h"])
    candidates = sorted([r for r in gpu_rows if r["recoverable_gpu_h"] >= 0.5], key=lambda r: -r["recoverable_gpu_h"])

    cpu_rows = []
    for fr, cf in cpu_fams.items():
        cpu_rows.append({
            "family": fr,
            "line": cf["line"],
            "card": cf["card"],
            "n": cf["n"],
            "core_h": round(cf["core_h"], 1),
            "wall_h": round(cf["wall_h"], 2),
            "cores_med": _med(cf["cores"]),
            "granted_med": _med(cf["granted"]),
        })
    cpu_rows.sort(key=lambda r: -r["core_h"])

    line_rows = []
    for ln, v in sorted(by_line.items(), key=lambda x: -x[1]["gpu_h"]):
        line_rows.append({
            "line": ln,
            "gpu_h": round(v["gpu_h"], 2),
            "wasted_gpu_h": round(v["wasted_gpu_h"], 2),
            "waste_pct": round(100 * v["wasted_gpu_h"] / max(v["gpu_h"], 1e-9), 1),
            "eff_gpu_h": round(v["eff_gpu_h"], 2),
            "eff_pct": round(100 * v["eff_gpu_h"] / max(v["gpu_h"], 1e-9), 1),
            "cpu_wall_h": round(v["cpu_wall_h"], 2),
        })

    node_rows = []
    for hn, nv in sorted(by_node.items()):
        ended = int(nv["ended"])
        lb = dict(nv["lost_by"])
        nr_n = lb.get("needs_files", 0) + lb.get("code_snapshot", 0) + lb.get("env_missing", 0)
        disc_n = lb.get("disconnect", 0)
        node_rows.append({
            "host": hn,
            "attempts": nv["attempts"],
            "ended": ended,
            "done": nv["done"],
            "failed": nv["failed"],
            "lost": nv["lost"],
            "preempted": nv["preempted"],
            "lost_by": lb,
            "not_ready": nr_n,
            "not_ready_rate": round(nr_n / ended, 4) if ended else 0.0,
            "disconnect": disc_n,
            "disconnect_rate": round(disc_n / ended, 4) if ended else 0.0,
        })

    tot_ended = sum(r["ended"] for r in node_rows)
    span_d = round((now - min_ts) / 86400.0, 2) if min_ts < 1e17 else 0.0
    return {
        "generated_ts": round(now),
        "date": time.strftime("%Y-%m-%d", time.localtime(now)),
        "span_days": span_d,
        "scanned_attempts": scanned,
        "archived_loaded": archived_added,
        "tot_gpu_h": round(tot_gpu_h, 2),
        "tot_wasted_gpu_h": round(tot_waste_h, 2),
        "tot_waste_pct": round(100 * tot_waste_h / max(tot_gpu_h, 1e-9), 1),
        "tot_preempt_ckpt_gpu_h": round(tot_preempt_ckpt_h, 2),
        "tot_eff_gpu_h": round(tot_eff_h, 2),
        "tot_eff_pct": round(100 * tot_eff_h / max(tot_gpu_h, 1e-9), 1),
        "tot_recoverable_gpu_h": round(sum(r["recoverable_gpu_h"] for r in candidates), 2),
        "control_health": {
            "lost_attempts": lost_n,
            "lost_pct": round(100 * lost_n / max(scanned, 1), 1),
            "lost_not_ready": lost_not_ready_n,
            "not_ready_rate": round(lost_not_ready_n / max(tot_ended, 1), 4),
            "lost_disconnect": lost_disconnect_n,
            "disconnect_rate": round(lost_disconnect_n / max(tot_ended, 1), 4),
            "cpu_used_over_grant_med": _med(all_cpu_ratios),
            "done_short_under_3m_pct": round(100 * done_short_n / max(done_gpu_n, 1), 1),
        },
        "nodes": node_rows,
        "lines": line_rows,
        "top_gpu": gpu_rows[:15],
        "top_cpu": cpu_rows[:10],
        "candidates": candidates[:5],
    }


def render_markdown(rep: dict[str, Any]) -> str:
    """Render a structured audit report dict as Markdown."""
    ch = rep.get("control_health") or {}
    L = [
        f"# Compute Efficiency & Hotspot Audit ({rep['date']})",
        "",
        f"> Window: hot DB + archive, last **{rep['span_days']} days** ({rep['scanned_attempts']} attempts scanned, {rep.get('archived_loaded', 0)} loaded from archive); generated by `x-sched audit`.",
        "",
        "## 1. Cluster Overview",
        f"- **Total GPU-hours**: `{rep['tot_gpu_h']} GPU·h`",
        f"- **Wasted GPU-hours (failed/cancelled/non-resumable preempt)**: `{rep['tot_wasted_gpu_h']} GPU·h` (`{rep['tot_waste_pct']}%`); checkpointed preemption yields (tracked separately): `{rep.get('tot_preempt_ckpt_gpu_h', 0.0)} GPU·h`",
        f"- **Estimated effective GPU-hours** (succeeded x measured busy; unmeasured discounted at 50%): `{rep['tot_eff_gpu_h']} GPU·h` (**effective efficiency `{rep['tot_eff_pct']}%`**)",
        f"- **Recoverable GPU-hours to reach 70% target**: `{rep['tot_recoverable_gpu_h']} GPU·h`",
        f"- **Control & scheduling health**: `lost` attempts `{ch.get('lost_attempts', 0)}` (`{ch.get('lost_pct', 0)}%`; not-ready `{ch.get('lost_not_ready', 0)}` `not_ready_rate={ch.get('not_ready_rate', 0):.3f}`, disconnects `{ch.get('lost_disconnect', 0)}` `disconnect_rate={ch.get('disconnect_rate', 0):.3f}`) | median GPU-job CPU used/granted `{ch.get('cpu_used_over_grant_med', '—')}` | `<3m` short GPU jobs `{ch.get('done_short_under_3m_pct', 0)}%`",
        "",
        "| Line | Total GPU·h | Wasted GPU·h (%) | Effective GPU·h (Eff %) | CPU Wall h |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rep["lines"]:
        L.append(f"| `{r['line']}` | {r['gpu_h']:.1f} | {r['wasted_gpu_h']:.1f} ({r['waste_pct']}%) | {r['eff_gpu_h']:.1f} ({r['eff_pct']}%) | {r['cpu_wall_h']:.1f} |")

    if rep.get("nodes"):
        L += [
            "",
            "### Node Readiness & Disconnect Rate (`not_ready_rate` by host)",
            "| Host | Ended | Done | Failed | Not Ready (needs_files / code / env) | `not_ready_rate` | Disconnect (`disconnect_rate`) |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for nr in rep["nodes"]:
            lb = nr.get("lost_by") or {}
            detail = f"{nr['not_ready']} ({lb.get('needs_files', 0)} / {lb.get('code_snapshot', 0)} / {lb.get('env_missing', 0)})"
            L.append(
                f"| `{nr['host']}` | {nr['ended']} | {nr['done']} | {nr['failed']} | "
                f"{detail} | `{nr['not_ready_rate']:.3f}` | {nr['disconnect']} (`{nr['disconnect_rate']:.3f}`) |"
            )

    L += [
        "",
        "## 2. Top-5 Optimization Candidates (ranked by recoverable GPU·h)",
        "| Rank | Line | Family | Total GPU·h | Eff % | Recoverable GPU·h | Busy / Cores / VRAM | Tags |",
        "|---:|---|---|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(rep["candidates"], 1):
        b = f"{r['busy_med']:.0%}" if r["busy_med"] is not None else "n/a"
        c = f"{r['cores_med']}/{r['granted_med']}" if r["cores_med"] is not None else "—"
        v = f"{r['vram_pk_med']}/{r['vram_req_med']}G" if r["vram_pk_med"] is not None else f"—/{r['vram_req_med']}G"
        tags = ", ".join(r["tags"]) or "—"
        L.append(f"| {i} | `{r['line']}` | `{r['family']}` | {r['gpu_h']:.1f} | {r['eff_pct']}% | **{r['recoverable_gpu_h']:.1f}** | {b} / {c} / {v} | `{tags}` |")

    L += [
        "",
        "## 3. Top-15 GPU Job Families",
        "| # | Line | Family | Kind | GPU·h (Share) | Waste % | Busy | Cores | VRAM Peak/Req | Runs (ok/fail/run) | Tags |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for i, r in enumerate(rep["top_gpu"], 1):
        b = f"{r['busy_med']:.2f}" if r["busy_med"] is not None else "—"
        c = f"{r['cores_med']:.1f}/{r['granted_med']:g}" if (r["cores_med"] is not None and r["granted_med"]) else "—"
        v = f"{r['vram_pk_med']:.1f}/{r['vram_req_med']:g}G" if (r["vram_pk_med"] is not None and r["vram_req_med"]) else "—"
        tags = ",".join(r["tags"]) or "—"
        L.append(
            f"| {i} | `{r['line']}` | `{r['family']}` | {r['kind']} | {r['gpu_h']:.1f} ({r['pct']}%) | "
            f"{r['waste_pct']}% | {b} | {c} | {v} | {r['n']} ({r['ok']}/{r['fail']}/{r['running']}) | `{tags}` |"
        )

    L += [
        "",
        "## 4. Top-10 CPU Job Families (by core-hours)",
        "| # | Line | Family | Core·h | Wall h | Runs | Cores Used/Granted |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rep["top_cpu"], 1):
        c = f"{r['cores_med']:.1f}/{r['granted_med']:g}" if (r["cores_med"] is not None and r["granted_med"]) else "—"
        L.append(f"| {i} | `{r['line']}` | `{r['family']}` | {r['core_h']:.1f} | {r['wall_h']:.1f} | {r['n']} | {c} |")

    L += [
        "",
        "## 5. Root-Cause Tags & Remediations",
        "- `E1_EVAL_DECODE_BOUND` / `E1_CPU_BOUND_GPU`: Pre-pack offline binary shards with `x_sched/perf_kit/packed_dataset.py` or decouple with `x_sched/perf_kit/cpu_gpu_pipeline.py`.",
        "- `E2_SINGLE_CORE_STARVED`: Single-core loop starving the GPU; parallelize/vectorize with `x_sched/perf_kit/cpu_gpu_pipeline.py` + `x_sched/perf_kit/torch_fast.py`.",
        "- `E3_FAILURE_WASTE`: High retry waste; verify smoke probes and code-snapshot imports before scaling out.",
        "- `E4_VRAM_OVERBOOK`: Over-requested VRAM crossing card tiers; request `peak * 1.15` and rely on `hub.gpu_oom_escalate` for OOM backoff.",
        "- `E5_CUDA_CTX_BLOAT`: Worker processes leaking CUDA contexts; move DataLoader/workers to pure CPU via `x_sched/perf_kit/cpu_gpu_pipeline.py`.",
        "- `E6_PSEUDO_BUSY_CHECK`: High-spend, high-busy family; run a short Roofline/torch.profiler check to confirm real throughput.",
        "",
    ]
    return "\n".join(L)


def write_outputs(rep: dict[str, Any], out_dir: str) -> tuple[str, str]:
    """Atomically write `YYYY-MM-DD.md`, `YYYY-MM-DD.json`, and deduplicated `trend.tsv`."""
    os.makedirs(out_dir, exist_ok=True)
    md_path = os.path.join(out_dir, f"{rep['date']}.md")
    js_path = os.path.join(out_dir, f"{rep['date']}.json")
    for path, content in ((md_path, render_markdown(rep)), (js_path, json.dumps(rep, ensure_ascii=False, indent=2) + "\n")):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(path + ".tmp", path)

    trend_path = os.path.join(out_dir, "trend.tsv")
    header = "date\tspan_days\ttot_gpu_h\twaste_pct\teff_pct\trecoverable_gpu_h\ttop_candidate\n"
    top_c = rep["candidates"][0]["family"] if rep["candidates"] else "-"
    row = (
        f"{rep['date']}\t{rep['span_days']}\t{rep['tot_gpu_h']}\t{rep['tot_waste_pct']}\t"
        f"{rep['tot_eff_pct']}\t{rep['tot_recoverable_gpu_h']}\t{top_c}\n"
    )
    existing = []
    if os.path.isfile(trend_path):
        with open(trend_path, "r", encoding="utf-8") as f:
            existing = [ln for ln in f.readlines() if ln.strip() and not ln.startswith("date\t") and not ln.startswith(rep["date"] + "\t")]
    with open(trend_path + ".tmp", "w", encoding="utf-8") as f:
        f.write(header)
        for ln in existing:
            f.write(ln if ln.endswith("\n") else ln + "\n")
        f.write(row)
    os.replace(trend_path + ".tmp", trend_path)
    return md_path, trend_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cluster compute efficiency and hotspot audit tool")
    ap.add_argument("--db", default="~/.xkernel/hub.db")
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--out-dir", default=os.path.join(WS, "experiments", "plans", "efficiency"))
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args(argv)
    rep = audit_db(args.db, days=args.days)
    md_path, trend_path = write_outputs(rep, args.out_dir)
    if args.stdout:
        print(render_markdown(rep))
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
