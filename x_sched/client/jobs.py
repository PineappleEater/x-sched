"""`x-sched ps`, `logs`, `cancel` and `why`: what people ask about jobs that they have sent."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
from collections import Counter

from ..kernel import schema
from . import hub_api, job_report, user_errors


def _fmt_age(ts: float | None) -> str:
    if not ts:
        return "-"
    return _fmt_dur(time.time() - float(ts))


def _fmt_dur(s: float | None) -> str:
    if s is None:
        return "-"
    s = max(0.0, float(s))
    if s >= 86400:
        return f"{s / 86400:.1f}d"
    if s >= 3600:
        return f"{s / 3600:.1f}h"
    if s >= 60:
        return f"{s / 60:.0f}m"
    return f"{s:.0f}s"


def _color_on() -> bool:
    """Whether to print in color: on a terminal or with FORCE_COLOR, never with NO_COLOR."""
    if os.environ.get("NO_COLOR"):
        return False
    return bool(os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE")) or sys.stdout.isatty()


_ANSI = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36", "gray": "90"}
_STATE_COLOR = {"running": "green", "starting": "cyan", "pending": "yellow", "failed": "red", "done": "gray", "cancelled": "gray"}


def _paint(text: str, *styles: str) -> str:
    if not styles or not _color_on():
        return text
    return "\033[" + ";".join(_ANSI[s] for s in styles if s in _ANSI) + "m" + text + "\033[0m"


def _pad(text: str, width: int, *styles: str) -> str:
    """Pad before coloring so ANSI escapes never break column alignment."""
    return _paint(f"{text:<{width}s}", *styles)


def cmd_ps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched ps", description="List running, pending, and recent jobs")
    ap.add_argument("-a", "--all", action="store_true", help="Show all jobs including older finished tasks")
    ap.add_argument("--state", default="", help="Filter by state (running, pending, done, failed, cancelled)")
    ap.add_argument("--line", default="", help="Filter by project line")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    rows, hidden = job_report.listed(hub_api.get("/v1/snapshot"), state=args.state, line=args.line, everything=args.all)
    if args.json:
        fields = ("state", "priority", "line", "gpu_gib")
        print(json.dumps([{"name": name, **{key: task.get(key) for key in fields}, "slot": attempt.get("slot"), "submit_ts": task.get("submit_ts")}
                          for name, task, attempt in rows], ensure_ascii=False, indent=2))
        return 0

    if not rows:
        print("No jobs in queue. Submit one with:  x-sched run -- python train.py")
        return 0

    print(_paint(f"{'JOB':<30s} {'STATE':<10s} {'SLOT':<18s} {'VRAM':>6s} {'AGE':>6s}", "dim"))
    for n, t, a in rows:
        st = str(t.get("state") or "?")
        slot = str(a.get("slot") or "-")
        if len(a.get("slots") or ()) > 1:              # several GPUs: gpu-node-b/0,1
            slot = slot.rsplit("/", 1)[0] + "/" + ",".join(str(x).rsplit("/", 1)[-1] for x in a["slots"])
        vram = f"{t['gpu_gib']:.1f}G" if t.get("gpu_gib") else "CPU"
        name_style = ("bold",) if st in schema.ALIVE else ("dim",) if st in ("done", "cancelled") else ()
        print(f"{_pad(n, 30, *name_style)} {_pad(st, 10, _STATE_COLOR.get(st, ''))} {_pad(slot, 18, 'cyan' if slot != '-' else 'dim')} {vram:>6s} "
              + _paint(f"{_fmt_age(a.get('started_ts') or t.get('submit_ts')):>6s}", "dim"))
    if hidden:
        print(f"... and {hidden} older finished jobs (pass --all to show)")
    return 0


def cmd_logs(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched logs", description="View or follow a job's stdout/stderr log")
    ap.add_argument("name", help="Job name")
    ap.add_argument("-n", "--lines", type=int, default=80, help="Number of trailing lines to show (default: 80)")
    ap.add_argument("-f", "--follow", action="store_true", help="Follow log output live")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary for remote nodes")
    args = ap.parse_args(argv)

    doc = hub_api.get(f"/v1/task/{args.name}")
    atts = [a for a in doc.get("attempts") or [] if not job_report.never_ran(a)]
    if not atts:
        state = doc["task"].get("state")
        notes = job_report.failure_notes(doc)
        print(f"Job {args.name} has no log: it {'never started' if state in ('failed', 'cancelled') else f'has not started yet (state={state})'}."
              + "".join(f"\n  {line}" for line in notes) + f"\nRun: x-sched why {args.name}", file=sys.stderr)
        return 1
    ssh_alias, log_path = job_report.job_log(args.name, str(atts[-1].get("host") or ""))

    if not ssh_alias:
        if not os.path.isfile(log_path):
            print(f"Log file not found locally: {log_path}", file=sys.stderr)
            return 1
        with open(log_path, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
            if lines:
                sys.stdout.write("".join(lines[-max(1, args.lines):]))
                sys.stdout.flush()
            if args.follow:
                while True:                                  # until Ctrl+C
                    chunk = fh.readline()
                    if chunk:
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                    else:
                        time.sleep(0.3)
        return 0

    return subprocess.run(job_report.tail(ssh_alias, log_path, max(1, args.lines), follow=args.follow, ssh=args.ssh_bin)).returncode


def cmd_cancel(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched cancel", description="Cancel one or more jobs")
    ap.add_argument("names", nargs="+", help="Job name(s) to cancel")
    ap.add_argument("--why", default="", help="Optional cancellation reason")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    results, failed = [], []
    for name in args.names:
        try:
            res = hub_api.post("/v1/cancel", {"task": name, "why": args.why})
        except urllib.error.HTTPError as exc:
            # A rejected key fails every name alike; report it once through the top-level handler.
            message = None if exc.code == 401 else user_errors.explain(exc)
            if message is None:
                raise
            failed.append({"name": name, "error": message})
            if not args.json:
                print(f"Not cancelled {name}: {message}", file=sys.stderr)
            continue
        results.append({"name": name, "result": res})
        if not args.json:
            state = (res or {}).get("state", "cancelled")
            print(f"Cancelled {name}" if state == "cancelled" else f"{name} had already ended ({state})")
    if args.json:
        ended = [r for r in results if (r["result"] or {}).get("state", "cancelled") != "cancelled"]
        payload = {"ok": not failed, "cancelled": [r for r in results if r not in ended], "failed": failed}
        if ended:
            payload["had_already_ended"] = ended
        if failed:
            payload["error"] = "; ".join(f["error"] for f in failed)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if failed else 0


def _why_progress(name: str, host: str) -> dict:
    try:
        tele = (hub_api.get("/v1/telemetry").get("hosts") or {}).get(host) or {}
    except Exception:  # noqa: BLE001 — progress is optional decoration
        return {}
    p = (tele.get("progress") or {}).get(name) or {}
    if not p.get("total"):
        return {}
    done, tot = float(p.get("done") or 0), float(p["total"])
    el = float(p.get("ts") or time.time()) - float(p.get("t0") or time.time())
    eta = (tot - done) * el / done if done > 0 and el > 0 else None
    return {"pct": 100.0 * done / tot, "done": done, "total": tot, "eta_s": eta, "stage": p.get("stage") or "", "metrics": p.get("metrics") or {}}


def _print_title(name: str, state: str, task: dict, record: dict) -> None:
    """The job, its state, what it asked for, and the variables that it was given."""
    need = [f"{float(task['gpu_gib']):g} GiB VRAM" if float(task.get("gpu_gib") or 0) > 0 else "CPU-only", f"{float(task.get('cpu') or 1):g} CPU"]
    if task.get("line"):
        need.append(f"line {task['line']}")
    print(f"{_paint(name, 'bold')}  {_paint(state, _STATE_COLOR.get(state, ''), 'bold')}  {_paint(' · '.join(need), 'dim')}")
    if passed := (record["task"].get("hdr") or {}).get("env_vars"):
        print(f"  {_paint('env:', 'dim')} {' '.join(f'{k}={v}' for k, v in passed.items())}")


def _print_earlier_runs(state: str, record: dict) -> None:
    """How far an array is, and how the runs ended that are not described further down."""
    atts = record.get("attempts") or []
    if (items := job_report.item_progress(record)) and state != "failed":                # else it is among the reasons below
        print(f"  {_paint('items:', 'dim')} {items}")
    below = list(job_report.failed_on(record).values()) if state in ("failed", "outputs_missing") else []
    below += atts[-1:] if state != "pending" and not items else []
    runs = [a for a in atts if a.get("started_ts") and a not in below and (not items or a.get("state") in ("failed", "lost"))]         # the other workers of an array had nothing left to do
    for said, n in Counter(map(job_report.ended, runs)).items():
        print(f"  {_paint('before' + (f', {n} times' if n > 1 else '') + ':', 'dim')} {said}")


def _print_start_notes(attempt: dict) -> None:
    for line in job_report.start_notes(attempt):
        print(f"  {_paint('note:', 'yellow')} {line}")


def _print_running(name: str, attempt: dict) -> None:
    """Where the job runs and since when, and its progress if it reports any."""
    print(f"  {_paint('placed on', 'dim')} {_paint(str(attempt.get('slot') or attempt.get('host')), 'cyan', 'bold')}  "
          f"{_paint('for', 'dim')} {_fmt_age(attempt.get('started_ts') or attempt.get('dispatched_ts'))}"
          + (f"  {_paint('in', 'dim')} {attempt['cwd']}" if attempt.get("cwd") else ""))
    _print_start_notes(attempt)
    if progress := _why_progress(name, str(attempt.get("host") or "")):
        width = 24
        fill = int(round(width * min(100.0, progress["pct"]) / 100))
        bar = _paint("█" * fill, "green") + _paint("░" * (width - fill), "dim")
        extra = "  ".join(f"{k}={v}" for k, v in list(progress["metrics"].items())[:2])
        print(f"  {_paint('progress ', 'dim')} {bar} {progress['pct']:4.0f}%  {_paint(progress['stage'], 'dim')}  "
              f"{_paint('ETA', 'dim')} {_fmt_dur(progress['eta_s'])}" + (f"  {_paint(extra, 'dim')}" if extra else ""))


def _print_finished(name: str, state: str, task: dict, record: dict) -> None:
    """When and where the job ended, where its results are, and what to do if it failed."""
    atts = record.get("attempts") or []
    last = atts[-1] if atts else {}
    where = f" on {last.get('slot') or last.get('host')}" if last else ""
    rc = f" (exit {last.get('rc')})" if last and last.get("rc") not in (None, 0) else ""
    print(f"  finished{where} {_fmt_age(task.get('finished_ts') or last.get('finished_ts'))} ago{rc}" + (f"  {_paint('in', 'dim')} {last['cwd']}" if last.get("cwd") else ""))
    _print_start_notes(last)
    if state == "verifying_outputs":
        err = str(last.get("reason") or "").partition("): ")[2].strip()
        print("  checking the files it declares in # outputs=" + (f". The last check failed, the next one starts within 6 minutes: {err}" if err else ""))
    if copied := job_report.copied_to(record):
        print(f"  {_paint('results:', 'dim')} {copied}")
    if state in ("failed", "outputs_missing"):
        _print_failure(name, last, record)


def _print_failure(name: str, last: dict, record: dict) -> None:
    """What went wrong on each node, and the commands to go on with."""
    notes = job_report.failure_notes(record)
    for line in notes:
        print(f"  {line}")
    if job_report.lost_parent(record["task"]) or "portable sync" in "".join(notes):
        return
    logs = "" if last and job_report.never_ran(last) else f"x-sched logs {name}   then   "
    as_sent = (record["task"].get("hdr") or {}).get("code_sha")
    print(f"  {_paint('next:', 'dim')} {logs}x-sched ctl retry {name}" + (" for the failed items" if job_report.item_progress(record) else "")
          + (", or after a change to the code, submit it again" if as_sent else ""))


def _print_nodes(rows: list[dict]) -> None:
    """One line per node on whether the job fits there, then when it can start."""
    best_q, best_host, any_fit, shared = None, None, False, ""
    width = max([len(str(r.get("host") or "")) for r in rows] + [8])
    for r in rows:
        host = str(r.get("host") or "?")
        fits = [s.split(":", 1)[0] for s in (r.get("slots") or []) if s.endswith("fits now")]
        if r.get("reason"):
            print(f"  {_paint('✗', 'red')} {host:<{width}s}  {_paint(job_report.node_note(r), 'dim')}")
        elif fits:
            any_fit = True
            more = f" (+{len(fits) - 1} more)" if len(fits) > 1 else ""
            print(f"  {_paint('✓', 'green')} {host:<{width}s}  fits now on {_paint(fits[0], 'cyan')}{more}")
        else:
            msg, q = job_report.node_note(r), r.get("queue_s")
            shared = shared or r.get("owned_helps") and host
            if q is not None and (best_q is None or q < best_q):
                best_q, best_host = q, host
            print(f"  {_paint('…', 'yellow')} {host:<{width}s}  {_paint(msg + (f'; a GPU frees in ~{_fmt_dur(q)}' if q is not None else ''), 'dim')}")
    if any_fit:
        print(f"  {_paint('→', 'green')} will be placed on the next scheduling round")
    elif best_q is not None:
        print(f"  {_paint('→', 'yellow')} earliest start ~{_fmt_dur(best_q)} (estimated: when a running job on {best_host} finishes)")
    elif shared:
        print(f"  {_paint('→', 'yellow')} if nobody else works on {shared}, let jobs run next to your own programs: x-sched node add {shared} --slot-mode owned")


def _print_pending(name: str, doc: dict) -> None:
    """Why the job has not started, from /v1/why."""
    if doc.get("waiting_for"):
        print(f"  {_paint('waiting for', 'yellow')} {job_report.parents(doc)}")
    if doc.get("blocked_reason"):
        print(f"  {_paint('blocked:', 'red')} {doc['blocked_reason']}")
    _print_nodes(doc.get("hosts") or [])
    for k in ("pin_warning", "pin_softened", "auto_unpinned", "vram_adjusted", "reserved_slot"):
        if doc.get(k):
            print(f"  {_paint(k.replace('_', ' ') + ':', 'dim')} {doc[k]}")
    if doc.get("auto_excluded"):
        print(f"  {_paint('next:', 'dim')} when you have fixed {' or '.join(sorted(doc['auto_excluded']))}: x-sched ctl retry {name}")


def cmd_why(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched why", description="Explain why a job is pending, or where and how it is running")
    ap.add_argument("name", help="Job name")
    ap.add_argument("--unpin", action="store_true", help="Also show where the job would fit without its pin")
    ap.add_argument("--json", action="store_true", help="Emit the raw solver explanation as JSON")
    args = ap.parse_args(argv)
    doc = hub_api.get(f"/v1/why/{args.name}" + ("?unpin=1" if args.unpin else ""))
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1))
        return 0
    if doc.get("error"):
        print(user_errors.no_job(args.name), file=sys.stderr)
        return 1
    record = hub_api.get(f"/v1/task/{args.name}")
    task = (hub_api.get("/v1/snapshot").get("tasks") or {}).get(args.name) or {}
    state = str(doc.get("state") or task.get("state") or "?")
    _print_title(args.name, state, task, record)
    _print_earlier_runs(state, record)
    if state in ("running", "starting") and record.get("attempts"):
        _print_running(args.name, record["attempts"][-1])
    elif state in ("done", "failed", "cancelled", "verifying_outputs", "outputs_missing"):
        _print_finished(args.name, state, task, record)
    else:
        _print_pending(args.name, doc)
    return 0
