"""Unified command-line interface for x-sched.

Everyday commands (zero-friction path — no `source env.sh` required):
  up            Start cluster (auto-initializes ~/.xkernel on first run)
  run           Submit a command or script (`x-sched run -- python train.py`)
  ps            List running, pending, and recent jobs
  logs          View or follow a job's stdout/stderr log
  cancel        Cancel one or more jobs
  why           Explain why a job is pending or where it ran
  node          Add, remove, or list cluster nodes (`x-sched node add gpu01`)
  status        Show live nodes, GPUs, and queue summary
  down          Stop local Hub, Panel, Agents, and tunnels (keeps running jobs)
  demo          Try the live dashboard with a synthetic 4-node lab (zero setup)

Advanced / ops commands:
  init          Scaffold `cluster.json` with custom flags or policy profiles
  ctl           Full low-level control CLI (same as `xctl`)
  render        Re-compile `cluster.json` into `~/.xkernel/*` without restarting
  tunnel        Ensure, check (`--check`), or stop (`--stop`) SSH reverse tunnels
  guard         Run the 4-minute GPU waste detector
  audit         Run the weekly compute efficiency audit report
  stats         Build and query empirical runtime, VRAM, and bandwidth statistics
  sim           Run the offline trace-driven scheduling simulator
  install-skill Install bundled `x-sched` & `x-sched-deploy` AI skills
  hub / agent / panel   Run individual daemons directly
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path

from . import __version__
from .agent_setup import _cmd_install_agent, _cmd_install_skill
from .cli_cluster import _cmd_down, _cmd_init, _cmd_node, _cmd_render, _cmd_status, _cmd_tunnel, _cmd_up
from .client import hub_api, job_command, job_report, job_spec, send_code, sweep, user_errors

_MAIN_HELP = f"""x-sched {__version__} — Zero-root GPU/CPU job pool for small research labs

Usage:
  x-sched <command> [options]

Everyday commands:
  up              Start cluster (auto-initializes ~/.xkernel on first run)
  run             Submit a command or script (e.g. `x-sched run -- python train.py`)
  ps              List running, pending, and recent jobs
  logs            View or follow a job's log output
  cancel          Cancel one or more jobs
  why             Explain why a job is pending or where it ran
  node            Add, remove, or list nodes (`x-sched node add gpu01`)
  status          Show live nodes, GPUs, and queue summary
  down            Stop Hub, Panel, Agents, and tunnels (keeps running jobs)
  demo            Try the live web dashboard with a synthetic 4-node lab

Agent-native integration:
  install-agent   One-command setup of Skill + MCP for Claude Code / Codex / Cursor
  mcp             Run the stdlib MCP (Model Context Protocol) server over stdio

Advanced / ops commands:
  init            Scaffold cluster.json with custom ports or policy profiles
  ctl             Full low-level control CLI (same as `xctl`)
  render          Re-compile cluster.json without restarting processes
  tunnel          Manage SSH reverse tunnels
  guard           Run the 4-minute GPU waste detector
  audit           Run weekly compute efficiency audit
  stats           Build and query empirical runtime/VRAM statistics
  sim             Run offline trace-driven scheduling simulator
  install-skill   Install bundled skills only (without MCP config)
  hub / agent / panel   Run individual daemons directly

Run `x-sched <command> --help` for command-specific options.
"""

_ALL_COMMANDS = (
    # Everyday L1
    "up", "deploy", "run", "ps", "logs", "cancel", "why", "node", "nodes", "status", "down", "demo",
    # Agent-native
    "mcp", "install-agent",
    # Advanced / Ops
    "init", "ctl", "render", "tunnel", "guard", "audit", "stats", "sim", "install-skill",
    "hub", "agent", "panel",
)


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


def _color_on(stream=None) -> bool:
    """ANSI colors for humans: on for TTYs (or FORCE_COLOR), off for pipes, --json and NO_COLOR."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE"):
        return True
    stream = stream or sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)())


_ANSI = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "blue": "34", "magenta": "35", "cyan": "36", "gray": "90"}
_STATE_COLOR = {"running": "green", "starting": "cyan", "pending": "yellow", "failed": "red", "done": "gray", "cancelled": "gray"}


def _paint(text: str, *styles: str) -> str:
    if not styles or not _color_on():
        return text
    return "\033[" + ";".join(_ANSI[s] for s in styles if s in _ANSI) + "m" + text + "\033[0m"


def _pad(text: str, width: int, *styles: str) -> str:
    """Pad before coloring so ANSI escapes never break column alignment."""
    return _paint(f"{text:<{width}s}", *styles)


def _run_parser() -> argparse.ArgumentParser:

    ap = argparse.ArgumentParser(
        prog="x-sched run",
        description="Submit a command or shell script to the cluster (zero boilerplate)",
        usage="x-sched run [options] [--] <command or script...>\n"
              "       x-sched run [options] --sweep PATH [PATH ...] -- <command...>",
        epilog='Example: x-sched run --dry-run --sweep "configs/*.yaml" -- python train.py --config "{config}"',
    )
    ap.add_argument("-n", "--name", default="", help="Job name or sweep prefix (derived from the command by default)")
    ap.add_argument("--sweep", nargs="+", action="extend", metavar="PATH",
                    help="One job per file or glob match. Replace {config} in arguments or append --config PATH")
    ap.add_argument("--dry-run", action="store_true", help="Preview jobs locally without submitting or waiting")
    ap.add_argument("-C", "--workdir", default="", metavar="DIR",
                    help="Directory to run in (default: the current one). The job goes to a node that has it, unless you use --code")
    ap.add_argument("--code", action=job_spec.Several, default="", metavar="PATHS",
                    help="Send these files or directories with the job (a,b or --code a --code b), and what the command uses, for nodes without a "
                         "copy. Use . for the whole project, except for what Git ignores")
    ap.add_argument("-e", "--env", action="append", default=[], metavar="NAME[=VALUE]",
                    help="Give the job this variable of your shell, or one with this value. Repeat it for more. Of the others "
                         "here, it gets only the active virtual or conda environment")
    ap.add_argument("-g", "--gpu", "--gpu-gib", dest="gpu", default=None,
                    help="VRAM per GPU, e.g. 12G, 24, 0 for CPU-only (default: 4G for GPU jobs)")
    ap.add_argument("--gpus", type=int, default=None, help="Number of GPUs on a single host (gang scheduling)")
    ap.add_argument("--cpu-only", action="store_true", help="Run as a pure CPU job (gpu_gib=0)")
    ap.add_argument("-c", "--cpu", type=int, default=None, help="CPU cores (default: 4 for GPU, 1 for CPU-only)")
    ap.add_argument("-m", "--ram", "--mem", dest="ram", default=None, help="Host RAM request, e.g. 16G")
    ap.add_argument("-p", "--priority", type=int, default=5, help="Job priority (lower runs first; default: 5)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--node", "--host", dest="node", action=job_spec.Several, default="", help="Run only on this node, or on one of a,b")
    where.add_argument("--pool", action=job_spec.Several, default="", help="Run only in this storage/compute pool, or in one of a,b")
    ap.add_argument("--after", action=job_spec.Several, default="", help="Comma-separated job names that must finish first")
    ap.add_argument("--retries", type=int, default=None, metavar="N",
                    help="If the job fails, run it again from the start, up to N times (default: 0, or what # max_retries= in the script says)")
    ap.add_argument("--line", default="default", help="Project line / fair-share group (default: default)")
    ap.add_argument("--issuer", default="", help="Explicit submitting agent/session key (e.g. antigravity:<id>, codex:<id>, claude:<id>, opencode:<id>)")
    ap.add_argument("--agent", default="", help="Submitting agent name (e.g. antigravity, codex, claude-code, opencode, cursor)")
    ap.add_argument("--session", default="", help="Submitting session/conversation ID (paired with --agent or full <agent>:<id>)")
    ap.add_argument("--exclusive", action="store_true", help="Request exclusive whole-GPU access")
    ap.add_argument("-w", "--wait", action="store_true", help="Wait for job completion and exit with its status")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command or script to run")
    return ap


def _cmd_run(argv: list[str]) -> int:
    ap = _run_parser()
    args = ap.parse_args(argv)

    tokens = list(args.cmd)
    if args.sweep and tokens[:1] != ["--"]:
        ap.error("--sweep requires a command after --")
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    if not tokens or not tokens[0].strip():
        ap.error("expected a command or script, e.g.: x-sched run -- python train.py")

    from .kernel import job_env, workdir
    from .kernel import schema as _schema

    script_file = os.path.join(workdir.absolute(args.workdir), tokens[0]) if len(tokens) == 1 and tokens[0].endswith(".sh") else ""
    is_script = os.path.isfile(script_file)
    if script_file and not is_script and os.path.isdir(os.path.dirname(script_file)) and os.path.isfile(tokens[0]):
        ap.error(f"{args.workdir} has no {tokens[0]}. With -C, the paths in a command start in that directory.")
    called, declared = ("", []) if is_script else job_command.called_script(tokens, args.workdir)
    preamble = "" if is_script else "\n".join(["#!/usr/bin/env bash", *declared, "set -euo pipefail", ""])
    if is_script:
        script_text = Path(script_file).read_text(encoding="utf-8")
    else:
        cmd_str = shlex.join(tokens) if len(tokens) > 1 else tokens[0]
        script_text = f"{preamble}{cmd_str}\n"
    try:
        parsed_hdr = _schema.header(script_text)
    except ValueError as exc:
        ap.error(f"{script_file if is_script else called}: {exc}")

    name = args.name.strip()
    hdr: dict[str, object] = {"line": args.line, "priority": int(args.priority)}

    if args.cpu_only:
        gpu_gib = 0.0
        gpus = 0
    elif args.gpu is not None:
        gpu_gib = job_command._parse_gib(args.gpu)
        gpus = int(args.gpus) if args.gpus is not None else (1 if gpu_gib > 0 else 0)
    elif (is_script or declared) and _schema.declares(script_text, "gpu_gib"):
        gpu_gib = float(parsed_hdr["gpu_gib"])
        gpus = int(args.gpus) if args.gpus is not None else int(parsed_hdr.get("gpus") or 1) if gpu_gib > 0 else 0
    else:
        gpu_gib = 4.0
        gpus = int(args.gpus) if args.gpus is not None else 1

    cpu = _schema.submission_cpu(args.cpu, gpu_gib, parsed_hdr)
    hdr["gpu_gib"] = gpu_gib
    hdr["cpu"] = cpu
    if gpus > 1:
        hdr["gpus"] = gpus
    if args.ram is not None:
        hdr["host_mem_gib"] = job_command._parse_gib(args.ram)
    if args.exclusive:
        hdr["exclusive_gpu"] = "1"
    if args.after:
        hdr["after"] = [x.strip() for x in args.after.split(",") if x.strip()]
    if args.retries is not None:
        hdr["max_retries"] = max(0, args.retries)
    if args.pool:
        hdr["pools"] = [x.strip() for x in args.pool.split(",") if x.strip()]
    elif args.node:
        hdr["machines"] = [x.strip() for x in args.node.split(",") if x.strip()]
    if args.code:
        hdr["code"] = [x.strip() for x in args.code.split(",") if x.strip()]

    try:
        location, where = job_command.locate({**parsed_hdr, **hdr}, script_text, args.workdir, ask_hub=not args.dry_run)
    except ValueError as exc:
        ap.error(str(exc))
    hdr.update(location)
    try:
        if passed := job_env.parse(args.env):
            hdr["env_vars"] = passed
    except ValueError as exc:
        ap.error(str(exc))
    notes = job_command.header_warnings(script_file if is_script else called) + job_command.unread_headers(tokens, args.workdir)
    notes += job_command.env_warnings(script_text, workdir.absolute(args.workdir or str(parsed_hdr.get("workdir") or "")), passed, location.get("dir_files"), {**parsed_hdr, **hdr})

    from .kernel import provenance as _prov
    explicit_issuer = args.issuer.strip() or (_prov.format_session_key(args.agent, args.session) if (args.agent or args.session) else "")
    if explicit_issuer:
        hdr["issuer"] = explicit_issuer

    if args.sweep:
        try:
            rows = sweep.plan(args.sweep, tokens, name or job_command._job_stem(tokens), script_text if is_script else None,
                        workdir=workdir.absolute(chosen) if (chosen := args.workdir or parsed_hdr.get("workdir")) else "")
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        configs = {job: path for job, path, _ in rows}
        tasks = [{"name": job, "script": preamble + text, "header": {**hdr, **send_code.sweep_input(location, path)}} for job, path, text in rows]
    else:
        job_name = name or job_command._auto_job_name(tokens)
        tasks = [{"name": job_name, "script": script_text, "header": hdr}]
    prov_actor = job_spec.stamp_provenance(tasks, explicit_issuer=explicit_issuer or None)
    if args.dry_run:
        for task in tasks if passed else ():
            task["header"] = {**task["header"], "env_vars": job_env.shown(passed)}
        if args.json:
            if args.sweep:
                for task in tasks:
                    task["config"] = configs[task["name"]]
            print(json.dumps({"ok": True, "dry_run": True, "count": len(tasks), "tasks": tasks, **({"warnings": notes} if notes else {})}, ensure_ascii=False, indent=2))
        else:
            print(f"Dry run: {len(tasks)} {'task' if len(tasks) == 1 else 'tasks'}, no jobs submitted")
            print(f"  Runs in: {where}")
            for task in tasks:
                command = task["script"].removeprefix(preamble)
                print(f"[{task['name']}] {command.rstrip()}")
            for note in notes:
                print(f"Warning: {note}", file=sys.stderr)
        return 0

    if not location.get("workdir"):
        send_code.ship_code(tasks, args.workdir or None)
    res = hub_api.post("/v1/submit", {"tasks": tasks}, actor=prov_actor)
    if notes and res.get("accepted"):
        res["warnings"] = {"": " | ".join(notes), **(res.get("warnings") or {})}
    if args.sweep:
        return _sweep_result(configs, res, args, where)
    rejected = res.get("rejected") or {}
    if job_name in rejected:
        why = rejected[job_name]
        if args.json:
            print(json.dumps({"ok": False, "name": job_name, "rejected": why}, ensure_ascii=False, indent=2))
        else:
            print(f"Rejected {job_name}: {'; '.join(why) if isinstance(why, list) else why}", file=sys.stderr)
        return 1

    warnings = _submit_warnings(res, args.json)
    if not args.wait:
        if args.json:
            payload = {"ok": True, "name": job_name, "gpu_gib": gpu_gib, "gpus": gpus, "cpu": cpu, "runs_in": where, "result": res}
            if warnings:
                payload["warnings"] = warnings
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            res_s = f"{gpus} GPU · {gpu_gib:g} GiB · {cpu} CPU" if gpu_gib > 0 else f"CPU-only · {cpu} CPU"
            print(f"Submitted {job_name} ({res_s})")
            print(f"  Runs in: {where}")
            print(f"  Track:   x-sched ps")
            print(f"  Logs:    x-sched logs {job_name}")
            print(f"  Explain: x-sched why {job_name}")
        return 0

    result = _wait_for_jobs([job_name], args.json)[job_name]
    if warnings:
        result["warnings"] = warnings
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    rc = result["rc"]
    return 0 if result["ok"] else (int(rc) if isinstance(rc, int) and rc > 0 else 1)


def _submit_warnings(res: dict, as_json: bool) -> list[str]:
    """Distinct Hub warnings for this submission, printed to stderr unless they go into the JSON output."""
    found = list(dict.fromkeys(w for text in (res.get("warnings") or {}).values() for w in str(text).split(" | ")))
    if not as_json:
        for w in found:
            print(f"Warning: {w}", file=sys.stderr)
    return found


def _sweep_result(configs: dict[str, str], res: dict, args: argparse.Namespace, where: str) -> int:
    accepted = Counter(res.get("accepted") or [])
    rejected = res.get("rejected") or {}
    jobs, rows = [], []
    for name, path in configs.items():
        row = {"name": name, "config": path}
        if name in rejected or accepted[name] != 1:
            why = rejected.get(name, "duplicate acceptance" if accepted[name] else "missing submission result")
            row.update(ok=False, rejected=why)
            if not args.json:
                reason = "; ".join(why) if isinstance(why, list) else why
                print(f"Submission error for {name} ({path}): {reason}", file=sys.stderr)
        else:
            jobs.append(name)
            row.update(ok=True)
            if not args.json:
                print(f"Submitted {name} ({path})")
        rows.append(row)
    warnings = _submit_warnings(res, args.json)
    if args.wait:
        results = _wait_for_jobs(jobs, args.json)
        for row in rows:
            row.update(results.get(row["name"], {}))
    ok = all(row["ok"] for row in rows)
    if args.json:
        payload = {"ok": ok, "count": len(rows), "runs_in": where, "tasks": rows, "result": res}
        if warnings:
            payload["warnings"] = warnings
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Submitted {len(jobs)}/{len(rows)} tasks")
        print(f"  Runs in: {where}")
    return 0 if ok else 1


def _wait_for_jobs(names: list[str], as_json: bool) -> dict:
    """Poll each accepted job once per round, including after another job fails."""
    from .kernel import schema

    pending = dict.fromkeys(names, "")
    results, told, seconds = {}, set(), 0
    while pending:
        for name in list(pending):
            doc = hub_api.get(f"/v1/task/{name}")
            st = str((doc.get("task") or {}).get("state") or "unknown")
            attempts = doc.get("attempts") or []
            last = attempts[-1] if attempts else {}
            runs = [a for a in attempts if a.get("started_ts")]
            for a in () if as_json else runs[:-1] if st in schema.TERMINAL else runs:
                if a.get("state") in ("failed", "lost", "preempted") and a["id"] not in told:
                    told.add(a["id"])
                    print(f"[{name}] {job_report._ended(a)}. It runs again", file=sys.stderr, flush=True)
            now = "starting" if st == "running" and not last.get("started_ts") else st           # a node without its directory hands it back
            now += f" on {last['slot']}" if last.get("slot") and st != "pending" else ""
            if now != pending[name] and not as_json:
                print(f"[{name}] {now}", flush=True)
            pending[name] = now
            for line in () if as_json else job_report.start_notes(last):
                if (seen := (last.get("id"), re.sub(r"\d+", "#", line))) not in told:
                    told.add(seen)
                    print(f"[{name}] {line}", file=sys.stderr, flush=True)
            if st in schema.TERMINAL:
                results[name] = {"ok": st == "done", "name": name, "state": st, "rc": last.get("rc")}
                if len(runs) > 1:
                    results[name]["runs"] = len(runs)
                if last.get("notes"):
                    results[name]["notes"] = job_report.start_notes(last)
                if st in ("failed", "outputs_missing") and (notes := job_report.failure_notes(doc)):
                    results[name]["why"] = notes
                    if not as_json:
                        print("\n".join(f"  {line}" for line in notes), file=sys.stderr)
                del pending[name]
        waiting = [name for name, st in pending.items() if st == "pending"]
        if waiting and seconds % 5 == 3:                 # one job at a time: with many jobs, this is a costly question
            name = waiting[seconds // 5 % len(waiting)]
            why = job_report._waits(hub_api.get(f"/v1/why/{name}"))
            if why and (seen := re.sub(r"\d+", "#", why)) not in told:
                told.add(seen)
                print(f"[{name}] waits: {why}", file=sys.stderr, flush=True)
        if pending:
            time.sleep(1.0)
            seconds += 1
    return results


def _cmd_ps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched ps", description="List running, pending, and recent jobs")
    ap.add_argument("-a", "--all", action="store_true", help="Show all jobs including older finished tasks")
    ap.add_argument("--state", default="", help="Filter by state (running, pending, done, failed, cancelled)")
    ap.add_argument("--line", default="", help="Filter by project line")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    snap = hub_api.get("/v1/snapshot")
    tasks = snap.get("tasks") or {}
    latest_att = job_report.latest_attempts(snap)

    rows = []
    for name, t in tasks.items():
        if args.state and t.get("state") != args.state:
            continue
        if args.line and t.get("line") != args.line:
            continue
        rows.append((name, t, latest_att.get(name) or {}))

    order = {"running": 0, "starting": 1, "pending": 2, "failed": 3, "done": 4, "cancelled": 5}
    rows.sort(key=lambda r: (order.get(str(r[1].get("state") or ""), 9), -(r[1].get("submit_ts") or 0)))

    hidden = 0
    if not args.all and not args.state:
        active = [r for r in rows if r[1].get("state") in ("running", "starting", "pending")]
        finished = [r for r in rows if r[1].get("state") not in ("running", "starting", "pending")]
        if len(finished) > 10:
            hidden = len(finished) - 10
            finished = finished[:10]
        rows = active + finished

    if args.json:
        out = [
            {
                "name": n,
                "state": t.get("state"),
                "priority": t.get("priority"),
                "line": t.get("line"),
                "gpu_gib": t.get("gpu_gib"),
                "slot": a.get("slot"),
                "submit_ts": t.get("submit_ts"),
            }
            for n, t, a in rows
        ]
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if not rows:
        print("No jobs in queue. Submit one with:  x-sched run -- python train.py")
        return 0

    print(_paint(f"{'JOB':<30s} {'STATE':<10s} {'SLOT':<18s} {'VRAM':>6s} {'AGE':>6s}", "dim"))
    for n, t, a in rows:
        st = str(t.get("state") or "?")
        slot = str(a.get("slot") or "-") if st in ("running", "starting") or a.get("slot") else "-"
        if len(a.get("slots") or ()) > 1:              # gang job: gpu-node-b/0,1
            slot = str(a["slots"][0]).rsplit("/", 1)[0] + "/" + ",".join(str(x).rsplit("/", 1)[-1] for x in a["slots"])
        vram_val = float(t.get("gpu_gib") or 0.0)
        vram_s = f"{vram_val:.1f}G" if vram_val > 0 else "CPU"
        age_s = _fmt_age(a.get("started_ts") or t.get("submit_ts"))
        name_style = ("bold",) if st in ("running", "starting") else (("dim",) if st in ("done", "cancelled") else ())
        print(f"{_pad(n, 30, *name_style)} {_pad(st, 10, _STATE_COLOR.get(st, ''))} {_pad(slot, 18, 'cyan' if slot != '-' else 'dim')} {vram_s:>6s} {_paint(f'{age_s:>6s}', 'dim')}")
    if hidden:
        print(f"... and {hidden} older finished jobs (pass --all to show)")
    return 0


def _cmd_logs(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched logs", description="View or follow a job's stdout/stderr log")
    ap.add_argument("name", help="Job name")
    ap.add_argument("-n", "--lines", type=int, default=80, help="Number of trailing lines to show (default: 80)")
    ap.add_argument("-f", "--follow", action="store_true", help="Follow log output live")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary for remote nodes")
    args = ap.parse_args(argv)

    doc = hub_api.get(f"/v1/task/{args.name}")
    atts = [a for a in doc.get("attempts") or [] if not job_report._never_ran(a)]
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

    tflag = "-f " if args.follow else ""
    rcmd = f"tail -n {max(1, args.lines)} {tflag}{job_report.remote_quote(log_path)}"
    r = subprocess.run([args.ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_alias, rcmd])
    return int(r.returncode)


def _cmd_cancel(argv: list[str]) -> int:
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


def _cmd_why(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched why", description="Explain why a job is pending, or where and how it is running")
    ap.add_argument("name", help="Job name")
    ap.add_argument("--unpin", action="store_true", help="Also show where the job would fit without its pin")
    ap.add_argument("--json", action="store_true", help="Emit the raw solver explanation as JSON")
    args = ap.parse_args(argv)
    from .kernel import xctl as _xctl
    if args.json and not args.unpin:
        return _xctl.main(["why", args.name])
    doc = hub_api.get(f"/v1/why/{args.name}" + ("?unpin=1" if args.unpin else ""))
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1))
        return 0
    if doc.get("error"):
        print(user_errors.no_job(args.name), file=sys.stderr)
        return 1
    full = hub_api.get(f"/v1/task/{args.name}")
    t = (hub_api.get("/v1/snapshot").get("tasks") or {}).get(args.name) or {}
    st = str(doc.get("state") or t.get("state") or "?")
    need = [f"{float(t['gpu_gib']):g} GiB VRAM" if float(t.get("gpu_gib") or 0) > 0 else "CPU-only", f"{float(t.get('cpu') or 1):g} CPU"]
    if t.get("line"):
        need.append(f"line {t['line']}")
    print(f"{_paint(args.name, 'bold')}  {_paint(st, _STATE_COLOR.get(st, ''), 'bold')}  {_paint(' · '.join(need), 'dim')}")
    if passed := (full["task"].get("hdr") or {}).get("env_vars"):
        print(f"  {_paint('env:', 'dim')} {' '.join(f'{k}={v}' for k, v in passed.items())}")

    atts = full.get("attempts") or []
    if (items := job_report.item_progress(full)) and st != "failed":                # else it is among the reasons below
        print(f"  {_paint('items:', 'dim')} {items}")
    below = list(job_report._failed_on(full).values()) if st in ("failed", "outputs_missing") else []
    below += atts[-1:] if st != "pending" and not items else []
    runs = [a for a in atts if a.get("started_ts") and a not in below and (not items or a.get("state") in ("failed", "lost"))]         # the other workers of an array had nothing left to do
    for said, n in Counter(map(job_report._ended, runs)).items():
        print(f"  {_paint('before' + (f', {n} times' if n > 1 else '') + ':', 'dim')} {said}")
    if st in ("running", "starting") and atts:
        a = atts[-1]
        print(f"  {_paint('placed on', 'dim')} {_paint(str(a.get('slot') or a.get('host')), 'cyan', 'bold')}  "
              f"{_paint('for', 'dim')} {_fmt_age(a.get('started_ts') or a.get('dispatched_ts'))}"
              + (f"  {_paint('in', 'dim')} {a['cwd']}" if a.get("cwd") else ""))
        for line in job_report.start_notes(a):
            print(f"  {_paint('note:', 'yellow')} {line}")
        pr = _why_progress(args.name, str(a.get("host") or ""))
        if pr:
            width = 24
            fill = int(round(width * min(100.0, pr["pct"]) / 100))
            bar = _paint("█" * fill, "green") + _paint("░" * (width - fill), "dim")
            extra = "  ".join(f"{k}={v}" for k, v in list(pr["metrics"].items())[:2])
            print(f"  {_paint('progress ', 'dim')} {bar} {pr['pct']:4.0f}%  {_paint(pr['stage'], 'dim')}  "
                  f"{_paint('ETA', 'dim')} {_fmt_dur(pr['eta_s'])}" + (f"  {_paint(extra, 'dim')}" if extra else ""))
        return 0
    if st in ("done", "failed", "cancelled", "verifying_outputs", "outputs_missing"):
        a = atts[-1] if atts else {}
        where = f" on {a.get('slot') or a.get('host')}" if a else ""
        rc = f" (exit {a.get('rc')})" if a and a.get("rc") not in (None, 0) else ""
        print(f"  finished{where} {_fmt_age(t.get('finished_ts') or a.get('finished_ts'))} ago{rc}" + (f"  {_paint('in', 'dim')} {a['cwd']}" if a.get("cwd") else ""))
        for line in job_report.start_notes(a):
            print(f"  {_paint('note:', 'yellow')} {line}")
        if st == "verifying_outputs":
            err = str(a.get("reason") or "").partition("): ")[2].strip()
            print("  checking the files it declares in # outputs=" + (f". The last check failed, the next one starts within 6 minutes: {err}" if err else ""))
        if copied := job_report.copied_to(full):
            print(f"  {_paint('results:', 'dim')} {copied}")
        if st in ("failed", "outputs_missing"):
            notes = job_report.failure_notes(full)
            for line in notes:
                print(f"  {line}")
            if not job_report.lost_parent(full["task"]) and "portable sync" not in "".join(notes):
                logs = "" if a and job_report._never_ran(a) else f"x-sched logs {args.name}   then   "
                as_sent = (full["task"].get("hdr") or {}).get("code_sha")
                print(f"  {_paint('next:', 'dim')} {logs}x-sched ctl retry {args.name}" + (" for the failed items" if items else "")
                      + (", or after a change to the code, submit it again" if as_sent else ""))
        return 0

    if doc.get("waiting_for"):
        print(f"  {_paint('waiting for', 'yellow')} {job_report._parents(doc)}")
    if doc.get("blocked_reason"):
        print(f"  {_paint('blocked:', 'red')} {doc['blocked_reason']}")
    best_q, best_host, any_fit, shared = None, None, False, ""
    hosts = doc.get("hosts") or []
    hw = max([len(str(r.get("host") or "")) for r in hosts] + [8])
    for r in hosts:
        host = str(r.get("host") or "?")
        fits = [s.split(":", 1)[0] for s in (r.get("slots") or []) if s.endswith("fits now")]
        if r.get("reason"):
            print(f"  {_paint('✗', 'red')} {host:<{hw}s}  {_paint(job_report._node_note(r), 'dim')}")
        elif fits:
            any_fit = True
            more = f" (+{len(fits) - 1} more)" if len(fits) > 1 else ""
            print(f"  {_paint('✓', 'green')} {host:<{hw}s}  fits now on {_paint(fits[0], 'cyan')}{more}")
        else:
            msg, q = job_report._node_note(r), r.get("queue_s")
            shared = shared or r.get("owned_helps") and host
            if q is not None and (best_q is None or q < best_q):
                best_q, best_host = q, host
            print(f"  {_paint('…', 'yellow')} {host:<{hw}s}  {_paint(msg + (f'; a GPU frees in ~{_fmt_dur(q)}' if q is not None else ''), 'dim')}")
    if any_fit:
        print(f"  {_paint('→', 'green')} will be placed on the next scheduling round")
    elif best_q is not None:
        print(f"  {_paint('→', 'yellow')} earliest start ~{_fmt_dur(best_q)} (estimated: when a running job on {best_host} finishes)")
    elif shared:
        print(f"  {_paint('→', 'yellow')} if nobody else works on {shared}, let jobs run next to your own programs: x-sched node add {shared} --slot-mode owned")
    for k in ("pin_warning", "pin_softened", "auto_unpinned", "vram_adjusted", "reserved_slot"):
        if doc.get(k):
            print(f"  {_paint(k.replace('_', ' ') + ':', 'dim')} {doc[k]}")
    if doc.get("auto_excluded"):
        print(f"  {_paint('next:', 'dim')} when you have fixed {' or '.join(sorted(doc['auto_excluded']))}: x-sched ctl retry {args.name}")
    return 0


def _wants_json(argv: list[str]) -> bool:
    if argv[:1] == ["run"]:          # a --json after the job command belongs to the job
        return _run_parser().parse_known_args(argv[1:])[0].json
    return "--json" in argv


def main(argv=None):
    return user_errors.run_guarded(_dispatch, list(sys.argv[1:] if argv is None else argv), wants_json=_wants_json)


def _dispatch(argv: list[str]):
    if not argv or argv[0] in ("-h", "--help"):
        print(_MAIN_HELP)
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"x-sched {__version__}")
        return 0

    cmd, rest = argv[0], argv[1:]
    if cmd not in _ALL_COMMANDS:
        print(f"x-sched: unknown command {cmd!r}\nRun `x-sched --help` for usage.", file=sys.stderr)
        return 2

    if cmd == "demo":
        if "--live" in rest:
            from .lab import live
            return live.main([x for x in rest if x != "--live"])
        from .panel import server
        return server.main(["--demo"] + rest)
    if cmd == "init":
        return _cmd_init(rest)
    if cmd in ("up", "deploy"):
        return _cmd_up(rest)
    if cmd == "down":
        return _cmd_down(rest)
    if cmd == "run":
        return _cmd_run(rest)
    if cmd == "ps":
        return _cmd_ps(rest)
    if cmd == "logs":
        return _cmd_logs(rest)
    if cmd == "cancel":
        return _cmd_cancel(rest)
    if cmd == "why":
        return _cmd_why(rest)
    if cmd == "status":
        return _cmd_status(rest)
    if cmd in ("node", "nodes"):
        return _cmd_node(rest)
    if cmd == "tunnel":
        return _cmd_tunnel(rest)
    if cmd == "render":
        return _cmd_render(rest)
    if cmd == "mcp":
        from . import mcp_server
        return mcp_server.main(rest)
    if cmd == "install-agent":
        return _cmd_install_agent(rest)
    if cmd == "install-skill":
        return _cmd_install_skill(rest)
    if cmd == "panel":
        from .panel import server
        return server.main(rest)
    if cmd == "hub":
        from .kernel import hub
        if not rest:
            raise SystemExit("usage: x-sched hub <hub.json>")
        sys.argv = ["x-sched hub"] + rest
        return hub.main() if hasattr(hub, "main") else hub.serve(rest[0])
    if cmd == "agent":
        from .kernel import agent
        if not rest:
            raise SystemExit("usage: x-sched agent <agent.json>")
        sys.argv = ["x-sched agent"] + rest
        return agent.main() if hasattr(agent, "main") else agent.Agent(rest[0]).main()
    if cmd == "ctl":
        from .kernel import xctl
        return xctl.main(rest)
    if cmd == "guard":
        from .gates import gpu_idle_guard
        return gpu_idle_guard.main(["guard"] + rest)
    if cmd == "audit":
        from .gates import audit
        sys.argv = ["x-sched audit"] + rest
        return audit.main() if hasattr(audit, "main") else 0
    if cmd == "stats":
        from .kernel import runstats
        return runstats.main(rest)
    if cmd == "sim":
        from .sim import cli as sim_cli
        return sim_cli.main(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
