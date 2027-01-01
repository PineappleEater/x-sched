"""Zero-dependency stdlib Model Context Protocol (MCP) server for x-sched.

Exposes structured GPU/CPU cluster management tools over stdio JSON-RPC 2.0 so
AI coding agents (Claude Code, Codex, Cursor, Windsurf, Antigravity) can safely
discover nodes, launch training/eval jobs, inspect logs, diagnose pending runs,
and lend/reclaim shared GPUs without fragile bash-string scraping.

Launch via:
  x-sched mcp
  python3 -m x_sched mcp
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, BinaryIO

from . import __version__, user_errors
from .cli import (_auto_job_name, _never_ran, _parse_gib, called_script, copied_to, env_warnings, failure_notes, header_warnings, item_progress,
                  job_log, latest_attempts, locate, remote_quote, start_notes, unread_headers)
from .kernel import cluster as cluster_mod
from .kernel import job_env
from .kernel import provenance as prov_mod
from .kernel import schema as schema_mod
from .kernel import workdir as workdir_mod
from .kernel import xctl as xctl_mod

PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Use x-sched MCP tools to run and monitor GPU/CPU workloads instead of raw `ssh <node> python ...`. "
    "Always pass your coding agent name and session/conversation ID in run_job(agent=..., session_id=...) "
    "when available so the dashboard shows exact agent & session attribution on hover. "
    "Never kill external colleagues' processes on shared servers; use set_gpu_access(state='lent') to yield "
    "a shared GPU cleanly without terminating active jobs."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "cluster_status",
        "description": "Show live cluster nodes, GPUs (free/booked VRAM, state), and queue summary.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "run_job",
        "description": "Submit a shell command or .sh script to the x-sched GPU/CPU cluster. Auto-generates a readable job name if omitted.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "description": "Shell command to run (mutually exclusive with script_path)."},
                "script_path": {"type": "string", "description": "Path to a local .sh script to submit (honors # key=value headers)."},
                "workdir": {"type": "string", "description": "Absolute path of the directory to run in. Default: the project of this session. "
                                                             "The job goes to a node that has this directory, unless you pass `code`."},
                "code": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Files or directories to send with the job, and what the command uses, for nodes without a copy. [\".\"] sends the whole project.",
                },
                "env": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Environment variables for the job: NAME=VALUE, or only NAME for the value that this session has, which keeps a secret out of "
                                   "the conversation. Of the others, the job gets only the active virtual or conda environment.",
                },
                "name": {"type": "string", "description": "Optional job name (auto-generated if omitted)."},
                "gpu_gib": {"type": "number", "description": "VRAM per GPU in GiB (0 for CPU-only; default 4.0 for GPU jobs)."},
                "gpus": {"type": "integer", "description": "Number of GPUs on a single host for gang scheduling (default 1)."},
                "cpu_only": {"type": "boolean", "description": "Run as a pure CPU job (gpu_gib=0)."},
                "cpu": {"type": "integer", "description": "CPU cores requested (default 4 for GPU, 1 for CPU-only)."},
                "ram_gib": {"type": "number", "description": "Optional host RAM request in GiB."},
                "node": {"type": "string", "description": "Run only on this node, or on one of several: a,b."},
                "pool": {"type": "string", "description": "Run only in this pool, such as pool:gpu01. Not together with node."},
                "after": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of parent job names that must finish first.",
                },
                "retries": {"type": "integer", "description": "If the job fails, run it again from the start, up to so many times (default 0: a job runs once)."},
                "line": {"type": "string", "description": "Project line / fair-share group (default 'default')."},
                "priority": {"type": "integer", "description": "Priority (lower runs first; default 5)."},
                "exclusive": {"type": "boolean", "description": "Request exclusive whole-GPU access."},
                "agent": {"type": "string", "description": "Submitting coding agent name (e.g. antigravity, codex, claude-code, opencode, cursor)."},
                "session_id": {"type": "string", "description": "Submitting conversation/session ID (shown on dashboard hover)."},
                "issuer": {"type": "string", "description": "Optional full issuer key (e.g. antigravity:<uuid> or codex:<thread-id>)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "list_jobs",
        "description": "List running, pending, and recent jobs in the cluster queue with slot and receipt summaries.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "description": "Optional state filter (running, pending, done, failed, cancelled).",
                },
                "line": {"type": "string", "description": "Optional project line filter."},
                "include_all": {"type": "boolean", "description": "Include all finished jobs (default false)."},
                "limit": {"type": "integer", "description": "Maximum jobs returned (default 30, max 200)."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "job_logs",
        "description": "Read trailing stdout/stderr log lines for a job (supports both local and remote SSH nodes).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Job name."},
                "lines": {"type": "integer", "description": "Number of trailing lines to return (default 80, max 500)."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "why_job",
        "description": "Explain why a job is pending, which filter blocked each node/slot, or inspect its latest attempt and receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Job name."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "cancel_job",
        "description": "Cancel one or more pending or running jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Job name(s) to cancel.",
                },
                "why": {"type": "string", "description": "Optional cancellation reason."},
            },
            "required": ["names"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_node",
        "description": "Probe a remote SSH host's GPUs/CPU/RAM/workspace and add it to the x-sched cluster (never reads SSH private keys).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "ssh_host": {"type": "string", "description": "SSH host alias or user@host (e.g. gpu01)."},
                "name": {"type": "string", "description": "Optional logical node name (defaults to ssh_host)."},
                "work": {"type": "string", "description": "Optional workspace path on the remote node."},
                "slot_mode": {
                    "type": "string",
                    "enum": ["shared", "owned", "reserve"],
                    "description": "GPU sharing mode (default 'shared' to coexist safely with colleagues).",
                },
                "probe": {"type": "boolean", "description": "Probe hardware over SSH (default true)."},
                "deploy": {"type": "boolean", "description": "Deploy tunnel & remote agent immediately (default true)."},
                "dry_run": {"type": "boolean", "description": "Preview probed hardware and config without writing files."},
            },
            "required": ["ssh_host"],
            "additionalProperties": False,
        },
    },
    {
        "name": "set_gpu_access",
        "description": "Toggle a GPU slot between 'on' (usable), 'lent' (yielded to a colleague), and 'off' without killing active jobs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "description": "Node host name (e.g. gpu01)."},
                "gpu_index": {"type": "string", "description": "GPU index (e.g. '0', '1')."},
                "state": {
                    "type": "string",
                    "enum": ["on", "lent", "off"],
                    "description": "Target access state: on, lent, or off.",
                },
                "note": {"type": "string", "description": "Optional note (e.g. 'colleague deadline')."},
            },
            "required": ["host", "gpu_index", "state"],
            "additionalProperties": False,
        },
    },
]


def _hub_client_or_hint():
    hub_url, who, key_file = xctl_mod.resolve_client_config()
    if not os.path.isfile(key_file):
        raise RuntimeError(
            f"x-sched is not initialized yet (missing {key_file}). "
            "Run `x-sched up` first to auto-initialize and start the cluster."
        )
    return xctl_mod.client(), hub_url


def _tool_cluster_status(_args: dict[str, Any]) -> dict[str, Any]:
    try:
        cli, hub_url = _hub_client_or_hint()
        snap = cli.call("GET", "/v1/snapshot")
    except Exception as exc:  # noqa: BLE001
        return {
            "running": False,
            "error": user_errors.explain(exc) or str(exc),
            "hint": "Start the local cluster with `x-sched up` (auto-initializes ~/.xkernel on first run).",
        }

    run_atts = [a for a in (snap.get("attempts") or {}).values() if a.get("state") in ("starting", "running")]
    nodes_out: dict[str, Any] = {}
    for host, hv in sorted((snap.get("hosts") or {}).items()):
        slots_out = []
        for sid, s in sorted((snap.get("slots") or {}).items()):
            if s.get("host") != host:
                continue
            on = [a for a in run_atts if a.get("slot") == sid or sid in (a.get("slots") or ())]
            booked_vram = round(sum(float((a.get("booked") or {}).get("vram") or 0.0) for a in on), 2)
            slots_out.append({
                "slot": sid,
                "index": s.get("index"),
                "tier": s.get("tier"),
                "vram_gib": s.get("vram"),
                "booked_vram_gib": booked_vram,
                "state": s.get("state"),
                **({"access": s.get("access") or "on"} if s.get("index") is not None else {}),
                **({"note": s["note"]} if s.get("note") else {}),
                "running_jobs": [a.get("task") for a in on],
            })
        nodes_out[host] = {
            "pool": hv.get("pool"),
            "stale": bool(hv.get("stale")),
            "paused": bool(hv.get("paused")),
            "ram_gib": hv.get("ram"),
            "slots": slots_out,
        }
    for host, said in (snap.get("offline") or {}).items():
        nodes_out.setdefault(host, {"stale": True, "slots": []})["offline"] = said

    counts: dict[str, int] = {}
    for t in (snap.get("tasks") or {}).values():
        st = str(t.get("state") or "unknown")
        counts[st] = counts.get(st, 0) + 1

    return {
        "running": True,
        "hub_url": hub_url,
        "solve_ms": snap.get("solve_ms"),
        "nodes": nodes_out,
        "tasks_by_state": counts,
    }


def _project_dir() -> str:
    """The directory of the coding session. Clients start this server there, or name it in CLAUDE_PROJECT_DIR."""
    path = os.environ.get("CLAUDE_PROJECT_DIR") or workdir_mod.here()
    if os.path.realpath(path) in ("/", os.path.realpath(os.path.expanduser("~"))):
        raise ValueError("Cannot tell which project this job belongs to. Pass `workdir`, the absolute path of the directory to run in.")
    return path


def _tool_run_job(args: dict[str, Any]) -> dict[str, Any]:
    cmd = str(args.get("cmd") or "").strip()
    script_path = str(args.get("script_path") or "").strip()
    if bool(cmd) == bool(script_path):
        raise ValueError("Provide exactly one of `cmd` or `script_path`.")

    if script_path:
        p = Path(script_path).expanduser()
        if not p.is_absolute():
            p = Path(workdir_mod.absolute(str(args.get("workdir") or "") or _project_dir())) / p
        if not p.is_file():
            raise ValueError(f"Script file not found: {script_path}")
        if p.suffix == ".py":
            raise ValueError(f"script_path takes a shell script. For {p.name}, pass cmd, such as: python {script_path}")
        called, script_text = str(p), p.read_text(encoding="utf-8")
        parsed_hdr = schema_mod.header(script_text)
        tokens = [str(p)]
    else:
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        called, declared = called_script(tokens, str(args.get("workdir") or "") or _project_dir())
        script_text = "\n".join(["#!/usr/bin/env bash", *declared, "set -euo pipefail", cmd, ""])
        try:
            parsed_hdr = schema_mod.header(script_text)
        except ValueError as exc:
            raise ValueError(f"{called}: {exc}" if called else str(exc)) from None

    job_name = str(args.get("name") or "").strip() or _auto_job_name(tokens)
    cpu_only = bool(args.get("cpu_only"))
    if cpu_only:
        gpu_gib = 0.0
        gpus = 0
    elif args.get("gpu_gib") is not None:
        gpu_gib = _parse_gib(args["gpu_gib"])
        gpus = int(args["gpus"]) if args.get("gpus") is not None else (1 if gpu_gib > 0 else 0)
    elif schema_mod.declares(script_text, "gpu_gib"):
        gpu_gib = float(parsed_hdr["gpu_gib"])
        gpus = int(args["gpus"]) if args.get("gpus") is not None else int(parsed_hdr.get("gpus") or 1) if gpu_gib > 0 else 0
    else:
        gpu_gib = 4.0
        gpus = int(args["gpus"]) if args.get("gpus") is not None else 1

    cpu = schema_mod.submission_cpu(args.get("cpu"), gpu_gib, parsed_hdr)
    hdr: dict[str, Any] = {
        "line": str(args.get("line") or "default"),
        "priority": int(args.get("priority") if args.get("priority") is not None else 5),
        "gpu_gib": gpu_gib,
        "cpu": cpu,
    }
    if gpus > 1:
        hdr["gpus"] = gpus
    if args.get("ram_gib") is not None:
        hdr["host_mem_gib"] = float(args["ram_gib"])
    if args.get("exclusive"):
        hdr["exclusive_gpu"] = "1"
    if args.get("after"):
        hdr["after"] = [str(x).strip() for x in args["after"] if str(x).strip()]
    if args.get("retries") is not None:
        hdr["max_retries"] = max(0, int(args["retries"]))
    if args.get("pool") and args.get("node"):
        raise ValueError("node and pool both say where the job runs. Give one of them")
    if args.get("pool"):
        hdr["pools"] = [str(args["pool"]).strip()]
    elif args.get("node"):
        hdr["machines"] = [x.strip() for x in str(args["node"]).split(",") if x.strip()]
    if args.get("code"):
        hdr["code"] = [str(x).strip() for x in args["code"] if str(x).strip()]
    wanted = str(args.get("workdir") or "")
    project = "" if wanted or parsed_hdr.get("workdir") else _project_dir()
    location, where = locate({**parsed_hdr, **hdr}, script_text, wanted, project)
    hdr.update(location)
    if passed := job_env.parse(args.get("env")):
        hdr["env_vars"] = passed

    explicit_issuer = str(args.get("issuer") or "").strip() or None
    agent_arg = str(args.get("agent") or "").strip() or None
    session_arg = str(args.get("session_id") or "").strip() or None
    prov = prov_mod.detect_provenance(
        explicit_issuer=explicit_issuer or parsed_hdr.get("issuer") or parsed_hdr.get("issuer_session"),
        agent=agent_arg,
        session_id=session_arg,
        line=str(hdr.get("line") or ""),
    )
    if prov.get("issuer_session"):
        hdr["issuer_session"] = prov["issuer_session"]
    if prov.get("issuer_label"):
        hdr["issuer_label"] = prov["issuer_label"]
    via = prov.get("submitted_via") or ""
    hdr["submitted_via"] = via if via.startswith("card") else "mcp"
    actor = (
        f"{hdr['issuer_label']} ({prov_mod.short_session(hdr['issuer_session'])})"
        if (hdr.get("issuer_label") and hdr.get("issuer_session"))
        else (hdr.get("issuer_label") or "mcp")
    )

    cli, _ = _hub_client_or_hint()
    task = {"name": job_name, "script": script_text, "header": hdr}
    warnings = header_warnings(called) + unread_headers([cmd or str(p)], wanted or project)
    warnings += env_warnings(script_text, workdir_mod.absolute(wanted or str(parsed_hdr.get("workdir") or "") or project), passed, location.get("dir_files"), {**parsed_hdr, **hdr})
    if not location.get("workdir"):
        xctl_mod.ship_code([task], wanted or project, say=warnings.append)
    res = cli.call("POST", "/v1/submit", {"tasks": [task], "actor": actor})
    rejected = res.get("rejected") or {}
    if job_name in rejected:
        return {"ok": False, "name": job_name, "rejected": rejected[job_name]}
    if warning := (res.get("warnings") or {}).get(job_name):
        warnings += warning.split(" | ")
    return {
        "ok": True,
        "name": job_name,
        "runs_in": where,
        "gpu_gib": gpu_gib,
        "gpus": gpus,
        "cpu": cpu,
        "issuer_session": hdr.get("issuer_session", ""),
        "issuer_label": hdr.get("issuer_label", ""),
        "submitted_via": hdr.get("submitted_via", "mcp"),
        "accepted": res.get("accepted") or [job_name],
        **({"warnings": warnings} if warnings else {}),
    }


def _tool_list_jobs(args: dict[str, Any]) -> dict[str, Any]:
    cli, _ = _hub_client_or_hint()
    snap = cli.call("GET", "/v1/snapshot")
    state_f = str(args.get("state") or "").strip()
    line_f = str(args.get("line") or "").strip()
    include_all = bool(args.get("include_all"))
    limit = min(200, max(1, int(args.get("limit") or 30)))

    latest_att = latest_attempts(snap)

    rows = []
    for name, t in (snap.get("tasks") or {}).items():
        if state_f and t.get("state") != state_f:
            continue
        if line_f and t.get("line") != line_f:
            continue
        rows.append((name, t, latest_att.get(name) or {}))

    order = {"running": 0, "starting": 1, "pending": 2, "failed": 3, "done": 4, "cancelled": 5}
    rows.sort(key=lambda r: (order.get(str(r[1].get("state") or ""), 9), -(r[1].get("submit_ts") or 0)))

    if not include_all and not state_f:
        active = [r for r in rows if r[1].get("state") in ("running", "starting", "pending")]
        finished = [r for r in rows if r[1].get("state") not in ("running", "starting", "pending")][:10]
        rows = active + finished

    total = len(rows)
    rows = rows[:limit]
    jobs = []
    for n, t, a in rows:
        rcpt = a.get("receipt") or {}
        jobs.append({
            "name": n,
            "state": t.get("state"),
            "priority": t.get("priority"),
            "line": t.get("line"),
            "gpu_gib": t.get("gpu_gib"),
            "host": a.get("host"),
            "slot": a.get("slot"),
            "rc": a.get("rc"),
            "issuer_session": t.get("issuer_session") or "",
            "issuer_label": t.get("issuer_label") or "",
            "submitted_via": t.get("submitted_via") or "",
            "vram_peak_gib": rcpt.get("vram_peak_gib"),
            "gpu_busy_ratio": rcpt.get("gpu_busy_ratio"),
        })
    return {"total": total, "shown": len(jobs), "jobs": jobs}


def _tool_job_logs(args: dict[str, Any]) -> dict[str, Any]:
    name = str(args.get("name") or "").strip()
    if not name:
        raise ValueError("`name` is required.")
    lines_n = min(500, max(1, int(args.get("lines") or 80)))

    cli, _ = _hub_client_or_hint()
    doc = cli.call("GET", f"/v1/task/{name}")
    atts = [a for a in doc.get("attempts") or [] if not _never_ran(a)]
    if not atts:
        return {"name": name, "state": doc["task"].get("state"), "lines": [], "note": "The job has not run on any node.", "problems": failure_notes(doc)}

    host = str(atts[-1].get("host") or "")
    ssh_alias, log_path = job_log(name, host)
    found = {"name": name, "host": host, "log_path": log_path, "directory": atts[-1].get("cwd"), "notes": start_notes(atts[-1])}
    if not ssh_alias:
        if not os.path.isfile(log_path):
            return {**found, "lines": [], "note": "Log file not found yet."}
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        return {**found, "lines": text.splitlines()[-lines_n:]}

    r = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_alias, f"tail -n {lines_n} {remote_quote(log_path)}"],
        capture_output=True, text=True, timeout=15,
    )
    if r.returncode != 0:
        return {**found, "lines": [], "error": (r.stderr or f"ssh rc={r.returncode}").strip()}
    return {**found, "lines": r.stdout.splitlines()}


def _tool_why_job(args: dict[str, Any]) -> dict[str, Any]:
    name = str(args.get("name") or "").strip()
    if not name:
        raise ValueError("`name` is required.")
    cli, _ = _hub_client_or_hint()
    why_doc = cli.call("GET", f"/v1/why/{name}")
    task_doc = cli.call("GET", f"/v1/task/{name}")
    atts = task_doc.get("attempts") or []
    latest = atts[-1] if atts else {}
    return {
        "name": name,
        "state": (task_doc.get("task") or {}).get("state"),
        "why": why_doc,
        "problems": failure_notes(task_doc),
        **({"items": items} if (items := item_progress(task_doc)) else {}),
        **({"results": copied} if (copied := copied_to(task_doc)) else {}),
        "latest_attempt": {
            "id": latest.get("id"),
            "host": latest.get("host"),
            "slot": latest.get("slot"),
            "state": latest.get("state"),
            "rc": latest.get("rc"),
            "reason": latest.get("reason"),
            "directory": latest.get("cwd"),
            "notes": start_notes(latest),
            "receipt": latest.get("receipt"),
        } if latest else None,
    }


def _tool_cancel_job(args: dict[str, Any]) -> dict[str, Any]:
    names = [str(n).strip() for n in (args.get("names") or []) if str(n).strip()]
    if not names:
        raise ValueError("`names` must be a non-empty list of job names.")
    why = str(args.get("why") or "")
    cli, _ = _hub_client_or_hint()
    out, ended, failed = [], [], []
    for n in names:
        try:
            res = cli.call("POST", "/v1/cancel", {"task": n, "why": why, "actor": "mcp"})
            (out if res.get("state") == "cancelled" else ended).append({"name": n, "result": res})
        except urllib.error.HTTPError as exc:                # one wrong name must not keep the others running
            failed.append({"name": n, "error": user_errors.explain(exc) or str(exc)})
    return {"ok": not failed, "cancelled": out, **({"had_already_ended": ended} if ended else {}), **({"failed": failed} if failed else {})}


def _tool_add_node(args: dict[str, Any]) -> dict[str, Any]:
    ssh_host = str(args.get("ssh_host") or "").strip()
    if not ssh_host:
        raise ValueError("`ssh_host` is required.")
    return cluster_mod.add_node_to_cluster(
        ssh_host,
        name=args.get("name"),
        work=args.get("work"),
        slot_mode=str(args.get("slot_mode") or "shared"),
        probe=bool(args.get("probe", True)),
        deploy=bool(args.get("deploy", True)),
        dry_run=bool(args.get("dry_run", False)),
    )


def _tool_set_gpu_access(args: dict[str, Any]) -> dict[str, Any]:
    host = str(args.get("host") or "").strip()
    idx = str(args.get("gpu_index") if args.get("gpu_index") is not None else "").strip()
    state = str(args.get("state") or "").strip().lower()
    if not host or not idx or state not in ("on", "lent", "off"):
        raise ValueError("Required: host, gpu_index, and state in {'on', 'lent', 'off'}.")
    note = str(args.get("note") or "")
    setting = {
        "state": state,
        "note": note,
        "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "by": "mcp",
    }
    cli, _ = _hub_client_or_hint()
    res = cli.call("POST", "/v1/policy", {"gpu_access": {host: {idx: setting}}, "actor": "mcp"})
    return {"ok": True, "host": host, "gpu_index": idx, "state": state, "result": res}


_TOOL_DISPATCH = {
    "cluster_status": _tool_cluster_status,
    "run_job": _tool_run_job,
    "list_jobs": _tool_list_jobs,
    "job_logs": _tool_job_logs,
    "why_job": _tool_why_job,
    "cancel_job": _tool_cancel_job,
    "add_node": _tool_add_node,
    "set_gpu_access": _tool_set_gpu_access,
}


def _arguments(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a call as the tool expects them. Raises ValueError.

    Clients do not check them, and agents often send `"true"`, one text instead of a list, or `""` for what they leave out. That is fine as
    long as it has one meaning. What is ignored, such as `gpu_mem`, or misread gives a job that is not the one that was asked for."""
    known, out = next(t for t in TOOLS if t["name"] == tool)["inputSchema"]["properties"], {}
    for name, value in args.items():
        if name not in known:
            like = difflib.get_close_matches(name, known, 1, 0.5)
            raise ValueError(f"{tool} has no argument {name}." + (f" Did you mean {like[0]}?" if like else "") + f" It takes: {', '.join(known) or 'none'}")
        want = known[name].get("type")
        if value is None or value == "" or value == {}:
            continue
        if want == "array":
            if name == "env" and isinstance(value, dict):
                value = [k if v is None else f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in value.items()]
            elif isinstance(value, str) and name != "env":
                value = [x.strip() for x in value.split(",") if x.strip()]
            elif isinstance(value, str) and re.fullmatch(r"\w+(=[^\s,;]*)?", value):                          # not `A=1 B=2`
                value = [value]
            if not isinstance(value, list) or not all(isinstance(x, (str, int, float)) for x in value):
                raise ValueError(f"{name} takes a list of strings" + (', such as ["LR=0.1", "WANDB_API_KEY"]' if name == "env" else ""))
        elif want == "boolean" and not isinstance(value, bool):
            if str(value).lower() not in ("true", "false", "1", "0"):
                raise ValueError(f"{name} takes true or false, not {json.dumps(value, ensure_ascii=False)}")
            value = str(value).lower() in ("true", "1")
        elif isinstance(value, (list, dict)):
            raise ValueError(f"{name} takes one {'text' if want == 'string' else 'number'}, not {json.dumps(value, ensure_ascii=False)[:80]}")
        out[name] = value
    return out


def handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # JSON-RPC notifications have no id -> no reply
    if req_id is None and method and str(method).startswith("notifications/"):
        return None

    def ok(result: Any) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return ok({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "x-sched", "version": __version__},
            "instructions": SERVER_INSTRUCTIONS,
        })
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        fn = _TOOL_DISPATCH.get(str(tname))
        if fn is None:
            return err(-32602, f"Unknown tool: {tname!r}")
        try:
            res = fn(_arguments(str(tname), targs))
            is_err = isinstance(res, dict) and res.get("ok") is False
            return ok({
                "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False, indent=2)}],
                "isError": is_err,
            })
        except (Exception, SystemExit) as exc:  # noqa: BLE001 - helpers shared with the CLI exit on bad input
            return ok({
                "content": [{"type": "text", "text": json.dumps({"ok": False, "error": user_errors.explain(exc) or str(exc)}, ensure_ascii=False, indent=2)}],
                "isError": True,
            })
    return err(-32601, f"Method not found: {method!r}")


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    """Read one JSON-RPC message (supports both Content-Length framing and newline-delimited JSON).
    Returns (parsed_dict_or_None_on_EOF, was_framed)."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{"):
            return json.loads(stripped.decode("utf-8")), False
        # Header-framed (Content-Length: N)
        headers: dict[str, str] = {}
        cur = line
        while cur and cur.strip():
            k, _, v = cur.decode("ascii", errors="ignore").partition(":")
            headers[k.strip().lower()] = v.strip()
            cur = stream.readline()
        length = int(headers.get("content-length") or 0)
        if length <= 0:
            return None, True
        body = stream.read(length)
        if not body:
            return None, True
        return json.loads(body.decode("utf-8")), True


def _write_message(stream: BinaryIO, payload: dict[str, Any], framed: bool) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8", "backslashreplace")
    if framed:
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(in_stream: BinaryIO | None = None, out_stream: BinaryIO | None = None) -> int:
    """Run the MCP stdio loop until EOF."""
    inp = in_stream or sys.stdin.buffer
    out = out_stream or sys.stdout.buffer
    while True:
        try:
            msg, framed = _read_message(inp)
        except (ValueError, UnicodeDecodeError) as exc:
            _write_message(out, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}, False)
            continue
        if msg is None:
            return 0
        resp = handle_request(msg)
        if resp is not None:
            _write_message(out, resp, framed)


def main(argv: list[str] | None = None) -> int:
    if argv and argv[0] in ("-h", "--help"):
        sys.stderr.write(
            "x-sched mcp — Start the stdlib MCP (Model Context Protocol) server over stdio.\n"
            "Configure in Claude Code / Codex / Cursor via:  x-sched install-agent --claude --codex --cursor\n"
        )
        return 0
    return serve_stdio()
