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
from typing import Any, BinaryIO, NamedTuple

from . import __version__
from .client import checks, hub_api, job_command, job_report, job_spec, send_code, user_errors
from .cluster.nodes import add_node
from .kernel import job_env, provenance as prov_mod, schema as schema_mod, workdir as workdir_mod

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
                "headers": {
                    "type": "object",
                    "additionalProperties": {"type": ["string", "number", "boolean"]},
                    "description": "What a script says in lines `# name=value`, for what has no argument here, such as {\"kind\": \"eval\", \"est_h\": 2, "
                                   "\"outputs\": \"results/run1\"}. docs/job-headers.md lists them. Clusters with a strict policy reject jobs without some of them, and say which.",
                },
                "name": {"type": "string", "description": "Optional job name (auto-generated if omitted)."},
                "gpu_gib": {"type": "number", "description": "VRAM per GPU in GiB (0 for CPU-only; default 4.0 for GPU jobs)."},
                "gpus": {"type": "integer", "description": "Number of GPUs on a single host for gang scheduling (default 1)."},
                "cpu_only": {"type": "boolean", "description": "Run as a pure CPU job (gpu_gib=0)."},
                "cpu": {"type": "integer", "description": "CPU cores requested (default 4 for GPU, 1 for CPU-only)."},
                "ram_gib": {"type": "number", "description": "Optional host RAM request in GiB."},
                "node": {"type": "string", "description": "Run only on this node, or on one of several: a,b."},
                "pool": {"type": "string", "description": "Run only in this pool, such as pool:gpu01, or in one of several: a,b. Not together with node."},
                "after": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of parent job names that must finish first.",
                },
                "retries": {"type": "integer", "description": "If the job fails, run it again from the start, up to so many times (default 0: a job runs once)."},
                "line": {"type": "string", "description": "Project line / fair-share group (default: what `# line=` in the script says, or 'default')."},
                "priority": {"type": "integer", "description": "Priority (lower runs first; default: what `# priority=` in the script says, or 5)."},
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
    hub_url, who, key_file = hub_api.resolve_client_config()
    if not os.path.isfile(key_file):
        raise RuntimeError(
            f"x-sched is not initialized yet (missing {key_file}). "
            "Run `x-sched up` first to auto-initialize and start the cluster."
        )
    return hub_api.client(), hub_url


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


class _Script(NamedTuple):
    """The script of a job that run_job makes from `cmd` or `script_path`."""

    tokens: list[str]       # the words that the job is named after
    command: str            # what it runs: `cmd`, or the path of the script
    path: str               # the shell script whose headers count, or ''
    text: str
    by_name: dict           # the header fields in `headers`
    header: dict            # these, and what the headers in `text` say


def _read_script(args: dict[str, Any]) -> _Script:
    """Check `cmd` and `script_path` and read what they name. Raises ValueError."""
    cmd, by_name = str(args.get("cmd") or "").strip(), job_spec.headers_by_name(args.get("headers") or {})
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
        text = p.read_text(encoding="utf-8")
        return _Script([str(p)], str(p), str(p), text, by_name, {**schema_mod.header(text), **by_name})

    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    called, declared = job_command.called_script(tokens, str(args.get("workdir") or "") or _project_dir())
    text = f"{job_command.preamble(declared)}{cmd}\n"
    try:
        header = schema_mod.header(text)
    except ValueError as exc:
        raise ValueError(f"{called}: {exc}" if called else str(exc)) from None
    return _Script(tokens, cmd, called, text, by_name, {**header, **by_name})


def _job_header(args: dict[str, Any], script: _Script) -> tuple[dict[str, Any], int]:
    """The header fields that the arguments ask for, and the number of GPUs."""
    return job_command.job_header(
        script.text,
        script.by_name,
        line=str(args["line"]) if args.get("line") else None,
        priority=int(args["priority"]) if args.get("priority") is not None else None,
        cpu_only=bool(args.get("cpu_only")),
        gpu_gib=args.get("gpu_gib"),
        gpus=args.get("gpus"),
        cpu=args.get("cpu"),
        ram_gib=float(args["ram_gib"]) if args.get("ram_gib") is not None else None,
        exclusive=bool(args.get("exclusive")),
        after=[str(x).strip() for x in args["after"] if str(x).strip()] if args.get("after") else None,
        retries=int(args["retries"]) if args.get("retries") is not None else None,
        pools=job_command.comma_list(str(args["pool"])) if args.get("pool") else None,
        machines=job_command.comma_list(str(args["node"])) if args.get("node") else None,
        code=[str(x).strip() for x in args["code"] if str(x).strip()] if args.get("code") else None,
    )


def _record_submitter(args: dict[str, Any], script_header: dict, header: dict[str, Any]) -> str:
    """Write into `header` which agent and session send the job. Return the name under which it is sent."""
    explicit_issuer = str(args.get("issuer") or "").strip() or None
    agent_arg = str(args.get("agent") or "").strip() or None
    session_arg = str(args.get("session_id") or "").strip() or None
    prov = prov_mod.detect_provenance(
        explicit_issuer=explicit_issuer or script_header.get("issuer_session"),
        agent=agent_arg,
        session_id=session_arg,
        line=header["line"],
    )
    if prov.get("issuer_session"):
        header["issuer_session"] = prov["issuer_session"]
    if prov.get("issuer_label"):
        header["issuer_label"] = prov["issuer_label"]
    via = prov.get("submitted_via") or ""
    header["submitted_via"] = via if via.startswith("card") else "mcp"
    return (
        f"{header['issuer_label']} ({prov_mod.short_session(header['issuer_session'])})"
        if (header.get("issuer_label") and header.get("issuer_session"))
        else (header.get("issuer_label") or "mcp")
    )


def _tool_run_job(args: dict[str, Any]) -> dict[str, Any]:
    script = _read_script(args)
    job_name = str(args.get("name") or "").strip() or job_command.auto_job_name(script.tokens)
    header, gpus = _job_header(args, script)
    wanted = str(args.get("workdir") or "")
    project = "" if wanted or script.header.get("workdir") else _project_dir()
    location, where = job_command.locate({**script.header, **header}, script.text, wanted, project)
    header.update(location)
    if passed := job_env.parse(args.get("env")):
        header["env_vars"] = passed
    actor = _record_submitter(args, script.header, header)

    cli, _ = _hub_client_or_hint()
    task = {"name": job_name, "script": script.text, "header": header}
    warnings = job_command.header_warnings(script.path) + job_command.unread_headers([script.command], wanted or project)
    env_dir = workdir_mod.absolute(wanted or str(script.header.get("workdir") or "") or project)
    warnings += job_command.env_warnings(script.text, env_dir, passed, location.get("dir_files"), {**script.header, **header})
    try:
        checks.ask_gates([task], root=env_dir, actor=actor, say=warnings.append)
    except checks.Rejected as refused:
        return {"ok": False, "name": job_name, "rejected": refused.reasons, "hint": "What is missing goes into `headers`, or into the script as a line `# name=value`.",
                **({"warnings": warnings} if warnings else {})}
    if not location.get("workdir"):
        send_code.ship_code([task], wanted or project, say=warnings.append)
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
        "gpu_gib": header["gpu_gib"],
        "gpus": gpus,
        "cpu": header["cpu"],
        "issuer_session": header.get("issuer_session", ""),
        "issuer_label": header.get("issuer_label", ""),
        "submitted_via": header.get("submitted_via", "mcp"),
        "accepted": res.get("accepted") or [job_name],
        **({"warnings": warnings} if warnings else {}),
    }


def _tool_list_jobs(args: dict[str, Any]) -> dict[str, Any]:
    cli, _ = _hub_client_or_hint()
    rows, left_out = job_report.listed(cli.call("GET", "/v1/snapshot"), state=str(args.get("state") or "").strip(), line=str(args.get("line") or "").strip(),
                                       everything=bool(args.get("include_all")))
    jobs = []
    for name, task, attempt in rows[:min(200, max(1, int(args.get("limit") or 30)))]:
        receipt = attempt.get("receipt") or {}
        jobs.append({
            "name": name,
            "state": task.get("state"),
            "priority": task.get("priority"),
            "line": task.get("line"),
            "gpu_gib": task.get("gpu_gib"),
            "host": attempt.get("host"),
            "slot": attempt.get("slot"),
            "rc": attempt.get("rc"),
            "issuer_session": task.get("issuer_session") or "",
            "issuer_label": task.get("issuer_label") or "",
            "submitted_via": task.get("submitted_via") or "",
            "vram_peak_gib": receipt.get("vram_peak_gib"),
            "gpu_busy_ratio": receipt.get("gpu_busy_ratio"),
        })
    return {"total": len(rows), "shown": len(jobs), "jobs": jobs, **({"older_jobs_left_out": left_out} if left_out else {})}


def _tool_job_logs(args: dict[str, Any]) -> dict[str, Any]:
    name = str(args.get("name") or "").strip()
    if not name:
        raise ValueError("`name` is required.")
    lines_n = min(500, max(1, int(args.get("lines") or 80)))

    cli, _ = _hub_client_or_hint()
    doc = cli.call("GET", f"/v1/task/{name}")
    atts = [a for a in doc.get("attempts") or [] if not job_report.never_ran(a)]
    if not atts:
        return {"name": name, "state": doc["task"].get("state"), "lines": [], "note": "The job has not run on any node.", "problems": job_report.failure_notes(doc)}

    host = str(atts[-1].get("host") or "")
    ssh_alias, log_path = job_report.job_log(name, host)
    found = {"name": name, "host": host, "log_path": log_path, "directory": atts[-1].get("cwd"), "notes": job_report.start_notes(atts[-1])}
    if not ssh_alias:
        if not os.path.isfile(log_path):
            return {**found, "lines": [], "note": "Log file not found yet."}
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        return {**found, "lines": text.splitlines()[-lines_n:]}

    r = subprocess.run(job_report.tail(ssh_alias, log_path, lines_n), capture_output=True, text=True, timeout=15)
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
        "problems": job_report.failure_notes(task_doc),
        **({"items": items} if (items := job_report.item_progress(task_doc)) else {}),
        **({"results": copied} if (copied := job_report.copied_to(task_doc)) else {}),
        "latest_attempt": {
            "id": latest.get("id"),
            "host": latest.get("host"),
            "slot": latest.get("slot"),
            "state": latest.get("state"),
            "rc": latest.get("rc"),
            "reason": latest.get("reason"),
            "directory": latest.get("cwd"),
            "notes": job_report.start_notes(latest),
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
    return add_node(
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
                value = job_command.comma_list(value)
            elif isinstance(value, str) and re.fullmatch(r"\w+(=[^\s,;]*)?", value):                          # not `A=1 B=2`
                value = [value]
            if not isinstance(value, list) or not all(isinstance(x, (str, int, float)) for x in value):
                raise ValueError(f"{name} takes a list of strings" + (', such as ["LR=0.1", "WANDB_API_KEY"]' if name == "env" else ""))
        elif want == "object":
            value = [value] if isinstance(value, str) else value
            if not isinstance(value, dict) and not (isinstance(value, list) and all(isinstance(x, str) for x in value)):
                raise ValueError(f'{name} takes an object, such as {{"kind": "eval", "est_h": 2}}')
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
