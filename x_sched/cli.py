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
import contextlib
import itertools
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path

from . import __version__
from .kernel import cluster as cluster_mod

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


def _parse_gib(raw: str | float | int | None) -> float:
    """Parse human-friendly memory sizes like '12', '12G', '12GiB', '4096M' -> GiB float."""
    if raw is None:
        return 0.0
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().lower()
    if not s:
        return 0.0
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(g|gb|gib|m|mb|mib)?", s)
    if not m:
        raise SystemExit(f"invalid size {raw!r}: expected e.g. 12, 12G, 16GiB, or 4096M")
    val = float(m.group(1))
    unit = m.group(2) or "g"
    if unit.startswith("m"):
        return round(val / 1024.0, 3)
    return val


def _job_stem(tokens: list[str]) -> str:
    """Derive a readable short name from command tokens or a script path."""
    skip = {"python", "python3", "bash", "sh", "env", "uv", "run", "torchrun", "accelerate", "launch", "deepspeed"}
    pick = ""
    for tok in tokens:
        t = tok.strip()
        if not t or t.startswith("-") or "=" in t:
            continue
        base = os.path.basename(t)
        stem = os.path.splitext(base)[0]
        if base.lower() in skip or stem.lower() in skip:
            continue
        pick = stem
        break
    if not pick and tokens:
        pick = os.path.splitext(os.path.basename(tokens[0]))[0]
    return re.sub(r"[^a-zA-Z0-9]+", "-", pick).strip("-").lower()[:28] or "job"


def _auto_job_name(tokens: list[str]) -> str:
    return f"{_job_stem(tokens)}-{secrets.token_hex(2)}"


def _fmt_hw(node: dict) -> str:
    """The hardware that x-sched uses on a node, from its entry in cluster.json."""
    hw = dict(gpus=[g if isinstance(g, dict) else {} for g in (node.get("gpus") or {}).values()], cpus=node.get("cpu"), ram_gib=node.get("ram_gib"))
    parts: list[str] = []
    gpus = hw["gpus"]
    if gpus:
        first_name = gpus[0].get("name", "GPU")
        first_gib = gpus[0].get("total_gib")
        gib_s = f" {int(round(first_gib))}GB" if first_gib else ""
        parts.append(f"{len(gpus)}x {first_name}{gib_s}")
    else:
        parts.append("CPU-only")
    if hw.get("cpus"):
        parts.append(f"{hw['cpus']} CPU")
    if hw.get("ram_gib"):
        parts.append(f"{hw['ram_gib']:.0f} GiB RAM")
    return ", ".join(parts)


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


def _next_steps(cluster_file: Path) -> list[str]:
    """What to run after `up`. Other terminals find a cluster outside ~/.xkernel only with its settings."""
    settings = f"source {shlex.quote(str(cluster_file.parent / 'env.sh'))}    # in every terminal where you use this cluster"
    return [*([settings] if cluster_mod.config_arg(cluster_file) else []), "x-sched run -- python train.py", "x-sched ps"]


def _cmd_init(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched init", description="Scaffold cluster.json & compile HMAC keys/configs")
    ap.add_argument("target", nargs="?", default="~/.xkernel", help="Target directory or path to cluster.json (default: ~/.xkernel)")
    ap.add_argument("--host", default="workstation", help="Primary Hub/workstation host name")
    ap.add_argument("--nodes", default="", help="Optional comma-separated remote SSH node names (e.g. gpu01,gpu02)")
    ap.add_argument("--port", type=int, default=None, help="Hub listen port (default: 18800, or the next free one)")
    ap.add_argument("--panel-port", type=int, default=None, help="Web dashboard listen port (default: 8791, or the next free one)")
    ap.add_argument("--work", default="~/workspace", help="Workspace of this machine, for the code of jobs from other machines (default: ~/workspace)")
    ap.add_argument("--name", default="my-lab", help="Cluster name")
    ap.add_argument(
        "--policy-profile",
        choices=("default", "open", "warn", "strict-lab"),
        default="default",
        help="Submission policy profile: default/open (permissive), warn, or strict-lab (enforce all gates)",
    )
    ap.add_argument(
        "--gate-mode",
        choices=("warn", "enforce", "off"),
        default=None,
        help="Optional perf_gate_mode override (backward-compatible with --policy-profile)",
    )
    ap.add_argument("--no-probe", action="store_true", help="Do not look for GPUs, CPUs and memory on the nodes")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    raw_target = Path(args.target).expanduser()
    if raw_target.suffix == ".json":
        cluster_file = raw_target.resolve()
        state_dir = cluster_file.parent
    else:
        state_dir = raw_target.resolve()
        cluster_file = state_dir / "cluster.json"
    if cluster_file.exists():
        conf = cluster_mod.config_arg(cluster_file)
        error = (f"{cluster_file} already exists. Edit it and run `x-sched up{conf.replace(' --config', '')}`, or add a machine with "
                 f"`x-sched node add HOST{conf}`. To start over, move the file away first.")
        print(json.dumps(dict(ok=False, error=error), ensure_ascii=False, indent=2) if args.json else error, file=sys.stdout if args.json else sys.stderr)
        return 1

    extra_nodes = [n.strip() for n in args.nodes.split(",") if n.strip() and n.strip() != args.host]
    doc = cluster_mod.scaffold_cluster_doc(
        host=args.host,
        nodes=extra_nodes,
        work=args.work,
        port=cluster_mod.free_port(18800) if args.port is None else args.port,
        panel_port=cluster_mod.free_port(8791) if args.panel_port is None else args.panel_port,
        state_dir=str(state_dir),
        cluster_name=args.name,
        policy_profile=args.policy_profile,
        gate_mode=args.gate_mode,
    )
    unknown, notes = ({}, {}) if args.no_probe else cluster_mod.probe_nodes(doc, ssh_bin=args.ssh_bin)
    cluster_file.parent.mkdir(parents=True, exist_ok=True)
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = cluster_mod.render_cluster(cluster_file)
    conf = cluster_mod.config_arg(cluster_file)
    payload = {
        "ok": True,
        "initialized": str(state_dir),
        "cluster_json": str(cluster_file),
        "env_sh": rendered["env_sh"],
        "xctl_json": rendered.get("xctl_json", str(state_dir / "xctl.json")),
        "policy_profile": rendered["policy_profile"],
        "perf_gate_mode": rendered["perf_gate_mode"],
        "pin_gate_mode": rendered["pin_gate_mode"],
        "unreachable": unknown,
        "warnings": [f"{name}: {said}" for name, said in notes.items()] + rendered["warnings"],
        "next_steps": [f"x-sched up{conf.replace(' --config', '')}", *_next_steps(cluster_file)],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Initialized x-sched cluster in {state_dir}")
        print(f"  Config:  {cluster_file}")
        print(f"  Profile: {rendered['policy_profile']} (perf_gate={rendered['perf_gate_mode']}, pin_gate={rendered['pin_gate_mode']})")
        for name, node in doc["nodes"].items():
            if name in unknown:
                print(f"  {name}: could not look at its hardware ({unknown[name]}). When SSH works, run: x-sched node add {name}{conf}", file=sys.stderr)
            elif not args.no_probe:
                print(f"  {name}: {_fmt_hw(node)}")
        for w in payload["warnings"]:
            print(f"  Warning: {w}", file=sys.stderr)
        print("Next:", *payload["next_steps"], sep="\n  ")
    return 0


def _cmd_up(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched up", description="Start Hub, Panel, SSH tunnels & Agents (auto-initializes on first run)")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json; auto-created if missing)")
    ap.add_argument("--dry-run", action="store_true", help="Validate & preview compilation without starting processes")
    ap.add_argument("--local-only", action="store_true", help="Start only local Hub/Panel/Agents (skip SSH tunnels & remote nodes)")
    ap.add_argument("--no-panel", action="store_true", help="Do not start the Web Dashboard")
    ap.add_argument("--no-guard", action="store_true", help="Disable periodic GPU idle checks (also XK_AUTO_GUARD=0)")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary to use for tunnels & remote bootstrap")
    ap.add_argument("--wait", type=float, default=15.0, help="Seconds to wait at most until all nodes report (default: 15)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    cfg_target = args.config
    auto_created = False
    if not args.dry_run:
        found = cluster_mod.find_cluster_config(cfg_target)
        if found is None and (cfg_target is None or not Path(cfg_target).expanduser().is_file()):
            cfg_target, auto_created = cluster_mod.ensure_default_cluster(cfg_target)

    res = cluster_mod.deploy_cluster(
        cfg_target,
        dry_run=args.dry_run,
        local_only=args.local_only,
        start_panel=not args.no_panel,
        ssh_bin=args.ssh_bin,
        wait_s=args.wait,
    )
    if not args.dry_run and res.get("ok") and res.get("hub") and res.get("state_dir"):
        from .gates import auto_guard
        try:
            res["guard"] = auto_guard.ensure(res, disabled=args.no_guard)
        except (ImportError, OSError, ValueError) as exc:
            res["guard"] = {"status": "error", "error": str(exc)}
    if auto_created:
        res["auto_initialized"] = True
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        if args.dry_run:
            print(f"Dry-run OK: {res.get('cluster_config')}")
            print(f"  Hosts: {', '.join(res.get('hosts') or [])}")
            return 0 if res.get("ok") else 1
        if res.get("error"):
            print(f"x-sched did not start: {res['error']}", file=sys.stderr)
            return 1
        mark = "OK" if res.get("ok") else "WARN"
        note = " (auto-initialized ~/.xkernel)" if auto_created else ""
        print(f"[{mark}] x-sched is up{note}")
        hub_info = res.get("hub") or {}
        print(f"  Hub:       {hub_info.get('url', 'http://127.0.0.1:18800')} ({hub_info.get('status', 'up')})")
        panel_info = res.get("panel") or {}
        if panel_info.get("url"):
            print(f"  Dashboard: {panel_info['url']} ({panel_info.get('status', 'up')})")
        elif panel_info.get("error"):
            print(f"  Dashboard: not started: {panel_info['error']}", file=sys.stderr)
        if guard := res.get("guard"):
            print(f"  GPU guard: {guard.get('error') or guard['status']}")
        online = res.get("nodes_online") or []
        pending = res.get("nodes_pending") or []
        if online:
            print(f"  Online:    {', '.join(online)}")
        offline = res.get("offline") or {}
        if waiting := [h for h in pending if h not in offline]:
            print(f"  Pending:   {', '.join(waiting)} (started, but not heard from yet; look again with `x-sched status`)")
        for h in offline:
            print(f"  Offline:   {h}: {offline[h]}")
        for w in res.get("warnings") or []:
            print(f"  Warning: {w}", file=sys.stderr)
        print("Next:", *_next_steps(Path(res["cluster_config"])), sep="\n  ")
    return 0 if res.get("ok") else 1


def _cmd_down(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched down", description="Stop local Panel, Agents, SSH tunnels, and Hub cleanly")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)
    res = cluster_mod.stop_cluster(args.config)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif res.get("error"):
        print(f"x-sched did not stop: {res['error']}", file=sys.stderr)
    else:
        svcs = [s["service"] for s in (res.get("stopped") or []) if s.get("status") == "stopped"]
        print(f"Stopped x-sched ({', '.join(svcs) or 'no running local services'}; detached jobs kept running)")
    return 0 if res["ok"] else 1


def _words(tokens: list[str]) -> list[str]:
    """The words of a command. It may be one text, as in `x-sched run -- "bash job.sh | tee log.txt"`."""
    try:
        return shlex.split(tokens[0]) or tokens if len(tokens) == 1 else tokens
    except ValueError:
        return tokens[0].split()


def _script_in(tokens: list[str]) -> str:
    """The script that a command like `./job.sh 3` or `bash -x job.sh 3` runs, or ''."""
    words = iter(tokens if tokens[0].endswith(".sh") else tokens[1:] if re.search(r"(^|/)(ba|z|da)?sh$", tokens[0]) else [])
    for word in words:
        if re.fullmatch(r"[-+]\w*[oO]|--(rc|init-)file", word):           # has a value, as in `bash -eo pipefail job.sh`
            next(words, "")
        elif re.fullmatch(r"-\w*c", word):                               # `bash -c` runs a text
            break
        elif not word.startswith(("-", "+")):
            return word if word.endswith(".sh") else ""
    return ""


def called_script(tokens: list[str], directory: str = "") -> tuple[str, list[str]]:
    """The script that a command runs, and the lines in it that set a header. `bash job.sh 3` and `./job.sh 3` follow them too."""
    from .kernel import schema, workdir

    name = _script_in(_words(tokens)) if tokens else ""
    path = os.path.join(workdir.absolute(directory), name) if name else ""
    return (path, schema.header_lines(Path(path).read_text(encoding="utf-8", errors="replace"))) if os.path.isfile(path) else ("", [])


def _run_parser() -> argparse.ArgumentParser:
    from .kernel.xctl import Several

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
    ap.add_argument("--code", action=Several, default="", metavar="PATHS",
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
    where.add_argument("--node", "--host", dest="node", action=Several, default="", help="Run only on this node, or on one of a,b")
    where.add_argument("--pool", action=Several, default="", help="Run only in this storage/compute pool, or in one of a,b")
    ap.add_argument("--after", action=Several, default="", help="Comma-separated job names that must finish first")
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
    from .kernel import xctl as _xctl

    script_file = os.path.join(workdir.absolute(args.workdir), tokens[0]) if len(tokens) == 1 and tokens[0].endswith(".sh") else ""
    is_script = os.path.isfile(script_file)
    if script_file and not is_script and os.path.isdir(os.path.dirname(script_file)) and os.path.isfile(tokens[0]):
        ap.error(f"{args.workdir} has no {tokens[0]}. With -C, the paths in a command start in that directory.")
    called, declared = ("", []) if is_script else called_script(tokens, args.workdir)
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
        gpu_gib = _parse_gib(args.gpu)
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
        hdr["host_mem_gib"] = _parse_gib(args.ram)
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
        location, where = locate({**parsed_hdr, **hdr}, script_text, args.workdir, ask_hub=not args.dry_run)
    except ValueError as exc:
        ap.error(str(exc))
    hdr.update(location)
    try:
        if passed := job_env.parse(args.env):
            hdr["env_vars"] = passed
    except ValueError as exc:
        ap.error(str(exc))
    notes = header_warnings(script_file if is_script else called) + unread_headers(tokens, args.workdir)
    notes += env_warnings(script_text, workdir.absolute(args.workdir or str(parsed_hdr.get("workdir") or "")), passed, location.get("dir_files"), {**parsed_hdr, **hdr})

    from .kernel import provenance as _prov
    explicit_issuer = args.issuer.strip() or (_prov.format_session_key(args.agent, args.session) if (args.agent or args.session) else "")
    if explicit_issuer:
        hdr["issuer"] = explicit_issuer

    if args.sweep:
        from .sweep import plan
        try:
            rows = plan(args.sweep, tokens, name or _job_stem(tokens), script_text if is_script else None,
                        workdir=workdir.absolute(chosen) if (chosen := args.workdir or parsed_hdr.get("workdir")) else "")
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        configs = {job: path for job, path, _ in rows}
        tasks = [{"name": job, "script": preamble + text, "header": {**hdr, **_xctl.sweep_input(location, path)}} for job, path, text in rows]
    else:
        job_name = name or _auto_job_name(tokens)
        tasks = [{"name": job_name, "script": script_text, "header": hdr}]
    prov_actor = _xctl.stamp_provenance(tasks, explicit_issuer=explicit_issuer or None)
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
        _xctl.ship_code(tasks, args.workdir or None)
    res = _xctl.post("/v1/submit", {"tasks": tasks}, actor=prov_actor)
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


def locate(header: dict, script: str, directory: str = "", project: str = "", ask_hub: bool = True) -> tuple[dict, str]:
    """Decide where a job from `x-sched run` runs. Return its header fields and a line for the user.

    It runs in `directory`, or in `project`, by default the current directory. Its code goes along, so that other nodes can run it in
    a copy, if `--code` says so. If it declares files that the Hub has to find, or comes after a job that does, the whole project does."""
    from .kernel import workdir, xctl

    tied, parent = workdir.workspace_headers(header), ""
    chosen = bool(directory or header.get("workdir"))
    if ask_hub and not chosen and not tied:
        parent = next(iter(xctl.parent_outputs(header.get("after") or ())), "")
    fields = xctl.run_location(header, directory or ("" if chosen else project), script, send="code" in tied or not chosen and bool(tied or parent))
    env = f"  (environment: {workdir.tilde(fields['venv'][0])})" if fields.get("venv") else ""
    if fields.get("workdir"):
        return fields, workdir.tilde(fields["workdir"][0]) + env
    where = f"{workdir.tilde(workdir.absolute(directory or project))} on this machine, or a copy on another node"
    if "code" not in tied:
        fields["code"] = ["."]
        where += f". The project goes along because {f'{parent} declares # outputs=' if parent else f'of # {tied[0]}='}"
    return fields, where + env


def header_warnings(path: str) -> list[str]:
    """Which comments in the script of a job look like headers and are none. `path` is '' for a command without a script."""
    from .kernel import schema

    found = schema.misspelled(Path(path).read_text(encoding="utf-8", errors="replace")) if path else {}
    return [f"`# {said}=` in {os.path.basename(path)} is not a header of x-sched, so it has no effect. Did you mean `# {meant}=`?" for said, meant in found.items()]


_FILE_TOOLS = frozenset("cat chmod cp diff echo git grep head less ln ls mv printf rm rsync scp sed tail tar touch wc zip".split())


def _python_script(command: str, directory: str) -> str:
    """The path of the first Python script that a command runs, not one that it only copies or prints. '' if there is none."""
    lex, part = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True), []
    lex.whitespace_split, lex.commenters = True, ""
    try:
        words = [*lex, ";"]
    except ValueError:                                                   # a quote that does not end
        return ""
    for word in words:
        if word.strip("();<>|&"):
            part += [word] if part or not re.match(r"\w+=", word) else []
            continue
        if part[:1] == ["cd"]:
            directory = os.path.join(directory, *part[1:2])
        elif part and os.path.basename(part[0]) not in _FILE_TOOLS:
            if path := next((p for p in (os.path.join(directory, w) for w in part if w.endswith(".py")) if os.path.isfile(p)), ""):
                return path
        part = []
    return ""


def unread_headers(tokens: list[str], directory: str = "") -> list[str]:
    """A note if the command runs a Python script that begins with headers. Only those of shell scripts are read."""
    from .kernel import schema, workdir

    path = _python_script(tokens[0] if len(tokens) == 1 else shlex.join(tokens), workdir.absolute(directory))
    if not path:
        return []
    begin = itertools.takewhile(lambda line: not line.strip() or line.lstrip().startswith("#"), Path(path).read_text(encoding="utf-8", errors="replace").splitlines())
    found, name = [f"`{' '.join(line.split())}`" for line in schema.header_lines("\n".join(begin))], os.path.basename(path)
    return [f"x-sched reads headers only from .sh scripts, so {', '.join(found[:3])} in {name} {'has' if len(found) == 1 else 'have'} no effect. "
            f"Write {'it' if len(found) == 1 else 'them'} into a .sh script that runs {name}, and submit that"] if found else []


def env_warnings(script: str, directory: str, passed: dict, files=None, header=()) -> list[str]:
    """Which variables of this shell a job would use and does not get. `files`: what its command uses, relative to `directory`.
    `header`: may limit the job to certain `machines` or `pools`."""
    from .kernel import job_env, schema, xctl

    if files is None:
        files = xctl.dir_files(script, directory).get("dir_files") or {}
    shell, other = [script], []
    for name in files:
        (shell if name.endswith(".sh") else other).append(Path(directory, name).read_text(encoding="utf-8", errors="replace"))
    state, known, header = Path(os.environ.get("XK_STATE_DIR", "~/.xkernel")).expanduser(), {"nodes": {}, "pools_of_host": {}}, dict(header or ())
    for path, key in ((cluster_mod.find_cluster_config(), "nodes"), (state / "hub.json", "pools_of_host")):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            known[key] = json.loads(path.read_text(encoding="utf-8")).get(key) or {}
    nodes, pools = known.values()
    machines, only = header.get("machines"), pools and schema.norm_pools(header.get("pools"), pools)
    remote = {bool((n or {}).get("ssh")) for name, n in nodes.items() if (not machines or name in machines) and (not only or set(only).intersection(schema.norm_pools([name], pools)))}
    return job_env.notes("\n".join(shell), "\n".join(other), passed, state / "agent-env.json", True in remote, False in remote)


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
    from .kernel import schema, xctl

    pending = dict.fromkeys(names, "")
    results, told, seconds = {}, set(), 0
    while pending:
        for name in list(pending):
            doc = xctl.get(f"/v1/task/{name}")
            st = str((doc.get("task") or {}).get("state") or "unknown")
            attempts = doc.get("attempts") or []
            last = attempts[-1] if attempts else {}
            runs = [a for a in attempts if a.get("started_ts")]
            for a in () if as_json else runs[:-1] if st in schema.TERMINAL else runs:
                if a.get("state") in ("failed", "lost", "preempted") and a["id"] not in told:
                    told.add(a["id"])
                    print(f"[{name}] {_ended(a)}. It runs again", file=sys.stderr, flush=True)
            now = "starting" if st == "running" and not last.get("started_ts") else st           # a node without its directory hands it back
            now += f" on {last['slot']}" if last.get("slot") and st != "pending" else ""
            if now != pending[name] and not as_json:
                print(f"[{name}] {now}", flush=True)
            pending[name] = now
            for line in () if as_json else start_notes(last):
                if (seen := (last.get("id"), re.sub(r"\d+", "#", line))) not in told:
                    told.add(seen)
                    print(f"[{name}] {line}", file=sys.stderr, flush=True)
            if st in schema.TERMINAL:
                results[name] = {"ok": st == "done", "name": name, "state": st, "rc": last.get("rc")}
                if len(runs) > 1:
                    results[name]["runs"] = len(runs)
                if last.get("notes"):
                    results[name]["notes"] = start_notes(last)
                if st in ("failed", "outputs_missing") and (notes := failure_notes(doc)):
                    results[name]["why"] = notes
                    if not as_json:
                        print("\n".join(f"  {line}" for line in notes), file=sys.stderr)
                del pending[name]
        waiting = [name for name, st in pending.items() if st == "pending"]
        if waiting and seconds % 5 == 3:                 # one job at a time: with many jobs, this is a costly question
            name = waiting[seconds // 5 % len(waiting)]
            why = _waits(xctl.get(f"/v1/why/{name}"))
            if why and (seen := re.sub(r"\d+", "#", why)) not in told:
                told.add(seen)
                print(f"[{name}] waits: {why}", file=sys.stderr, flush=True)
        if pending:
            time.sleep(1.0)
            seconds += 1
    return results


def latest_attempts(snap: dict) -> dict[str, dict]:
    """{job: its last attempt}. One of an earlier job with the same name does not count."""
    tasks, latest = snap.get("tasks") or {}, {}
    for a in (snap.get("attempts") or {}).values():
        name = a.get("task")
        if (a.get("dispatched_ts") or 0) >= ((tasks.get(name) or {}).get("submit_ts") or 0) and (a.get("started_ts") or 0) >= (latest.get(name, {}).get("started_ts") or 0):
            latest[name] = a
    return latest


def _cmd_ps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched ps", description="List running, pending, and recent jobs")
    ap.add_argument("-a", "--all", action="store_true", help="Show all jobs including older finished tasks")
    ap.add_argument("--state", default="", help="Filter by state (running, pending, done, failed, cancelled)")
    ap.add_argument("--line", default="", help="Filter by project line")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    from .kernel import xctl as _xctl
    snap = _xctl.get("/v1/snapshot")
    tasks = snap.get("tasks") or {}
    latest_att = latest_attempts(snap)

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


def job_log(name: str, host: str) -> tuple[str, str]:
    """Return (SSH alias, log path) of a job on a node. The alias is empty for this machine; a remote path may start with ~/."""
    state_dir = Path(os.environ.get("XK_STATE_DIR", "~/.xkernel")).expanduser()
    root = alias = ""
    try:
        root = str(json.loads((state_dir / f"agent-{host}.json").read_text(encoding="utf-8")).get("root") or "")
    except (OSError, ValueError):
        pass
    try:
        node = json.loads(cluster_mod.find_cluster_config().read_text(encoding="utf-8"))["nodes"][host] or {}
        alias, root = str(node.get("ssh") or ""), root or str(node.get("root") or "")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    path = f"{(root or str(state_dir / 'agents' / host)).rstrip('/')}/logs/{name}.log"
    return alias, path if alias else os.path.expanduser(path)


def remote_quote(path: str) -> str:
    """Quote a path for a remote shell, which still has to expand a leading ~/."""
    return "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def _never_ran(attempt: dict) -> bool:
    """True if the agent sent the job back before starting it, so there is no log."""
    return attempt.get("state") == "lost" and str(attempt.get("reason") or "").startswith(_NOT_STARTED)


def lost_parent(task: dict) -> str:
    """The job whose failure kept this one from starting, or ''."""
    reason = str((task.get("status") or {}).get("last_transition_reason") or "")
    return reason.removeprefix("after:") if task.get("state") == "failed" and reason.startswith("after:") else ""


def _failed_on(doc: dict) -> dict[str, dict]:
    """The last run of a job that failed on each node."""
    return {str(a.get("host") or "?"): a for a in doc.get("attempts") or [] if a.get("reason") and a.get("state") in ("lost", "failed")}


def failure_notes(doc: dict) -> list[str]:
    """Say what went wrong with a job, one line per node, from its /v1/task document."""
    reasons = {**(((doc.get("task") or {}).get("status") or {}).get("excluded") or {}), **{host: str(a["reason"]) for host, a in _failed_on(doc).items()}}
    lines, retry = [f"{host}: {_humanize_reason(r)}" for host, r in sorted(reasons.items())], f"x-sched ctl retry {(doc.get('task') or {}).get('id') or 'JOB'}"
    lines += [item_progress(doc)] if any(row["state"] == "failed" for row in doc.get("items") or ()) else []
    if reasons and all("workdir missing on host" in r for r in reasons.values()):
        lines.append(f"No node that can run this job has the project. Copy it to one, then: {retry}. Or send it with the job: "
                     "repeat your x-sched run command with --code .")
    if any("code snapshot would replace" in r for r in reasons.values()):
        lines.append(f"A job or somebody else wrote these files. Move them away, then: {retry}. If jobs write them, "
                     "do not send them: let Git ignore them, or name what to send in --code instead of the whole project, or add them to "
                     "code_exclude in cluster.json. If x-sched may overwrite that workspace, set code_sync: true for the node.")
    task = doc.get("task") or {}
    if task.get("state") == "outputs_missing":
        lines.append(f"# outputs=: {((task.get('status') or {}).get('sync') or {}).get('detail') or 'they were not found'}")
    if (task.get("status") or {}).get("last_transition_reason") == "family_hold" and len(doc.get("attempts") or []) <= int(task.get("max_retries") or 0):
        lines.append("It was not tried again, because this and similar jobs kept failing in the same way.")
    if parent := lost_parent(task):
        lines.append(f"It did not start, because {parent} failed or was cancelled. When that is fixed, retry both: "
                     f"x-sched ctl retry {parent} --cascade. If {parent} is done by now: x-sched ctl retry {task.get('id')}")
    return lines


def item_progress(doc: dict) -> str:
    """How far an array is and which of its items have failed, from its /v1/task document. '' for any other job."""
    rows, failed = doc.get("items") or [], {}
    for i, row in enumerate(rows):
        if row["state"] == "failed":
            rc = row.get("rc")
            failed.setdefault("because its worker stopped" if rc in (None, -1) else f"with exit code {rc}", []).append(str(i))
    count = Counter(row["state"] for row in rows)
    said = [f"{count['done']} of {len(rows)} items done"] + [f"{count[st]} {word}" for st, word in (("leased", "running"), ("todo", "waiting"), ("cancelled", "cancelled")) if count[st]]
    said += [f"item{'s' if len(which) > 1 else ''} {', '.join(which[:10])}{f' and {len(which) - 10} more' if len(which) > 10 else ''} failed {how}" for how, which in failed.items()]
    return "; ".join(said) if rows else ""


def _ended(attempt: dict) -> str:
    """How a run of a job ended that was not its last one."""
    return f"{attempt.get('host')}: {_humanize_reason(str(attempt.get('reason') or '')) or 'it was stopped'}"


def copied_to(doc: dict) -> str:
    """Where the copy of a job's results is that `# home=` asks for, or ''."""
    from .kernel import workdir

    task = doc.get("task") or {}
    sync = (task.get("status") or {}).get("sync") or {}
    if sync.get("state") != "synced" or not sync.get("paths"):
        return ""
    more = f" and {len(sync['paths']) - 3} more" if len(sync["paths"]) > 3 else ""
    return f"copied to {', '.join(workdir.tilde(p) for p in sync['paths'][:3])}{more} on {(task.get('hdr') or {}).get('home') or sync.get('pool')}"


def start_notes(attempt: dict) -> list[str]:
    """What a node reported when it started the job, for example that its copy of a file is another version, or that the node is silent."""
    return [str(x) for x in attempt.get("notes") or []]


def _cmd_logs(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched logs", description="View or follow a job's stdout/stderr log")
    ap.add_argument("name", help="Job name")
    ap.add_argument("-n", "--lines", type=int, default=80, help="Number of trailing lines to show (default: 80)")
    ap.add_argument("-f", "--follow", action="store_true", help="Follow log output live")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary for remote nodes")
    args = ap.parse_args(argv)

    from .kernel import xctl as _xctl
    doc = _xctl.get(f"/v1/task/{args.name}")
    atts = [a for a in doc.get("attempts") or [] if not _never_ran(a)]
    if not atts:
        state = doc["task"].get("state")
        notes = failure_notes(doc)
        print(f"Job {args.name} has no log: it {'never started' if state in ('failed', 'cancelled') else f'has not started yet (state={state})'}."
              + "".join(f"\n  {line}" for line in notes) + f"\nRun: x-sched why {args.name}", file=sys.stderr)
        return 1
    ssh_alias, log_path = job_log(args.name, str(atts[-1].get("host") or ""))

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
    rcmd = f"tail -n {max(1, args.lines)} {tflag}{remote_quote(log_path)}"
    r = subprocess.run([args.ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", ssh_alias, rcmd])
    return int(r.returncode)


def _cmd_cancel(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched cancel", description="Cancel one or more jobs")
    ap.add_argument("names", nargs="+", help="Job name(s) to cancel")
    ap.add_argument("--why", default="", help="Optional cancellation reason")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    from . import user_errors
    from .kernel import xctl as _xctl
    results, failed = [], []
    for name in args.names:
        try:
            res = _xctl.post("/v1/cancel", {"task": name, "why": args.why})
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


# An agent sends a job back with one of these reasons instead of starting it.
_NOT_STARTED = ("lost: workdir missing", "lost: code snapshot", "lost: needs_files missing", "lost: env ", "lost: cannot start")


def _gpu_oom(r: str) -> str:
    """Explain the reason of a job that ran out of GPU memory. '' for any other reason."""
    m = re.search(r"GPU_OOM: (OOM_PHYSICAL|OOM_QUOTA|CO_LOCATION_OOM)?(?:\((?:([\d.]+)G/)?(?:phys=|cap=)?([\d.]+)G[^)]*\))? ?(.*)", r)
    if not m:
        return ""
    kind, used, limit, said = m.groups()
    if kind == "CO_LOCATION_OOM" or r.startswith("CO_LOCATION_OOM"):
        why = "other jobs or programs on this GPU used the rest"
    elif kind == "OOM_QUOTA":
        why = f"it may use {limit} GiB, which is what it asked for" if limit else "it used all that it asked for"
    else:
        why = f"the card has {limit} GiB" if limit else ""
    most = re.match(r"OOM_EXCEEDS_POOL_MAX \((?:need [\d.]+G > pool max|no GPU has more than) ([\d.]+)G; ", r)
    return ("out of GPU memory" + (f" after using {float(used):g} GiB" if used and float(used) else "") + (f": {why}" if why else "")
            + (f", and no GPU offers more than {most[1]} GiB to a job" if most else "")
            + (f" ({said.removesuffix(')')[:90]})" if said and "out of memory" not in said.lower() else ""))


def _humanize_reason(r: str) -> str:
    """Rephrase the most common solver filter messages in plain English (raw text stays available via --json)."""
    r = re.sub(r"^auto-excluded after startup failure \((.*)\); run xctl retry after fixing$", r"\1", r).removeprefix("quick fail ")
    if oom := _gpu_oom(r):
        return oom
    if r.startswith("HOST_OOM"):
        return "x-sched stopped it, because the machine was almost out of memory"
    if r == "lost: agent no longer reports it":
        return "the node does not know this job any more. Maybe it was set up again"
    if m := re.match(r"rc=-1(?!\d)(?:: (.*)| \[log: .*)?", r):
        return "it ended without an exit code: the machine was restarted, or something killed all processes of the job" + (f" (last output: {m[1]})" if m[1] else "")
    r = re.sub(r"^(IMPORT_ERR: |CODE_MISSING_FILE: \S+ \| )", "", r)
    if r.startswith("lost: workdir missing on host: "):
        what = r.removeprefix("lost: workdir missing on host: ")
        return what if re.search(" has no | is only a copy ", what) else f"has no directory {what}"
    if r.startswith("lost: needs_files missing on host: "):
        return f"does not have {r.removeprefix('lost: needs_files missing on host: ')}"
    if m := re.match(r"rc=(-?\d+(?: \(\w+\))?)(?:: *(?:\S+/scripts/\S+: line \d+: )?)?", r):
        rest = r[m.end():]
        return f"exit code {m.group(1)}" + (", without any output" if rest.startswith(" [log: ") else f": {rest}" if rest else "")
    r = r.removeprefix("lost: ")
    m = re.match(r"in use ([\d.]+) GiB/(\d+) jobs?; need ([\d.]+) GiB within ([\d.]+)x([\d.]+)", r)
    if m:
        used, n, need, frac, cap = m.groups()
        return f"{float(used):g} GiB already used by {n} job(s); +{float(need):g} GiB would exceed {float(frac) * 100:.0f}% of {float(cap):g} GiB"
    m = re.match(r"card has (\d+) heavy job\(s\); latest ran (\d+)m, waiting (\d+)m to measure throughput", r)
    if m:
        return f"won't stack next to a heavy job until its throughput is measured (~{max(0, int(m.group(3)) - int(m.group(2)))}m)"
    if m := re.match(r"pool \S+ not in allowed \[(.*)\]", r):
        return f"the job may only run in {m.group(1)}".replace("'", "")
    m = re.match(r"card limit ([\d.]+) GiB < request ([\d.]+) GiB", r)
    if m:
        return f"GPUs too small ({float(m.group(1)):g} GiB usable < {float(m.group(2)):g} GiB requested)"
    return r


def _parents(doc: dict) -> str:
    return ", ".join(f"{k} ({v})" for k, v in doc["waiting_for"].items())


def _node_note(row: dict) -> str:
    """Why a job does not start on this node, from a row of /v1/why."""
    reason, notes = str(row.get("reason") or ""), [s.split(": ", 1)[1] for s in (row.get("slots") or []) if ": " in s and not s.endswith(": fits now")]
    several = re.match(r"gang needs (\d+) GPUs, only (\d+)/", reason)
    if reason and not several:
        return _humanize_reason(reason)
    said = next((_humanize_reason(n) for n in notes if n != "state down"), "")
    if several:
        return f"the job needs {several[1]} GPUs at once, and {several[2]} can take it now" + (f". About another one: {said}" if said else "")
    more = len(row.get("slots") or ()) - 1
    return said + (f" ({more} more GPU{'s are' if more > 1 else ' is'} not free either)" if more else "") if said else "no usable GPU"


def _waits(doc: dict) -> str:
    """One line on why a pending job does not start, from /v1/why. Empty if it is about to start."""
    if doc.get("blocked_reason") or doc.get("waiting_for"):
        return doc.get("blocked_reason") or f"for {_parents(doc)}"
    rows = doc.get("hosts") or []
    rows = [r for r in rows if not str(r.get("reason")).startswith("pool ")] or rows       # not the nodes that the user has ruled out
    if any(s.endswith("fits now") for r in rows if not r.get("reason") for s in r.get("slots") or ()):
        return ""
    return "; ".join(f"{r.get('host')}: {_node_note(r)}" for r in rows[:4]) + (f"; and {len(rows) - 4} more nodes" if len(rows) > 4 else "")


def _why_progress(name: str, host: str) -> dict:
    from .kernel import xctl as _xctl
    try:
        tele = (_xctl.get("/v1/telemetry").get("hosts") or {}).get(host) or {}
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
    from .user_errors import no_job
    if args.json and not args.unpin:
        return _xctl.main(["why", args.name])
    doc = _xctl.get(f"/v1/why/{args.name}" + ("?unpin=1" if args.unpin else ""))
    if args.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1))
        return 0
    if doc.get("error"):
        print(no_job(args.name), file=sys.stderr)
        return 1
    full = _xctl.get(f"/v1/task/{args.name}")
    t = (_xctl.get("/v1/snapshot").get("tasks") or {}).get(args.name) or {}
    st = str(doc.get("state") or t.get("state") or "?")
    need = [f"{float(t['gpu_gib']):g} GiB VRAM" if float(t.get("gpu_gib") or 0) > 0 else "CPU-only", f"{float(t.get('cpu') or 1):g} CPU"]
    if t.get("line"):
        need.append(f"line {t['line']}")
    print(f"{_paint(args.name, 'bold')}  {_paint(st, _STATE_COLOR.get(st, ''), 'bold')}  {_paint(' · '.join(need), 'dim')}")
    if passed := (full["task"].get("hdr") or {}).get("env_vars"):
        print(f"  {_paint('env:', 'dim')} {' '.join(f'{k}={v}' for k, v in passed.items())}")

    atts = full.get("attempts") or []
    if (items := item_progress(full)) and st != "failed":                # else it is among the reasons below
        print(f"  {_paint('items:', 'dim')} {items}")
    below = list(_failed_on(full).values()) if st in ("failed", "outputs_missing") else []
    below += atts[-1:] if st != "pending" and not items else []
    runs = [a for a in atts if a.get("started_ts") and a not in below and (not items or a.get("state") in ("failed", "lost"))]         # the other workers of an array had nothing left to do
    for said, n in Counter(map(_ended, runs)).items():
        print(f"  {_paint('before' + (f', {n} times' if n > 1 else '') + ':', 'dim')} {said}")
    if st in ("running", "starting") and atts:
        a = atts[-1]
        print(f"  {_paint('placed on', 'dim')} {_paint(str(a.get('slot') or a.get('host')), 'cyan', 'bold')}  "
              f"{_paint('for', 'dim')} {_fmt_age(a.get('started_ts') or a.get('dispatched_ts'))}"
              + (f"  {_paint('in', 'dim')} {a['cwd']}" if a.get("cwd") else ""))
        for line in start_notes(a):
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
        for line in start_notes(a):
            print(f"  {_paint('note:', 'yellow')} {line}")
        if st == "verifying_outputs":
            err = str(a.get("reason") or "").partition("): ")[2].strip()
            print("  checking the files it declares in # outputs=" + (f". The last check failed, the next one starts within 6 minutes: {err}" if err else ""))
        if copied := copied_to(full):
            print(f"  {_paint('results:', 'dim')} {copied}")
        if st in ("failed", "outputs_missing"):
            notes = failure_notes(full)
            for line in notes:
                print(f"  {line}")
            if not lost_parent(full["task"]) and "portable sync" not in "".join(notes):
                logs = "" if a and _never_ran(a) else f"x-sched logs {args.name}   then   "
                as_sent = (full["task"].get("hdr") or {}).get("code_sha")
                print(f"  {_paint('next:', 'dim')} {logs}x-sched ctl retry {args.name}" + (" for the failed items" if items else "")
                      + (", or after a change to the code, submit it again" if as_sent else ""))
        return 0

    if doc.get("waiting_for"):
        print(f"  {_paint('waiting for', 'yellow')} {_parents(doc)}")
    if doc.get("blocked_reason"):
        print(f"  {_paint('blocked:', 'red')} {doc['blocked_reason']}")
    best_q, best_host, any_fit, shared = None, None, False, ""
    hosts = doc.get("hosts") or []
    hw = max([len(str(r.get("host") or "")) for r in hosts] + [8])
    for r in hosts:
        host = str(r.get("host") or "?")
        fits = [s.split(":", 1)[0] for s in (r.get("slots") or []) if s.endswith("fits now")]
        if r.get("reason"):
            print(f"  {_paint('✗', 'red')} {host:<{hw}s}  {_paint(_node_note(r), 'dim')}")
        elif fits:
            any_fit = True
            more = f" (+{len(fits) - 1} more)" if len(fits) > 1 else ""
            print(f"  {_paint('✓', 'green')} {host:<{hw}s}  fits now on {_paint(fits[0], 'cyan')}{more}")
        else:
            msg, q = _node_note(r), r.get("queue_s")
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


def _cmd_status(argv: list[str]) -> int:
    from .kernel import xctl as _xctl
    return _xctl.main(["status"] + argv)


def _cmd_node(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched node", description="Add, remove, or list cluster nodes")
    sub = ap.add_subparsers(dest="action")

    p_add = sub.add_parser("add", help="Probe a remote SSH host and add it to the cluster")
    p_add.add_argument("ssh_host", help="SSH host alias or user@host (e.g. gpu01)")
    p_add.add_argument("--name", default=None, help="Logical node name (default: SSH host)")
    p_add.add_argument("--work", default=None, help="Workspace path on the remote node (default: auto-detected)")
    p_add.add_argument("--slot-mode", choices=("shared", "owned", "reserve"), default=None,
                       help="GPU sharing mode: shared (default, coexists with colleagues) or owned")
    p_add.add_argument("--config", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    p_add.add_argument("--no-probe", action="store_true", help="Skip SSH hardware probe")
    p_add.add_argument("--no-deploy", action="store_true", help="Update cluster.json without starting tunnel/agent")
    p_add.add_argument("--dry-run", action="store_true", help="Probe and preview config without writing files")
    p_add.add_argument("--ssh-bin", default="ssh", help="SSH binary")
    p_add.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_rm = sub.add_parser("rm", aliases=("remove",), help="Remove a remote node from the cluster")
    p_rm.add_argument("name", help="Node name to remove")
    p_rm.add_argument("--config", default=None, help="Path to cluster.json")
    p_rm.add_argument("--no-deploy", action="store_true", help="Update cluster.json without stopping the agent there or telling the Hub")
    p_rm.add_argument("--ssh-bin", default="ssh", help="SSH binary")
    p_rm.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_ls = sub.add_parser("list", aliases=("ls",), help="List nodes and GPUs")
    p_ls.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    if not argv:
        return _cmd_status([])
    args = ap.parse_args(argv)
    if args.action in (None, "list", "ls"):
        return _cmd_status(["--json"] if getattr(args, "json", False) else [])
    if args.action == "add":
        res = cluster_mod.add_node_to_cluster(
            args.ssh_host,
            config_path=args.config,
            name=args.name,
            work=args.work,
            slot_mode=args.slot_mode,
            probe=not args.no_probe,
            deploy=not args.no_deploy,
            dry_run=args.dry_run,
            ssh_bin=args.ssh_bin,
        )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            if not res.get("ok") and not res.get("node_config"):
                print(f"Failed to add node {res.get('node')}: {res.get('error')}", file=sys.stderr)
                return 1
            prefix = "[dry-run] Would add" if args.dry_run else ("Updated" if res.get("replaced") else "Added")
            print(f"{prefix} node {res['node']} ({_fmt_hw(res['node_config'])})")
            for w in res["warnings"]:
                print(f"  Note:   {w}")
            if not args.dry_run:
                print(f"  Pool:   {res.get('pool')} · Mode: {res.get('slot_mode')} · Work: {res.get('work')}")
                up = "x-sched up" + cluster_mod.config_arg(Path(res["cluster_config"])).replace(" --config", "")
                if args.no_deploy:
                    print(f"  Status: saved (run `{up}` to deploy)")
                elif not res["ok"]:
                    print(f"  Status: saved, but it did not start: {res['error']}\n          When this is fixed, run: {up}", file=sys.stderr)
                else:
                    online, why = res["deploy"]["nodes_online"], res["deploy"]["offline"].get(res["node"])
                    print("  Status: " + ("deployed & online" if res["node"] in online else
                                          f"offline: {why}" if why else "deployed, but not heard from yet; look again with `x-sched status`"))
        return 0 if res.get("ok") else 1
    if args.action in ("rm", "remove"):
        try:
            res = cluster_mod.remove_node_from_cluster(args.name, config_path=args.config, ssh_bin=args.ssh_bin, deploy=not args.no_deploy)
        except TimeoutError as e:
            res = {"ok": False, "error": str(e)}
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            if not res.get("ok"):
                print(f"Error: {res.get('error')}", file=sys.stderr)
                return 1
            print(f"Removed node {res['removed']} (remaining: {', '.join(res.get('hosts') or [])})")
            for w in res["warnings"]:
                print(f"  Note:   {w}")
            print("  Files:  x-sched deletes none there. {} has logs and code, {} the projects and their results".format(*res["kept_there"]))
        return 0 if res.get("ok") else 1
    return 0


def _cmd_tunnel(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched tunnel", description="Manage SSH reverse tunnels for remote nodes")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--check", action="store_true", help="Check tunnel health without starting new tunnels")
    grp.add_argument("--stop", action="store_true", help="Stop active SSH reverse tunnels")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary")
    args = ap.parse_args(argv)

    action = "stop" if args.stop else ("check" if args.check else "ensure")
    res = cluster_mod.manage_tunnels(args.config, action=action, ssh_bin=args.ssh_bin)
    print(json.dumps({"action": action, "tunnels": res}, ensure_ascii=False, indent=2))
    return 0


def _cmd_render(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched render", description="Compile cluster.json into hub.json, agent-*.json, policy.json & env.sh")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    res = cluster_mod.render_cluster(args.config, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _install_skills_into(targets: list[Path]) -> list[str]:
    pkg_skills = Path(__file__).resolve().parent / "agent" / "skills"
    repo_skills = Path(__file__).resolve().parent.parent / "skills"
    src_root = pkg_skills if pkg_skills.is_dir() else repo_skills
    if not src_root.is_dir():
        raise SystemExit("bundled skills directory not found")

    installed: list[str] = []
    for dest_root in targets:
        dest_root.mkdir(parents=True, exist_ok=True)
        for skill_name in ("x-sched", "x-sched-perf", "x-sched-deploy"):
            src_md = src_root / skill_name / "SKILL.md"
            if not src_md.is_file():
                continue
            dst_dir = dest_root / skill_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_md = dst_dir / "SKILL.md"
            shutil.copy2(src_md, dst_md)
            installed.append(str(dst_md))
    return installed


def _merge_json_mcp_config(cfg_path: Path, entry: dict, *, dry_run: bool = False) -> dict:
    """Safely add or update mcpServers['x-sched'] in a JSON config file without touching other keys."""
    existing: dict = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, ValueError) as exc:
            return {"path": str(cfg_path), "ok": False, "error": f"invalid JSON in {cfg_path}: {exc}"}
    servers = dict(existing.get("mcpServers") or {})
    action = "updated" if "x-sched" in servers else "added"
    servers["x-sched"] = entry
    existing["mcpServers"] = servers
    if not dry_run:
        cluster_mod.replace_file(cfg_path, json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(cfg_path), "ok": True, "action": action}


def _merge_codex_toml_mcp(cfg_path: Path, python_exe: str, *, dry_run: bool = False) -> dict:
    """Safely append [mcp_servers.x_sched] to ~/.codex/config.toml if not already configured."""
    text = cfg_path.read_text(encoding="utf-8") if cfg_path.is_file() else ""
    if re.search(r"^\s*\[mcp_servers\.x[_-]sched\]\s*$", text, re.M):
        return {"path": str(cfg_path), "ok": True, "action": "already_configured"}
    block = (
        "\n[mcp_servers.x_sched]\n"
        f"command = {json.dumps(python_exe)}\n"
        'args = ["-m", "x_sched", "mcp"]\n'
        "\n[mcp_servers.x_sched.env]\n"
        'XSCHED_AGENT = "codex"\n'
    )
    if not dry_run:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        cluster_mod.replace_file(cfg_path, text + sep + block.lstrip("\n"))
    return {"path": str(cfg_path), "ok": True, "action": "added"}


def _merge_opencode_json_mcp(cfg_path: Path, python_exe: str, *, dry_run: bool = False) -> dict:
    """Safely add or update mcp['x-sched'] in OpenCode's opencode.json config."""
    existing: dict = {}
    if cfg_path.is_file():
        try:
            parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, ValueError) as exc:
            return {"path": str(cfg_path), "ok": False, "error": f"invalid JSON in {cfg_path}: {exc}"}
    mcp_map = dict(existing.get("mcp") or {})
    action = "updated" if "x-sched" in mcp_map else "added"
    mcp_map["x-sched"] = {
        "type": "local",
        "command": [python_exe, "-m", "x_sched", "mcp"],
        "environment": {"XSCHED_AGENT": "opencode"},
        "enabled": True,
    }
    existing["mcp"] = mcp_map
    if not dry_run:
        cluster_mod.replace_file(cfg_path, json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(cfg_path), "ok": True, "action": action}


def _cmd_install_agent(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="x-sched install-agent",
        description="Install bundled skills (x-sched, x-sched-perf, x-sched-deploy) + configure x-sched MCP server for coding agents",
    )
    ap.add_argument("--claude", action="store_true", help="Install skills (~/.claude/skills) + MCP (~/.claude.json)")
    ap.add_argument("--codex", action="store_true", help="Install skills (~/.codex/skills) + MCP (~/.codex/config.toml)")
    ap.add_argument("--cursor", action="store_true", help="Configure MCP (~/.cursor/mcp.json) + skills (~/.agents/skills)")
    ap.add_argument("--opencode", action="store_true", help="Configure MCP (~/.config/opencode/opencode.json) + skills (~/.config/opencode/skills)")
    ap.add_argument("--antigravity", action="store_true", help="Install skills (~/.agents/skills) + print Antigravity MCP snippet")
    ap.add_argument("--target", default=None, help="Additional custom skills directory")
    ap.add_argument("--no-mcp", action="store_true", help="Install skills only; skip writing MCP configuration")
    ap.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    skill_targets: list[Path] = []
    if args.target:
        skill_targets.append(Path(args.target).expanduser().resolve())
    if args.claude:
        skill_targets.append(Path("~/.claude/skills").expanduser().resolve())
    if args.codex:
        skill_targets.append(Path("~/.codex/skills").expanduser().resolve())
    if args.opencode:
        skill_targets.append(Path("~/.config/opencode/skills").expanduser().resolve())
    if args.cursor or args.antigravity or not skill_targets:
        p_def = Path("~/.agents/skills").expanduser().resolve()
        if p_def not in skill_targets:
            skill_targets.append(p_def)

    installed_skills = [] if args.dry_run else _install_skills_into(skill_targets)
    mcp_entry = {"command": sys.executable, "args": ["-m", "x_sched", "mcp"]}
    mcp_results: list[dict] = []
    if not args.no_mcp:
        if args.claude:
            mcp_results.append(_merge_json_mcp_config(
                Path("~/.claude.json").expanduser(),
                {**mcp_entry, "env": {"XSCHED_AGENT": "claude"}},
                dry_run=args.dry_run,
            ))
        if args.cursor:
            mcp_results.append(_merge_json_mcp_config(
                Path("~/.cursor/mcp.json").expanduser(),
                {**mcp_entry, "env": {"XSCHED_AGENT": "cursor"}},
                dry_run=args.dry_run,
            ))
        if args.codex:
            mcp_results.append(_merge_codex_toml_mcp(Path("~/.codex/config.toml").expanduser(), sys.executable, dry_run=args.dry_run))
        if args.opencode:
            mcp_results.append(_merge_opencode_json_mcp(Path("~/.config/opencode/opencode.json").expanduser(), sys.executable, dry_run=args.dry_run))

    ok = all(r.get("ok", True) for r in mcp_results)
    payload = {
        "ok": ok,
        "dry_run": args.dry_run,
        "skills": installed_skills,
        "skill_targets": [str(p) for p in skill_targets],
        "mcp_entry": mcp_entry,
        "mcp_configs": mcp_results,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        prefix = "[dry-run] " if args.dry_run else ""
        print(f"{prefix}x-sched agent integration ready")
        if installed_skills:
            print(f"  Skills ({len(installed_skills)} files):")
            for p in installed_skills:
                print(f"    {p}")
        elif args.dry_run:
            print(f"  Skills targets: {', '.join(str(p) for p in skill_targets)}")
        if mcp_results:
            print("  MCP server (`x-sched mcp`):")
            for r in mcp_results:
                status = r.get("action") if r.get("ok") else f"ERROR: {r.get('error')}"
                print(f"    {r['path']} ({status})")
        elif not args.no_mcp:
            print("  MCP snippet (or re-run with --claude / --codex / --cursor to configure automatically):")
            print(json.dumps({"mcpServers": {"x-sched": mcp_entry}}, indent=2))
        print('Next: tell your coding agent "add my SSH GPU servers to x-sched and run my training sweep".')
    return 0 if ok else 1


def _cmd_install_skill(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched install-skill", description="Install bundled x-sched & x-sched-deploy AI skills")
    ap.add_argument("--target", default=None, help="Target skills directory (default: ~/.agents/skills)")
    ap.add_argument("--claude", action="store_true", help="Also install into ~/.claude/skills")
    ap.add_argument("--codex", action="store_true", help="Also install into ~/.codex/skills")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)

    targets: list[Path] = []
    if args.target:
        targets.append(Path(args.target).expanduser().resolve())
    if args.claude:
        targets.append(Path("~/.claude/skills").expanduser().resolve())
    if args.codex:
        targets.append(Path("~/.codex/skills").expanduser().resolve())
    if not targets:
        targets.append(Path("~/.agents/skills").expanduser().resolve())

    installed = _install_skills_into(targets)
    if args.json:
        print(json.dumps({"ok": True, "installed": installed}, ensure_ascii=False, indent=2))
    else:
        print(f"Installed {len(installed)} skill file(s):")
        for p in installed:
            print(f"  {p}")
    return 0


def _wants_json(argv: list[str]) -> bool:
    if argv[:1] == ["run"]:          # a --json after the job command belongs to the job
        return _run_parser().parse_known_args(argv[1:])[0].json
    return "--json" in argv


def main(argv=None):
    from .user_errors import run_guarded
    return run_guarded(_dispatch, list(sys.argv[1:] if argv is None else argv), wants_json=_wants_json)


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
