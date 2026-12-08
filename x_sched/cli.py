"""Unified command-line interface for x-sched v2.

Subcommands:
  demo          Launch the real-time web dashboard with a synthetic 4-node lab cluster (zero setup)
  init          Scaffold a single-file `cluster.json` + compile HMAC keys, Hub/Agent configs & env.sh
  up (deploy)   Compile `cluster.json` and idempotently bring up Hub, Panel, SSH tunnels & Node Agents
  down          Stop local Panel, Agents, SSH reverse tunnels, and Hub cleanly (keeps running jobs)
  tunnel        Ensure, check (`--check`), or stop (`--stop`) SSH reverse tunnels for remote nodes
  render        Re-compile `cluster.json` into `~/.xkernel/*` without starting/restarting processes
  install-skill Install bundled `x-sched` & `x-sched-deploy` AI skills into `~/.agents/skills` (or `--claude`)
  hub           Run the central microkernel scheduler hub directly
  agent         Run a self-updating node agent directly
  panel         Run the Hub-direct real-time web dashboard directly
  ctl           Submit, inspect, explain, migrate, and control jobs (alias: `xctl`)
  guard         Run the 4-minute GPU waste detector & automatic pending-sibling hold guard
  audit         Run the weekly compute efficiency audit report
  stats         Build and query empirical runtime, VRAM, link-bandwidth, and node-readiness statistics
  sim           Run the offline trace-driven scheduling simulator
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__
from .kernel import cluster as cluster_mod


def _cmd_init(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched init", description="Scaffold cluster.json & compile HMAC keys/configs")
    ap.add_argument("target", nargs="?", default="~/.xkernel", help="Target directory or path to cluster.json (default: ~/.xkernel)")
    ap.add_argument("--host", default="workstation", help="Primary Hub/workstation host name")
    ap.add_argument("--nodes", default="", help="Optional comma-separated remote SSH node names (e.g. gpu01,gpu02)")
    ap.add_argument("--port", type=int, default=18800, help="Hub listen port")
    ap.add_argument("--panel-port", type=int, default=8791, help="Web dashboard listen port")
    ap.add_argument("--work", default=os.getcwd(), help="Default workspace path for jobs")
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
    args = ap.parse_args(argv)

    raw_target = Path(args.target).expanduser()
    if raw_target.suffix == ".json":
        cluster_file = raw_target.resolve()
        state_dir = cluster_file.parent
    else:
        state_dir = raw_target.resolve()
        cluster_file = state_dir / "cluster.json"

    extra_nodes = [n.strip() for n in args.nodes.split(",") if n.strip() and n.strip() != args.host]
    doc = cluster_mod.scaffold_cluster_doc(
        host=args.host,
        nodes=extra_nodes,
        work=args.work,
        port=args.port,
        panel_port=args.panel_port,
        state_dir=str(state_dir),
        cluster_name=args.name,
        policy_profile=args.policy_profile,
        gate_mode=args.gate_mode,
    )
    cluster_file.parent.mkdir(parents=True, exist_ok=True)
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = cluster_mod.render_cluster(cluster_file)
    print(json.dumps({
        "initialized": str(state_dir),
        "cluster_json": str(cluster_file),
        "env_sh": rendered["env_sh"],
        "policy_profile": rendered["policy_profile"],
        "perf_gate_mode": rendered["perf_gate_mode"],
        "pin_gate_mode": rendered["pin_gate_mode"],
        "next_steps": [
            f"# 1. (Optional) Edit {cluster_file} to customize nodes, pools, or lines",
            f"x-sched up {cluster_file}",
            f"source {rendered['env_sh']} && xctl status",
        ],
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_up(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched up", description="Compile cluster.json and bring up Hub, Panel, SSH tunnels & Agents")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    ap.add_argument("--dry-run", action="store_true", help="Validate & preview compilation without starting processes")
    ap.add_argument("--local-only", action="store_true", help="Start only local Hub/Panel/Agents (skip SSH tunnels & remote nodes)")
    ap.add_argument("--no-panel", action="store_true", help="Do not start the Web Dashboard")
    ap.add_argument("--ssh-bin", default="ssh", help="SSH binary to use for tunnels & remote bootstrap")
    ap.add_argument("--wait", type=float, default=6.0, help="Seconds to wait for initial agent heartbeats")
    args = ap.parse_args(argv)

    res = cluster_mod.deploy_cluster(
        args.config,
        dry_run=args.dry_run,
        local_only=args.local_only,
        start_panel=not args.no_panel,
        ssh_bin=args.ssh_bin,
        wait_s=args.wait,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("ok") else 1


def _cmd_down(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched down", description="Stop local Panel, Agents, SSH tunnels, and Hub cleanly")
    ap.add_argument("config", nargs="?", default=None, help="Path to cluster.json (default: ~/.xkernel/cluster.json)")
    args = ap.parse_args(argv)
    res = cluster_mod.stop_cluster(args.config)
    print(json.dumps(res, ensure_ascii=False, indent=2))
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


def _cmd_install_skill(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="x-sched install-skill", description="Install bundled x-sched & x-sched-deploy AI skills")
    ap.add_argument("--target", default=None, help="Target skills directory (default: ~/.agents/skills)")
    ap.add_argument("--claude", action="store_true", help="Also install into ~/.claude/skills")
    ap.add_argument("--codex", action="store_true", help="Also install into ~/.codex/skills")
    args = ap.parse_args(argv)

    pkg_skills = Path(__file__).resolve().parent / "agent" / "skills"
    repo_skills = Path(__file__).resolve().parent.parent / "skills"
    src_root = pkg_skills if pkg_skills.is_dir() else repo_skills
    if not src_root.is_dir():
        raise SystemExit("bundled skills directory not found")

    targets: list[Path] = []
    if args.target:
        targets.append(Path(args.target).expanduser().resolve())
    if args.claude:
        targets.append(Path("~/.claude/skills").expanduser().resolve())
    if args.codex:
        targets.append(Path("~/.codex/skills").expanduser().resolve())
    if not targets:
        targets.append(Path("~/.agents/skills").expanduser().resolve())

    installed: list[str] = []
    for dest_root in targets:
        dest_root.mkdir(parents=True, exist_ok=True)
        for skill_name in ("x-sched", "x-sched-deploy"):
            src_md = src_root / skill_name / "SKILL.md"
            if not src_md.is_file():
                continue
            dst_dir = dest_root / skill_name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_md = dst_dir / "SKILL.md"
            shutil.copy2(src_md, dst_md)
            installed.append(str(dst_md))

    print(json.dumps({"ok": True, "installed": installed}, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="x-sched",
        description=f"x-sched v{__version__} — Microkernel GPU/CPU scheduler, perf_kit, and live dashboard",
    )
    ap.add_argument("-V", "--version", action="version", version=f"x-sched {__version__}")
    ap.add_argument(
        "command",
        choices=(
            "demo", "init", "up", "deploy", "down", "tunnel", "render", "install-skill",
            "hub", "agent", "panel", "ctl", "guard", "audit", "stats", "sim",
        ),
        help="Subcommand to invoke",
    )
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="Arguments passed to the subcommand")
    args = ap.parse_args(argv)
    rest = list(args.rest)

    if args.command == "demo":
        from .panel import server
        return server.main(["--demo"] + rest)
    if args.command == "init":
        return _cmd_init(rest)
    if args.command in ("up", "deploy"):
        return _cmd_up(rest)
    if args.command == "down":
        return _cmd_down(rest)
    if args.command == "tunnel":
        return _cmd_tunnel(rest)
    if args.command == "render":
        return _cmd_render(rest)
    if args.command == "install-skill":
        return _cmd_install_skill(rest)
    if args.command == "panel":
        from .panel import server
        return server.main(rest)
    if args.command == "hub":
        from .kernel import hub
        if not rest:
            raise SystemExit("usage: x-sched hub <hub.json>")
        sys.argv = ["x-sched hub"] + rest
        return hub.main() if hasattr(hub, "main") else hub.serve(rest[0])
    if args.command == "agent":
        from .kernel import agent
        if not rest:
            raise SystemExit("usage: x-sched agent <agent.json>")
        sys.argv = ["x-sched agent"] + rest
        return agent.main() if hasattr(agent, "main") else agent.Agent(rest[0]).main()
    if args.command == "ctl":
        from .kernel import xctl
        return xctl.main(rest)
    if args.command == "guard":
        from .gates import gpu_idle_guard
        return gpu_idle_guard.main(["guard"] + rest)
    if args.command == "audit":
        from .gates import audit
        sys.argv = ["x-sched audit"] + rest
        return audit.main() if hasattr(audit, "main") else 0
    if args.command == "stats":
        from .kernel import runstats
        return runstats.main(rest)
    if args.command == "sim":
        from .sim import cli as sim_cli
        return sim_cli.main(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
