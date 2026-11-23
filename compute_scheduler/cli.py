"""Unified command-line interface for Compute Scheduler v2.

Subcommands:
  demo    Launch the real-time web dashboard with a synthetic 4-node lab cluster (zero setup)
  hub     Run the central microkernel scheduler hub
  agent   Run a self-updating node agent
  panel   Run the Hub-direct real-time web dashboard
  ctl     Submit, inspect, explain, migrate, and control jobs (alias: `xctl`)
  guard   Run the 4-minute GPU waste detector & automatic pending-sibling hold guard
  init    Scaffold a clean single-machine or multi-node configuration directory + HMAC keys
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path

from . import __version__


def _cmd_init(argv):
    ap = argparse.ArgumentParser(prog="compute-scheduler init", description="Scaffold config & HMAC keys")
    ap.add_argument("directory", help="Target directory for configs and keys (e.g. ~/.xkernel)")
    ap.add_argument("--host", default="workstation", help="Primary host name")
    ap.add_argument("--port", type=int, default=18800, help="Hub listen port")
    ap.add_argument("--work", default=os.getcwd(), help="Workspace path for jobs")
    args = ap.parse_args(argv)

    root = Path(args.directory).expanduser().resolve()
    keys_dir = root / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(keys_dir, 0o700)

    for who in ("admin", "panel", args.host):
        kp = keys_dir / f"{who}.key"
        if not kp.exists():
            kp.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
            os.chmod(kp, 0o600)

    policy_path = root / "policy.json"
    if not policy_path.exists():
        policy_path.write_text(json.dumps({
            "revision": 1,
            "gpu_access": {},
            "line_weights": {"default": 1.0},
            "machines": {},
        }, indent=2) + "\n", encoding="utf-8")

    hub_cfg = {
        "listen": f"127.0.0.1:{args.port}",
        "db": str(root / "hub.db"),
        "archive_dir": str(root / "archive"),
        "policy_path": str(policy_path),
        "control_host": args.host,
        "colab_relay_pool": "pool:local",
        "admins": ["admin", "panel"],
        "keys": {
            "admin": str(keys_dir / "admin.key"),
            "panel": str(keys_dir / "panel.key"),
            args.host: str(keys_dir / f"{args.host}.key"),
        },
        "pools_of_host": {args.host: "pool:local"},
        "pin_soften": {
            "enabled": True, "debug_max_24h": 2, "debug_max_est_s": 3600,
            "vram_min_gib": 22.0, "hw_fairness_group": True,
        },
        "solver": {
            "cpu_control_hosts": [],
            "prime_hosts": [args.host],
        },
    }
    (root / "hub.json").write_text(json.dumps(hub_cfg, indent=2) + "\n", encoding="utf-8")

    agent_cfg = {
        "host": args.host,
        "id": args.host,
        "hub": f"http://127.0.0.1:{args.port}",
        "key_file": str(keys_dir / f"{args.host}.key"),
        "root": str(root / f"agent-{args.host}"),
        "work": args.work,
        "pool": "pool:local",
        "slot_mode": "owned",
        "gpu_source": "nvidia-smi:",
        "cpu": os.cpu_count() or 8,
        "ram_gib": 32,
        "auto_update": True,
    }
    (root / f"agent-{args.host}.json").write_text(json.dumps(agent_cfg, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "initialized": str(root),
        "next_steps": [
            f"compute-scheduler hub {root / 'hub.json'}",
            f"compute-scheduler agent {root / f'agent-{args.host}.json'}",
            f"XK_HUB=http://127.0.0.1:{args.port} XK_KEY_FILE={keys_dir / 'admin.key'} xctl status",
            f"compute-scheduler panel --hub http://127.0.0.1:{args.port} --key-file {keys_dir / 'panel.key'} --port 8791",
        ],
    }, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(
        prog="compute-scheduler",
        description=f"Compute Scheduler v{__version__} — Microkernel GPU/CPU scheduler, perf_kit, and live dashboard",
    )
    ap.add_argument("-V", "--version", action="version", version=f"compute-scheduler {__version__}")
    ap.add_argument("command", choices=("demo", "hub", "agent", "panel", "ctl", "guard", "audit", "init"),
                    help="Subcommand to invoke")
    ap.add_argument("rest", nargs=argparse.REMAINDER, help="Arguments passed to the subcommand")
    args = ap.parse_args(argv)
    rest = list(args.rest)

    if args.command == "demo":
        from .panel import server
        return server.main(["--demo"] + rest)
    if args.command == "panel":
        from .panel import server
        return server.main(rest)
    if args.command == "hub":
        from .kernel import hub
        if not rest:
            raise SystemExit("usage: compute-scheduler hub <hub.json>")
        sys.argv = ["compute-scheduler hub"] + rest
        return hub.main() if hasattr(hub, "main") else hub.serve(rest[0])
    if args.command == "agent":
        from .kernel import agent
        if not rest:
            raise SystemExit("usage: compute-scheduler agent <agent.json>")
        sys.argv = ["compute-scheduler agent"] + rest
        return agent.main() if hasattr(agent, "main") else agent.Agent(rest[0]).run()
    if args.command == "ctl":
        from .kernel import xctl
        return xctl.main(rest)
    if args.command == "guard":
        from .gates import gpu_idle_guard
        return gpu_idle_guard.main(["guard"] + rest)
    if args.command == "audit":
        from .gates import audit
        sys.argv = ["compute-scheduler audit"] + rest
        return audit.main() if hasattr(audit, "main") else 0
    if args.command == "init":
        return _cmd_init(rest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
