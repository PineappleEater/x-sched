"""The `x-sched` command. Its parts: `client/run.py` and `client/jobs.py` for jobs, `cluster/cli.py` for the cluster, `kernel/xctl.py` for `x-sched ctl`."""
from __future__ import annotations

import sys

from . import __version__
from .agent.install import cmd_install_agent, cmd_install_skill
from .client import user_errors
from .client.jobs import cmd_cancel, cmd_logs, cmd_ps, cmd_why
from .client.run import cmd_run, parser as run_parser
from .cluster.cli import cmd_down, cmd_init, cmd_node, cmd_render, cmd_status, cmd_tunnel, cmd_up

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


def _wants_json(argv: list[str]) -> bool:
    if argv[:1] == ["run"]:          # a --json after the job command belongs to the job
        return run_parser().parse_known_args(argv[1:])[0].json
    return "--json" in argv


def main(argv=None):
    return user_errors.run_guarded(_dispatch, list(sys.argv[1:] if argv is None else argv), wants_json=_wants_json)


def _dispatch(argv: list[str]):
    cmd, rest = argv[0] if argv else "--help", argv[1:]
    match cmd:
        case "-h" | "--help":
            print(_MAIN_HELP)
            return 0
        case "-V" | "--version":
            print(f"x-sched {__version__}")
            return 0
        case "up" | "deploy":
            return cmd_up(rest)
        case "run":
            return cmd_run(rest)
        case "ps":
            return cmd_ps(rest)
        case "logs":
            return cmd_logs(rest)
        case "cancel":
            return cmd_cancel(rest)
        case "why":
            return cmd_why(rest)
        case "node" | "nodes":
            return cmd_node(rest)
        case "status":
            return cmd_status(rest)
        case "down":
            return cmd_down(rest)
        case "init":
            return cmd_init(rest)
        case "render":
            return cmd_render(rest)
        case "tunnel":
            return cmd_tunnel(rest)
        case "install-agent":
            return cmd_install_agent(rest)
        case "install-skill":
            return cmd_install_skill(rest)
        # what follows is imported only when somebody uses it
        case "demo" if "--live" in rest:
            from .lab import live
            return live.main([x for x in rest if x != "--live"])
        case "demo":
            from .panel import server
            return server.main(["--demo", *rest])
        case "panel":
            from .panel import server
            return server.main(rest)
        case "mcp":
            from . import mcp_server
            return mcp_server.main(rest)
        case "ctl":
            from .kernel import xctl
            return xctl.main(rest)
        case "guard":
            from .gates import gpu_idle_guard
            return gpu_idle_guard.main(["guard", *rest])
        case "audit":
            from .gates import audit
            return audit.main(rest)
        case "stats":
            from .kernel import runstats
            return runstats.main(rest)
        case "sim":
            from .sim import cli as sim_cli
            return sim_cli.main(rest)
        case "hub":
            if not rest:
                raise SystemExit("usage: x-sched hub <hub.json>")
            from .kernel import hub
            return hub.main(["x-sched hub", *rest])
        case "agent":
            if not rest:
                raise SystemExit("usage: x-sched agent <agent.json>")
            from .kernel import agent
            return agent.Agent(rest[0]).main()
        case _:
            print(f"x-sched: unknown command {cmd!r}\nRun `x-sched --help` for usage.", file=sys.stderr)
            return 2


if __name__ == "__main__":
    raise SystemExit(main())
