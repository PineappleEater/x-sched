"""The commands of `x-sched` that set up a cluster, start and stop it, and add nodes to it."""
import argparse
import json
import shlex
import sys
from pathlib import Path

from .kernel import cluster as cluster_mod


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
