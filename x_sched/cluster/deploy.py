"""`x-sched up` and `down`: starts and stops a cluster."""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

from ..kernel.machine_policy import gpus_all_off
from . import cluster_json, connections, daemons, hardware, remote_agent, render, silent_nodes
from .services import Services


def connect(doc: dict, cluster_files: list[Path], state_dir: Path, hub_url: str, nodes: list[str], *, ssh_bin: str = "ssh",
            silent: frozenset[str] = frozenset(), started: dict[str, float] | None = None, wait_s: float = 15.0) -> dict:
    """Start the tunnels and agents of remote nodes. Wait until the Hub hears from them, and from the other nodes in `started` ({node: when}).

    What the Hub heard before an agent or a tunnel was started does not count. If a login fails, that was the only one to this server."""
    tunnels, agents, stuck, free = {}, {}, {}, set()
    each = lambda what, names: dict(zip(names, ThreadPoolExecutor(max(1, min(16, len(names)))).map(what, names)))
    near = lambda h: int(doc["nodes"][h].get("tunnel_port") or urlsplit(hub_url).port)
    ports: dict[str, list[int]] = {}                 # those that were taken
    hosts = lambda: (daemons.probe_hub(hub_url, state_dir / "keys" / "admin.key", timeout=1.0)[1] or {}).get("hosts") or {}
    known, ssh = hosts(), {h: str(doc["nodes"][h]["ssh"]).strip() for h in nodes}
    down = {t["node"] for t in connections.manage_tunnels(doc, action="check", ssh_bin=ssh_bin, only=nodes) if t["status"] == "down"}
    started = {**dict.fromkeys(set(nodes) - down, 0), **(started or {})}
    said = each(lambda s: silent_nodes.login(s, ssh_bin), sorted({ssh[h] for h in nodes if h in down or known.get(h, {"stale": True})["stale"] or [*ssh.values()].count(ssh[h]) > 1}))
    failed = {h: said[ssh[h]] for h in nodes if said.get(ssh[h])}
    agents = {h: dict(host=h, ssh=ssh[h], mode="ssh", ok=False, error=why, login=silent_nodes.login_result(why)) for h, why in failed.items()}

    def agent(h: str) -> None:
        before, ncfg = time.time(), doc["nodes"][h]
        agents[h] = dict(remote_agent.bootstrap_remote_agent(
            host=h,
            ssh_target=str(ncfg["ssh"]).strip(),
            remote_state_dir=str(ncfg.get("state_dir") or "~/.xkernel"),
            work_dir=str(ncfg.get("work") or "~/workspace"),
            key_file=state_dir / "keys" / f"{h}.key",
            agent_cfg_file=state_dir / f"agent-{h}.json",
            ssh_bin=ssh_bin,
            python_bin=str(ncfg.get("python") or "python3"),
        ), mode="ssh")
        if agents[h].get("ok") and agents[h].get("status") != "already_running":
            started[h] = before

    def start(names: list[str]) -> None:
        for t in connections.manage_tunnels(doc, action="ensure", ssh_bin=ssh_bin, silent=silent, only=names):
            tunnels[t["node"]], started[t["node"]] = t, t.get("at", 0)
        each(agent, names)

    start([h for h in nodes if h not in failed])
    deadline = time.time() + max(0.2, wait_s)
    while True:
        heard = hosts()
        expected = [*(h for h in started if h not in agents), *(h for h in agents if agents[h].get("ok"))]
        online = sorted(h for h in started if h in heard and not heard[h]["stale"] and heard[h]["last"] >= started[h])
        pending = sorted(h for h in expected if h not in online)
        why = {t["node"]: stuck.get(t["node"]) or f"the SSH tunnel is down: {connections.tunnel_error(state_dir, t['node'])}"
               for t in (connections.manage_tunnels(doc, action="check", ssh_bin=ssh_bin, only=pending) if pending else ()) if t["status"] == "down"}
        if refused := [h for h in why if "forwarding failed" in why[h] and h not in stuck and len(ports.get(h, ())) < 4]:
            for h in refused:
                port, what = near(h), connections.move_tunnel(doc, cluster_files, state_dir, h, ssh_bin, tries=len(ports.get(h, ())))
                if what == "moved":
                    ports.setdefault(h, []).append(port)
                elif what == "free" and h not in free:       # whoever had the port has just gone
                    free.add(h)
                else:
                    stuck[h] = what if what != "free" else ("its SSH server does not let x-sched forward a port. Ask for AllowTcpForwarding in its "
                                                                 f"sshd_config, and if PermitListen is set there, for 127.0.0.1:{port}")
            if again := [h for h in refused if h not in stuck]:      # everything else stays as it is
                start(again)
                deadline = time.time() + max(0.2, wait_s)
        elif len(why) == len(pending) or time.time() >= deadline:
            break
        else:
            time.sleep(0.2)
    return dict(tunnels=list(tunnels.values()), agents=[agents[h] for h in nodes], nodes_online=online, nodes_pending=pending, pending_why=why,
                logins={h: agents[h].get("login", "ok") for h in nodes},
                moved=[f"{h}: port {taken[0]} is in use there, so its tunnel now uses port {near(h)}" for h, taken in ports.items()])


def deploy_cluster(
    doc_or_path: dict | str | os.PathLike[str],
    dry_run: bool = False,
    local_only: bool = False,
    start_panel: bool = True,
    ssh_bin: str = "ssh",
    wait_s: float = 15.0,
) -> dict:
    """Compile `cluster.json` and idempotently bring up Hub, Panel, SSH tunnels, and all Node Agents."""
    doc, src_path = cluster_json.load_doc_and_source(doc_or_path)
    if dry_run:
        return {**render.render_cluster(doc if src_path is None else src_path, dry_run=True), "stage": "dry_run_complete"}
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    if not state_dir.is_dir():
        state_dir.mkdir(mode=0o700, parents=True)
    try:
        with daemons.only_one(state_dir):
            doc = doc if src_path is None else cluster_json.load_doc_and_source(src_path)[0]      # it may have waited for another `up`
            return _deploy(doc, src_path, local_only, start_panel, ssh_bin, wait_s)
    except TimeoutError as e:
        return {"ok": False, "error": str(e), "state_dir": str(state_dir), "warnings": []}


def _note_failures(doc: dict, state_dir: Path, remote: list[str], agents: dict, link: dict) -> tuple[dict[str, str], dict[str, int], list[str]]:
    """Record which of the `remote` nodes could not be connected. Return {node: why it is offline}, {node: refused logins in a row},
    and warnings about the nodes that work although x-sched could not reach them just now."""
    offline = {h: why for h in remote if h not in link["nodes_online"]
               and (why := link["pending_why"].get(h) or ("" if agents[h].get("ok") else str(agents[h].get("error"))))}
    ssh = {h: str(doc["nodes"][h]["ssh"]).strip() for h in remote}
    unseen = [f"{h} works, but x-sched could not {'update its agent' if link['logins'][h] == 'ok' else 'log in to it'}: {str(agents[h].get('error')).rstrip('.')}"
              + ("" if link["logins"][h] == "ok" else f". If its connection breaks, it stays offline until `ssh {ssh[h]}` works without a password")
              for h in remote if h in link["nodes_online"] and not agents[h].get("ok")]
    # The user sees now that the login was refused. The Hub does not try that again, or it would do so after each `up` in a crontab.
    denied = {h: dict(ok=0, failed=silent_nodes.refused_logins(silent_nodes.offline_nodes(state_dir), ssh[h]), refused=silent_nodes.MAX_DENIED)[link["logins"][h]] for h in remote}
    silent_nodes.note_offline(state_dir, doc, {h: offline.get(h, "") for h in remote}, denied)
    return offline, denied, unseen


def _with_next_steps(doc: dict, offline: dict[str, str], denied: dict[str, int], hub_cfg: dict, policy: dict) -> dict[str, str]:
    """{node: why it is offline, and who does what about it}"""
    said = {}
    for h, why in offline.items():
        off = gpus_all_off(policy, (hub_cfg.get("host_aliases") or {}).get(h, h), doc["nodes"][h].get("gpus") or ())
        said[h] = f"{why.rstrip('.')}. {silent_nodes.what_next(str(doc['nodes'][h]['ssh']).strip(), denied[h], h in hub_cfg.get('revive', {}), off)}"
    return said


def _deploy(doc: dict, src_path: Path | None, local_only: bool, start_panel: bool, ssh_bin: str, wait_s: float) -> dict:
    rendered = render.render_cluster(doc if src_path is None else src_path, ssh_bin=ssh_bin, local_only=local_only)
    state_dir = Path(rendered["state_dir"])

    hub_sec = dict(doc.get("hub") or {})
    hub_ssh = str(hub_sec.get("ssh") or "").strip()
    if hub_ssh and not local_only:
        return {
            **rendered,
            "ok": False,
            "error": (
                f"hub.ssh is set to '{hub_ssh}'; run `x-sched up` directly on '{hub_ssh}' "
                f"(where Hub binds {hub_sec.get('listen', '127.0.0.1:18800')}) or pass `--local-only` to render configs only."
            ),
        }

    # 1. Start the Hub, and the dashboard (unless panel_port is 0)
    services = Services(state_dir, hub_sec, rendered["hub_url"], rendered["panel_port"])
    hub, silent = services.start_hub()
    if "error" in hub:
        return {**rendered, "ok": False, "error": hub["error"]}
    panel = services.start_panel() if start_panel and services.panel_port > 0 else {"status": "disabled"}

    # 2. Start the agents on this machine
    nodes = dict(doc.get("nodes") or {})
    if not nodes:
        ctrl = str(hub_sec.get("host") or "workstation").strip()
        nodes = {ctrl: {"ssh": "", "work": str(hub_sec.get("work") or "~/workspace")}}
    remote = [] if local_only else [h for h, n in nodes.items() if str((n or {}).get("ssh") or "").strip()]
    agents, started = services.start_agents(nodes)

    # 3. Connect the other nodes, and wait until the Hub hears from all of them
    link = connect(doc, [p for p in (src_path, state_dir / "cluster.json") if p], state_dir, services.hub_url, remote,
                   ssh_bin=ssh_bin, silent=silent, started=started, wait_s=wait_s)
    agents.update({a["host"]: a for a in link["agents"]})
    agents_out = [agents[h] for h in nodes if h in agents]
    offline, denied, unseen = _note_failures(doc, state_dir, remote, agents, link)
    hub_cfg, policy = (json.loads(Path(rendered[name]).read_text(encoding="utf-8")) for name in ("hub_json", "policy_json"))

    panel = services.wait_for_panel(panel)
    open_to_others = render.make_private(state_dir)        # again, for files the daemons just created
    return {
        "ok": all(a.get("ok", False) for a in agents_out),
        "warnings": link["moved"] + unseen + ([open_to_others] if open_to_others else []),
        "state_dir": str(state_dir),
        "cluster_config": str(state_dir / "cluster.json"),
        "env_sh": str(state_dir / "env.sh"),
        "hub": hub,
        "panel": panel,
        "tunnels": link["tunnels"],
        "agents": agents_out,
        "nodes_online": link["nodes_online"],
        "nodes_pending": link["nodes_pending"],
        "offline": _with_next_steps(doc, offline, denied, hub_cfg, policy),
        "activate_cmd": f"source {shlex.quote(str(state_dir / 'env.sh'))}",
        "keepalive_cron": f"*/5 * * * * {shlex.quote(sys.executable)} -m x_sched up {shlex.quote(str(state_dir / 'cluster.json'))} >/dev/null 2>&1",
    }


def stop_cluster(doc_or_path: dict | str | os.PathLike[str], ssh_bin: str = "ssh") -> dict:
    """Stop local Panel, local Agents, SSH reverse tunnels, and Hub cleanly (never kills detached user jobs)."""
    doc, _ = cluster_json.load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    pids_dir = state_dir / "pids"
    res: dict = {"ok": True, "state_dir": str(state_dir), "stopped": [], "tunnels": []}
    if not pids_dir.is_dir():
        return res
    try:
        with daemons.only_one(state_dir):                    # the Hub may be connecting a node again
            for pf in sorted(pids_dir.glob("*.pid")):
                if pf.name.startswith("tunnel-"):
                    continue
                pid = daemons.read_pid(pf)
                if daemons.is_ours(pid, str(state_dir), "x_sched.gates.auto_guard"):
                    try:
                        os.kill(pid, signal.SIGTERM)
                        res["stopped"].append({"service": pf.stem, "pid": pid, "status": "stopped"})
                    except OSError as e:
                        res["stopped"].append({"service": pf.stem, "pid": pid, "status": "error", "error": str(e)})
                for f in (pf, pf.with_suffix(".started")):
                    f.unlink(missing_ok=True)
            deadline = time.time() + 10
            while any(s["status"] == "stopped" and daemons.pid_alive(s["pid"]) for s in res["stopped"]) and time.time() < deadline:
                time.sleep(0.05)                     # the next `up` needs their ports
            res["tunnels"] = connections.manage_tunnels(doc, action="stop", ssh_bin=ssh_bin)
    except TimeoutError as e:
        res.update(ok=False, error=str(e))
    return res


def ensure_default_cluster(
    config_path: str | os.PathLike[str] | None = None,
    *,
    host: str | None = None,
    work: str | None = None,
    policy_profile: str = "default",
    probe_local: bool = True,
) -> tuple[Path, bool]:
    """Return an existing cluster.json path, or auto-scaffold ~/.xkernel/cluster.json on first run.
    Returns (cluster_json_path, was_created)."""
    existing = cluster_json.find_cluster_config(config_path)
    if existing is not None:
        return existing, False
    if config_path is not None:
        cand = Path(config_path).expanduser()
        cluster_file = (cand / "cluster.json") if (cand.is_dir() or cand.suffix != ".json") else cand
    else:
        state_dir = Path(os.environ.get("XK_STATE_DIR", "~/.xkernel")).expanduser()
        cluster_file = state_dir / "cluster.json"
    if cluster_file.is_file():
        return cluster_file.resolve(), False

    local_host = (host or socket.gethostname().split(".")[0] or "workstation").strip()
    local_host = re.sub(r"[^a-zA-Z0-9._-]+", "-", local_host).strip("-") or "workstation"
    local_work = str(Path(work or "~/workspace").expanduser().resolve())
    doc = render.scaffold_cluster_doc(
        host=local_host,
        nodes=(),
        work=local_work,
        port=daemons.free_port(18800),
        panel_port=daemons.free_port(8791),
        state_dir=str(cluster_file.parent.resolve()),
        policy_profile=policy_profile,
    )
    for name, said in (hardware.probe_nodes(doc)[1] if probe_local else {}).items():
        print(f"{name}: {said}", file=sys.stderr)
    cluster_json.replace_json(cluster_file, doc)
    render.render_cluster(cluster_file)
    return cluster_file.resolve(), True


