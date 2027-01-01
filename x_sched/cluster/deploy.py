"""`x-sched up`, `down` and `node`: starts a cluster, stops it, and adds and removes nodes."""
from __future__ import annotations

import json
import os
import re
import shlex
import signal
import socket
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit

from ..kernel import job_env
from ..kernel.machine_policy import gpus_all_off
from . import cluster_json, connections, daemons, hardware, remote_agent, render, silent_nodes


def connect(doc: dict, cluster_files: list[Path], state_dir: Path, hub_url: str, nodes: list[str], *, ssh_bin: str = "ssh",
            silent: frozenset[str] = frozenset(), started: dict[str, float] | None = None, wait_s: float = 15.0) -> dict:
    """Start the tunnels and agents of remote nodes. Wait until the Hub hears from them, and from the other nodes in `started` ({node: when}).

    What the Hub heard before an agent or a tunnel was started does not count. If a login fails, that was the only one to this server."""
    from concurrent.futures import ThreadPoolExecutor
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
        agents[h] = dict(remote_agent._bootstrap_remote_agent(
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
        pending = [h for h in expected if h not in online]
        why = {t["node"]: stuck.get(t["node"]) or f"the SSH tunnel is down: {connections._tunnel_error(state_dir, t['node'])}"
               for t in (connections.manage_tunnels(doc, action="check", ssh_bin=ssh_bin, only=pending) if pending else ()) if t["status"] == "down"}
        if refused := [h for h in why if "forwarding failed" in why[h] and h not in stuck and len(ports.get(h, ())) < 4]:
            for h in refused:
                port, what = near(h), connections._move_tunnel(doc, cluster_files, state_dir, h, ssh_bin, tries=len(ports.get(h, ())))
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
    doc, src_path = cluster_json._load_doc_and_source(doc_or_path)
    if dry_run:
        return {**render.render_cluster(doc if src_path is None else src_path, dry_run=True), "stage": "dry_run_complete"}
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    if not state_dir.is_dir():
        state_dir.mkdir(mode=0o700, parents=True)
    try:
        with daemons.only_one(state_dir):
            doc = doc if src_path is None else cluster_json._load_doc_and_source(src_path)[0]      # it may have waited for another `up`
            return _deploy(doc, src_path, local_only, start_panel, ssh_bin, wait_s)
    except TimeoutError as e:
        return {"ok": False, "error": str(e), "state_dir": str(state_dir), "warnings": []}


def _deploy(doc: dict, src_path: Path | None, local_only: bool, start_panel: bool, ssh_bin: str, wait_s: float) -> dict:
    rendered = render.render_cluster(doc if src_path is None else src_path, ssh_bin=ssh_bin, local_only=local_only)
    state_dir = Path(rendered["state_dir"])
    keys_dir = state_dir / "keys"
    pids_dir = state_dir / "pids"
    logs_dir = state_dir / "logs"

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

    bind_host, hub_port = cluster_json._parse_host_port(str(hub_sec.get("listen") or "127.0.0.1:18800"), 18800)
    panel_port = int(hub_sec.get("panel_port", 8791))
    hub_url = rendered["hub_url"]
    admin_key = keys_dir / "admin.key"

    child_env = dict(os.environ)
    child_env["XK_STATE_DIR"] = str(state_dir)
    child_env["XK_CLUSTER_CONFIG"] = str(state_dir / "cluster.json")
    child_env["XK_HUB"] = hub_url
    child_env["XK_KEY_FILE"] = str(admin_key)
    # Hub and dashboard are started with `python -m x_sched...`: make the package importable from a plain checkout too. The agent is a single
    # file and does without. Its jobs inherit its variables, and would import the packages that are installed next to x-sched, not their own.
    pkg_root = str(Path(__file__).resolve().parents[2])
    module_env = {**child_env, "PYTHONPATH": os.pathsep.join([pkg_root] + [x for x in child_env.get("PYTHONPATH", "").split(os.pathsep) if x and x != pkg_root])}

    # 1. Start Hub idempotently
    hub_status = "already_running"
    hub_cmd = [sys.executable, "-m", "x_sched.kernel.hub", str(state_dir / "hub.json")]
    hub_digest = daemons._start_digest(hub_cmd, (state_dir / "hub.json").read_bytes(), *(k.read_bytes() for k in sorted(keys_dir.glob("*.key"))))
    hub_pid = daemons._read_pid(pids_dir / "hub.pid")
    ours = daemons._is_ours(hub_pid, str(state_dir))
    found, snap = daemons.probe_hub(hub_url, admin_key, timeout=0.8)
    for _ in range(5):                               # our own Hub may be starting, stopping or busy
        if found == "ok" or not ours:
            break
        time.sleep(0.3)
        found, snap = daemons.probe_hub(hub_url, admin_key, timeout=2.0)
    silent = frozenset(h for h, v in ((snap or {}).get("hosts") or {}).items() if v.get("stale"))
    if found in ("foreign", "busy") and not ours:
        return {**rendered, "ok": False, "error": (
            f"Port {hub_port} is already used by another program. It may be another user's x-sched or an old one of yours. "
            f"Set hub.listen in {state_dir / 'cluster.json'} to a free port and run `x-sched up` again.")}
    if found == "busy":
        return {**rendered, "ok": False, "error": (
            f"The Hub (PID {hub_pid}) is running but does not answer. See {logs_dir / 'hub.log'}. "
            "`x-sched down` and then `x-sched up` restarts it; running jobs continue.")}
    if snap is None or (ours and not daemons._is_current(pids_dir / "hub.pid", hub_digest)):
        # Ours, but another version, on an earlier port, or without the keys and nodes that were added since it started.
        # Running jobs are detached and continue.
        if ours and not daemons._stop_and_wait(hub_pid):
            return {**rendered, "ok": False, "error": f"The running Hub (PID {hub_pid}) did not stop. Stop it, then run `x-sched up` again."}
        snap = None
        hub_pid = daemons._spawn_daemon(hub_cmd, logs_dir / "hub.log", pids_dir / "hub.pid", env=module_env, digest=hub_digest)
        hub_status = "restarted" if ours else "started"
        deadline = time.time() + 8.0
        while time.time() < deadline:
            _, snap = daemons.probe_hub(hub_url, admin_key, timeout=0.8)
            if snap is not None:
                break
            if not daemons._pid_alive(hub_pid):
                break
            time.sleep(0.15)
        if snap is None:
            err_tail = ""
            try:
                err_tail = (logs_dir / "hub.log").read_text(encoding="utf-8", errors="replace")[-400:]
            except OSError:
                pass
            return {**rendered, "ok": False, "error": f"Hub failed to become ready at {hub_url}: {err_tail}"}

    # 2. Start Panel idempotently (when x_sched.panel is installed and panel_port > 0)
    panel_info: dict = {"status": "disabled"}
    panel_srv = Path(__file__).resolve().parents[1] / "panel" / "server.py"
    if start_panel and panel_port > 0 and panel_srv.is_file():
        from ..panel import auth as panel_auth

        login = bool(hub_sec.get("panel_login", True))
        token = panel_auth.login_token((keys_dir / "panel.key").read_bytes().strip())
        panel_url = f"http://127.0.0.1:{panel_port}/" + (f"?token={token}" if login else "")
        panel_cmd = [
            sys.executable, "-m", "x_sched.cli", "panel",
            "--hub", hub_url,
            "--key-file", str(keys_dir / "panel.key"),
            "--port", str(panel_port),
            # Keep history next to this cluster's state (not the default ~/.xkernel) so separate clusters never mix.
            "--db", str(state_dir / "panel-history.sqlite"),
        ]
        dash_cfg, nodes_shown = state_dir / "dashboard.config.json", b""
        if dash_cfg.is_file():
            panel_cmd += ["--dash-config", str(dash_cfg)]
            nodes_shown = json.dumps(json.loads(dash_cfg.read_text(encoding="utf-8")).get("machines"), sort_keys=True).encode()
        if not login:
            panel_cmd.append("--no-login")
        if hub_sec.get("panel_snap_every"):
            panel_cmd += ["--snap-every", str(float(hub_sec["panel_snap_every"]))]
        panel_digest = daemons._start_digest(panel_cmd, (keys_dir / "panel.key").read_bytes(), nodes_shown)

        p_pid = daemons._read_pid(pids_dir / "panel.pid")
        ours = daemons._is_ours(p_pid, str(state_dir))
        found = panel_auth.probe(panel_port, token, login)
        if ours and (found != "ok" or not daemons._is_current(pids_dir / "panel.pid", panel_digest)):
            daemons._stop_and_wait(p_pid)                    # an older version, or started with other settings
            found = panel_auth.probe(panel_port, token, login)
        if found == "ok":
            panel_info = {"status": "already_running", "url": panel_url, "pid": p_pid}
        elif found == "foreign":
            panel_info = {"status": "port_in_use", "error": (
                f"port {panel_port} is already used by another program. Set hub.panel_port in {state_dir / 'cluster.json'} "
                "to a free port and run `x-sched up` again")}
        else:
            p_pid = daemons._spawn_daemon(panel_cmd, logs_dir / "panel.log", pids_dir / "panel.pid", env=module_env, digest=panel_digest)
            panel_info = {"status": "restarted" if ours else "started", "url": panel_url, "pid": p_pid}

    # 3. Start the agents on this machine
    raw_nodes = dict(doc.get("nodes") or {})
    if not raw_nodes:
        ctrl = str(hub_sec.get("host") or "workstation").strip()
        raw_nodes = {ctrl: {"ssh": "", "work": str(hub_sec.get("work") or "~/workspace")}}
    remote = [] if local_only else [h for h, n in raw_nodes.items() if str((n or {}).get("ssh") or "").strip()]
    agents: dict[str, dict] = {}
    started: dict[str, float] = {}
    for h, ncfg in raw_nodes.items():
        if str((ncfg or {}).get("ssh") or "").strip():
            continue
        cfg_file = state_dir / f"agent-{h}.json"
        os.makedirs(os.path.expanduser(str((ncfg or {}).get("work") or hub_sec.get("work") or "~/workspace")), exist_ok=True)
        pid_file = pids_dir / f"agent-{h}.pid"
        cur_pid = daemons._read_pid(pid_file)
        cmd = [sys.executable, str(daemons._install_local_agent(state_dir)), str(cfg_file)]
        digest = daemons._start_digest(cmd, cfg_file.read_bytes(), (keys_dir / f"{h}.key").read_bytes())
        status = "started"
        if daemons._is_ours(cur_pid, str(cfg_file)):
            status = "already_running" if daemons._is_current(pid_file, digest) else "restarted"
        if status == "restarted":                    # it reads its settings once; its jobs keep running and are adopted
            daemons._stop_and_wait(cur_pid)
        started[h] = 0
        if status != "already_running":
            started[h], cur_pid = time.time(), daemons._spawn_daemon(cmd, logs_dir / f"agent-{h}.log", pid_file, env=child_env, digest=digest)
            job_env.remember(state_dir / "agent-env.json", child_env)
        agents[h] = {"host": h, "mode": "local", "ok": True, "status": status, "pid": cur_pid}

    # 4. Connect the other nodes, and wait until the Hub hears from all of them
    link = connect(doc, [p for p in (src_path, state_dir / "cluster.json") if p], state_dir, hub_url, remote, ssh_bin=ssh_bin, silent=silent, started=started, wait_s=wait_s)
    agents.update({a["host"]: a for a in link["agents"]})
    agents_out = [agents[h] for h in raw_nodes if h in agents]
    offline = {h: why for h in remote if h not in link["nodes_online"]
               and (why := link["pending_why"].get(h) or ("" if agents[h].get("ok") else str(agents[h].get("error"))))}
    ssh = {h: str(doc["nodes"][h]["ssh"]).strip() for h in remote}
    unseen = [f"{h} works, but x-sched could not {'update its agent' if link['logins'][h] == 'ok' else 'log in to it'}: {str(agents[h].get('error')).rstrip('.')}"
              + ("" if link["logins"][h] == "ok" else f". If its connection breaks, it stays offline until `ssh {ssh[h]}` works without a password")
              for h in remote if h in link["nodes_online"] and not agents[h].get("ok")]
    # The user sees now that the login was refused. The Hub does not try that again, or it would do so after each `up` in a crontab.
    denied = {h: dict(ok=0, failed=silent_nodes.refused_logins(silent_nodes.offline_nodes(state_dir), ssh[h]), refused=silent_nodes.MAX_DENIED)[link["logins"][h]] for h in remote}
    silent_nodes.note_offline(state_dir, doc, {h: offline.get(h, "") for h in remote}, denied)
    hub_cfg, policy = (json.loads(Path(rendered[name]).read_text(encoding="utf-8")) for name in ("hub_json", "policy_json"))
    next_step = lambda h: silent_nodes.what_next(ssh[h], denied[h], h in hub_cfg.get("revive", {}),
                                    gpus_all_off(policy, (hub_cfg.get("host_aliases") or {}).get(h, h), doc["nodes"][h].get("gpus") or ()))
    if panel_info["status"] in ("started", "restarted"):     # the link has to work when it is printed
        deadline = time.time() + 5.0
        while panel_auth.probe(panel_port, token, login) != "ok" and time.time() < deadline:
            if not daemons._pid_alive(int(panel_info["pid"])):
                panel_info = {"status": "failed", "error": f"the dashboard exited at once; see {logs_dir / 'panel.log'}"}
                break
            time.sleep(0.1)
    open_to_others = render._make_private(state_dir)        # again, for files the daemons just created
    return {
        "ok": all(a.get("ok", False) for a in agents_out),
        "warnings": link["moved"] + unseen + ([open_to_others] if open_to_others else []),
        "state_dir": str(state_dir),
        "cluster_config": str(state_dir / "cluster.json"),
        "env_sh": str(state_dir / "env.sh"),
        "hub": {"status": hub_status, "url": hub_url, "pid": hub_pid},
        "panel": panel_info,
        "tunnels": link["tunnels"],
        "agents": agents_out,
        "nodes_online": link["nodes_online"],
        "nodes_pending": link["nodes_pending"],
        "offline": {h: f"{why.rstrip('.')}. {next_step(h)}" for h, why in offline.items()},
        "activate_cmd": f"source {shlex.quote(str(state_dir / 'env.sh'))}",
        "keepalive_cron": f"*/5 * * * * {shlex.quote(sys.executable)} -m x_sched up {shlex.quote(str(state_dir / 'cluster.json'))} >/dev/null 2>&1",
    }


def stop_cluster(doc_or_path: dict | str | os.PathLike[str], ssh_bin: str = "ssh") -> dict:
    """Stop local Panel, local Agents, SSH reverse tunnels, and Hub cleanly (never kills detached user jobs)."""
    doc, _ = cluster_json._load_doc_and_source(doc_or_path)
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
                pid = daemons._read_pid(pf)
                if daemons._is_ours(pid, str(state_dir), "x_sched.gates.auto_guard"):
                    try:
                        os.kill(pid, signal.SIGTERM)
                        res["stopped"].append({"service": pf.stem, "pid": pid, "status": "stopped"})
                    except OSError as e:
                        res["stopped"].append({"service": pf.stem, "pid": pid, "status": "error", "error": str(e)})
                for f in (pf, pf.with_suffix(".started")):
                    f.unlink(missing_ok=True)
            deadline = time.time() + 10
            while any(s["status"] == "stopped" and daemons._pid_alive(s["pid"]) for s in res["stopped"]) and time.time() < deadline:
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
    cluster_file.parent.mkdir(parents=True, exist_ok=True)
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render.render_cluster(cluster_file)
    return cluster_file.resolve(), True


def add_node_to_cluster(
    ssh_host: str,
    *,
    config_path: str | os.PathLike[str] | None = None,
    name: str | None = None,
    work: str | None = None,
    slot_mode: str | None = None,
    probe: bool = True,
    deploy: bool = True,
    dry_run: bool = False,
    ssh_bin: str = "ssh",
) -> dict:
    """Probe a remote SSH host and add it to cluster.json (rendering & optionally deploying immediately).

    `ssh_host` can also name a node that is already there, which may be this machine. This updates its hardware and the arguments given.
    Its other settings stay."""
    ssh_host = (ssh_host or "").strip()
    if not ssh_host:
        raise ValueError("ssh_host is required")
    hw: dict = {"ok": True, "gpus": [], "cpus": None, "ram_gib": None, "work": "~/workspace"}
    existing = cluster_json.find_cluster_config(config_path)
    known = cluster_json._load_doc_and_source(existing)[0] if existing else {}
    hub_port = cluster_json._parse_host_port(str((known.get("hub") or {}).get("listen") or ""), 18800)[1] if known else daemons.free_port(18800)
    nodes = dict(known.get("nodes") or {})
    same = ssh_host if ssh_host in nodes else next((n for n, c in nodes.items() if c.get("ssh") == ssh_host), "")
    target = name or same or ssh_host
    if target not in nodes:
        target = cluster_json.node_name(target)
    replaced, before = target in nodes, dict(nodes.get(target) or {})
    if replaced and (not name and same or not before.get("ssh")):
        ssh_host = str(before.get("ssh") or "")
    here, port = replaced and not ssh_host, int(before.get("tunnel_port") or hub_port)
    if probe:
        hw = hardware.probe_host_hardware(ssh_host, ssh_bin=ssh_bin, port=0 if here else port)
        if not hw.get("ok"):
            return {"ok": False, "node": target, "ssh": ssh_host, "error": f"SSH probe failed: {hw.get('error')}"}

    node_entry: dict[str, object] = {
        **(before if replaced else {
            "pool": f"pool:{target}",
            "shared_pools": [],
            "work": hw.get("work") or "~/workspace",
            "slot_mode": "shared",
            "tunnel": True,
            "baseline_cards": 1,
            "extra_path": ["~/.local/bin"],
        }),
        "ssh": ssh_host,
        **({"work": work} if work else {}),
        **({"slot_mode": slot_mode} if slot_mode else {}),
    }
    notes = hardware._update_hardware(node_entry, hw, target + (render.config_arg(existing) if existing else "")) if probe else []
    if here:
        notes.append(f"this is the machine you are on. To add another one that SSH calls {target}, choose a name: x-sched node add {target} --name NAME")
    own = any(t["node"] == target and t["status"] == "up" for t in (connections.manage_tunnels(known, "check") if replaced else ()))
    if probe and not here and not own and hw.get("free_port", port) != port:      # if our own tunnel is up, it is the one that uses the port
        node_entry["tunnel_port"] = hw["free_port"]      # another program there has it, maybe someone else's x-sched

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "node": target,
            "ssh": ssh_host,
            "hardware": hw,
            "node_config": node_entry,
            "warnings": notes,
        }

    cluster_file, created = ensure_default_cluster(config_path)
    doc, _ = cluster_json._load_doc_and_source(cluster_file)
    nodes = dict(doc.get("nodes") or {})
    nodes[target] = node_entry
    doc["nodes"] = nodes
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = render.render_cluster(cluster_file)

    deploy_res, error = None, ""
    if deploy:
        deploy_res = deploy_cluster(cluster_file, ssh_bin=ssh_bin, start_panel=True)
        failed = {a["host"]: str(a.get("error") or "its agent did not start") for a in deploy_res.get("agents") or [] if not a.get("ok")}
        error = str(deploy_res.get("error") or failed.pop(target, ""))
        notes += [f"{h} did not start: {why}" for h, why in failed.items()] + (deploy_res.get("warnings") or [])

    agent_cfg = json.loads((Path(rendered["state_dir"]) / f"agent-{target}.json").read_text(encoding="utf-8"))
    return {
        "ok": not error,
        **({"error": error} if error else {}),
        "warnings": notes,
        "node": target,
        "ssh": ssh_host,
        **{k: agent_cfg[k] for k in ("pool", "work", "slot_mode")},
        "replaced": replaced,
        "cluster_created": created,
        "cluster_config": str(cluster_file),
        "hardware": hw,
        "node_config": json.loads(cluster_file.read_text(encoding="utf-8"))["nodes"][target],
        "rendered": rendered,
        "deploy": deploy_res,
    }


def remove_node_from_cluster(
    name: str,
    *,
    config_path: str | os.PathLike[str] | None = None,
    ssh_bin: str = "ssh",
    deploy: bool = True,
) -> dict:
    """Remove a remote node from cluster.json and stop its tunnel. `deploy`: also stop its agent, and tell the running Hub."""
    listed = lambda names: ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    doc, src_path = cluster_json._load_doc_and_source(config_path)
    if src_path is None:
        raise FileNotFoundError("cluster.json path could not be resolved")
    ctrl_host = str((doc.get("hub") or {}).get("host") or "").strip()
    if name == ctrl_host:
        return {"ok": False, "error": f"cannot remove control host '{name}'; use `x-sched down` instead"}
    nodes = dict(doc.get("nodes") or {})
    if name not in nodes:
        return {"ok": False, "error": f"node '{name}' not found in {src_path} (known: {sorted(nodes)})"}
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    tpid_f, node, notes = state_dir / "pids" / f"tunnel-{name}.pid", nodes.pop(name), []
    hub_runs, snap = daemons._is_ours(daemons._read_pid(state_dir / "pids" / "hub.pid"), str(state_dir)), {}
    if deploy and hub_runs:
        hub_url = json.loads((state_dir / "xctl.json").read_text(encoding="utf-8"))["hub"]
        snap = daemons.probe_hub(hub_url, state_dir / "keys" / "admin.key", timeout=3.0)[1] or {}
        if running := sorted({a["task"] for a in (snap.get("attempts") or {}).values() if a["host"] == name and a["state"] in ("starting", "running")}):
            rest = " and starts the other items of an array" if any(v["todo"] for t, v in (snap.get("tasks") or {}).items() if t in running) else ""
            notes.append(f"jobs still run there: {listed(running)}. They go on, but x-sched follows them{rest} only if you add the node again")
    with daemons.only_one(state_dir) if state_dir.is_dir() else nullcontext():      # the Hub may be connecting this node
        if deploy and str((node or {}).get("ssh") or "").strip() and (why := remote_agent._stop_remote_agent(name, node, ssh_bin)):
            notes.append(f"the agent there could not be stopped: {why}. Without the Hub it starts no jobs")
        connections.manage_tunnels(doc, "stop", ssh_bin=ssh_bin, only=[name])
        tpid_f.unlink(missing_ok=True)
        doc, _ = cluster_json._load_doc_and_source(src_path)      # it may have been changed while we waited
        (doc.get("nodes") or {}).pop(name, None)
        src_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rendered = render.render_cluster(src_path, ssh_bin=ssh_bin)
    if snap:
        left = set(json.loads(Path(rendered["hub_json"]).read_text(encoding="utf-8"))["pools"])
        if jobs := sorted(t for t, v in (snap.get("tasks") or {}).items()
                          if v["state"] == "pending" and t not in running and v.get("pins") and not left.intersection(v["pins"])):
            notes.append(f"jobs that may only run there wait: {listed(jobs)}. Cancel them, or add the node again")
    res = deploy_cluster(src_path, ssh_bin=ssh_bin) if deploy and hub_runs else {"ok": True}
    return {"ok": True, "removed": name, "cluster_config": str(src_path), "hosts": rendered["hosts"],
            "kept_there": [str((node or {}).get("state_dir") or "~/.xkernel"), str((node or {}).get("work") or "~/workspace")],
            "warnings": notes + ([str(res["error"])] if res.get("error") else [])}
