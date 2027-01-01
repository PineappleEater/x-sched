"""`x-sched node add` and `node rm`: what they write to `cluster.json`, and what else has to happen."""
import json
import os
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from . import cluster_json, connections, daemons, hardware, remote_agent, render
from .deploy import deploy_cluster, ensure_default_cluster


@dataclass
class _NodeToAdd:
    """The node that `node add` is about: a new one, or one that cluster.json has already."""
    name: str
    ssh: str                                         # "" if it is this computer
    replaced: bool
    before: dict                                     # its settings so far
    port: int                                        # the port that its tunnel uses there, or would use

    @property
    def here(self) -> bool:
        return self.replaced and not self.ssh

    def settings(self, hw: dict, work: str | None, slot_mode: str | None) -> dict:
        """Its entry for cluster.json: what it had, or what a new node gets, with the arguments given."""
        return {
            **(self.before if self.replaced else {
                "pool": f"pool:{self.name}",
                "shared_pools": [],
                "work": hw.get("work") or "~/workspace",
                "slot_mode": "shared",
                "tunnel": True,
                "baseline_cards": 1,
                "extra_path": ["~/.local/bin"],
            }),
            "ssh": self.ssh,
            **({"work": work} if work else {}),
            **({"slot_mode": slot_mode} if slot_mode else {}),
        }

    def tunnel_is_up(self, known: dict, ssh_bin: str) -> bool:
        return self.replaced and any(t["status"] == "up" for t in connections.manage_tunnels(known, "check", ssh_bin=ssh_bin, only=[self.name]))


def _find_node(known: dict, ssh_host: str, name: str | None) -> _NodeToAdd:
    """The node of the cluster `known` that `ssh_host` or `name` means, or a new one."""
    hub_port = cluster_json.parse_host_port(str((known.get("hub") or {}).get("listen") or ""), 18800)[1] if known else daemons.free_port(18800)
    nodes = dict(known.get("nodes") or {})
    same = ssh_host if ssh_host in nodes else next((n for n, c in nodes.items() if c.get("ssh") == ssh_host), "")
    target = name or same or ssh_host
    if target not in nodes:
        target = cluster_json.node_name(target)
    replaced, before = target in nodes, dict(nodes.get(target) or {})
    if replaced and (not name and same or not before.get("ssh")):
        ssh_host = str(before.get("ssh") or "")
    return _NodeToAdd(target, ssh_host, replaced, before, int(before.get("tunnel_port") or hub_port))


def _write_node(config_path: str | os.PathLike[str] | None, name: str, entry: dict, ssh_bin: str) -> tuple[Path, bool, dict]:
    """Put the node into cluster.json, which is made first if there is none, and render it. Return the file, whether it is new, and what was rendered."""
    cluster_file, created = ensure_default_cluster(config_path)
    doc, _ = cluster_json.load_doc_and_source(cluster_file)
    doc["nodes"] = {**(doc.get("nodes") or {}), name: entry}
    render.render_cluster(doc, dry_run=True)                     # a mistake in policy.json shows before anything has changed
    cluster_json.replace_json(cluster_file, doc)
    return cluster_file, created, render.render_cluster(cluster_file, ssh_bin=ssh_bin)


def _deploy_node(cluster_file: Path, name: str, ssh_bin: str) -> tuple[dict, str, list[str]]:
    """Run `up`. Return its result, why it failed or the node `name` did not start (or ''), and its warnings."""
    result = deploy_cluster(cluster_file, ssh_bin=ssh_bin, start_panel=True)
    failed = {a["host"]: str(a.get("error") or "its agent did not start") for a in result.get("agents") or [] if not a.get("ok")}
    error = str(result.get("error") or failed.pop(name, ""))
    return result, error, [f"{h} did not start: {why}" for h, why in failed.items()] + (result.get("warnings") or [])


def add_node(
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
    existing = cluster_json.find_cluster_config(config_path)
    known = cluster_json.load_doc_and_source(existing)[0] if existing else {}
    cluster_json.check(known)
    node = _find_node(known, ssh_host, name)
    hw: dict = {"ok": True, "gpus": [], "cpus": None, "ram_gib": None, "work": "~/workspace"}
    if probe:
        hw = hardware.probe_host_hardware(node.ssh, ssh_bin=ssh_bin, port=0 if node.here else node.port)
        if not hw.get("ok"):
            return {"ok": False, "node": node.name, "ssh": node.ssh, "error": f"SSH probe failed: {hw.get('error')}"}
    entry, notes = node.settings(hw, work, slot_mode), []
    if probe:
        notes += hardware.update_hardware(entry, hw, node.name + (cluster_json.config_arg(existing) if existing else ""))
        if not node.here and hw.get("free_port", node.port) != node.port and not node.tunnel_is_up(known, ssh_bin):
            entry["tunnel_port"] = hw["free_port"]       # another program there uses the port, maybe someone else's x-sched
    if node.here:
        notes.append(f"this is the machine you are on. To add another one that SSH calls {node.name}, choose a name: x-sched node add {node.name} --name NAME")

    if dry_run:
        return {"ok": True, "dry_run": True, "node": node.name, "ssh": node.ssh, "hardware": hw, "node_config": entry, "warnings": notes}

    cluster_file, created, rendered = _write_node(config_path, node.name, entry, ssh_bin)
    deploy_res, error = None, ""
    if deploy:
        deploy_res, error, warnings = _deploy_node(cluster_file, node.name, ssh_bin)
        notes += warnings

    agent_cfg = json.loads((Path(rendered["state_dir"]) / f"agent-{node.name}.json").read_text(encoding="utf-8"))
    return {
        "ok": not error,
        **({"error": error} if error else {}),
        "warnings": notes,
        "node": node.name,
        "ssh": node.ssh,
        **{k: agent_cfg[k] for k in ("pool", "work", "slot_mode")},
        "replaced": node.replaced,
        "cluster_created": created,
        "cluster_config": str(cluster_file),
        "hardware": hw,
        "node_config": json.loads(cluster_file.read_text(encoding="utf-8"))["nodes"][node.name],
        "rendered": rendered,
        "deploy": deploy_res,
    }


def remove_node(
    name: str,
    *,
    config_path: str | os.PathLike[str] | None = None,
    ssh_bin: str = "ssh",
    deploy: bool = True,
) -> dict:
    """Remove a remote node from cluster.json and stop its tunnel. `deploy`: also stop its agent, and tell the running Hub."""
    listed = lambda names: ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    doc, src_path = cluster_json.load_doc_and_source(config_path)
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
    render.render_cluster({**doc, "nodes": nodes}, dry_run=True)  # a mistake in policy.json shows before anything has changed
    hub_runs, snap = daemons.is_ours(daemons.read_pid(state_dir / "pids" / "hub.pid"), str(state_dir)), {}
    if deploy and hub_runs:
        hub_url = json.loads((state_dir / "xctl.json").read_text(encoding="utf-8"))["hub"]
        snap = daemons.probe_hub(hub_url, state_dir / "keys" / "admin.key", timeout=3.0)[1] or {}
        if running := sorted({a["task"] for a in (snap.get("attempts") or {}).values() if a["host"] == name and a["state"] in ("starting", "running")}):
            rest = " and starts the other items of an array" if any(v["todo"] for t, v in (snap.get("tasks") or {}).items() if t in running) else ""
            notes.append(f"jobs still run there: {listed(running)}. They go on, but x-sched follows them{rest} only if you add the node again")
    with daemons.only_one(state_dir) if state_dir.is_dir() else nullcontext():      # the Hub may be connecting this node
        if deploy and str((node or {}).get("ssh") or "").strip() and (why := remote_agent.stop_remote_agent(name, node, ssh_bin)):
            notes.append(f"the agent there could not be stopped: {why}. Without the Hub it starts no jobs")
        connections.manage_tunnels(doc, "stop", ssh_bin=ssh_bin, only=[name])
        tpid_f.unlink(missing_ok=True)
        doc, _ = cluster_json.load_doc_and_source(src_path)      # it may have been changed while we waited
        (doc.get("nodes") or {}).pop(name, None)
        cluster_json.replace_json(src_path, doc)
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
