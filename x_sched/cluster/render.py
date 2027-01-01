"""From `cluster.json` to the files that the Hub, the agents, the dashboard and the clients read."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import secrets
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from . import cluster_json, profiles as policy_profiles


def scaffold_cluster_doc(
    host: str = "workstation",
    nodes: list[str] | tuple[str, ...] = (),
    work: str = "~/workspace",
    port: int = 18800,
    panel_port: int = 8791,
    state_dir: str = "~/.xkernel",
    cluster_name: str = "my-lab",
    policy_profile: str = "default",
    gate_mode: str | None = None,
    pin_gate_mode: str | None = None,
) -> dict:
    """Create a clean, self-explanatory `cluster.json` starter document."""
    host = (host or "workstation").strip()
    extra = [n.strip() for n in nodes if n and n.strip() and n.strip() != host]
    prof = policy_profiles.get_profile(policy_profile)
    defaults_doc: dict[str, object] = {
        "slot_mode": "shared",
        "auto_update": True,
        "policy_profile": prof["name"],
    }
    if gate_mode is not None and str(gate_mode).strip():
        defaults_doc["perf_gate_mode"] = policy_profiles.normalize_gate_mode(gate_mode, strict=True)
    if pin_gate_mode is not None and str(pin_gate_mode).strip():
        defaults_doc["pin_gate_mode"] = policy_profiles.normalize_gate_mode(pin_gate_mode, strict=True)
    nodes_doc: dict[str, dict] = {
        host: {
            "ssh": "",
            "pool": "pool:local",
            "work": work,
            "slot_mode": "owned",
            "tunnel": False,
            "baseline_cards": 1,
        }
    }
    for nd in dict.fromkeys(extra):
        name = cluster_json.node_name(nd, nodes_doc)
        nodes_doc[name] = {
            "ssh": nd,
            "pool": f"pool:{name}",
            "shared_pools": [],
            "work": "~/workspace",
            "slot_mode": "shared",
            "tunnel": True,
            "baseline_cards": 2,
            "extra_path": ["~/.local/bin"],
        }
    return {
        "cluster_name": cluster_name,
        "state_dir": state_dir,
        "hub": {
            "host": host,
            "ssh": "",
            "listen": f"127.0.0.1:{port}",
            "panel_port": panel_port,
            "work": work,
        },
        "defaults": defaults_doc,
        "nodes": nodes_doc,
        "lines": {"default": 1.0},
        "line_prefixes": {},
        "line_home": {},
    }


@dataclass(frozen=True)
class _Node:
    """A node of cluster.json."""

    name: str
    said: dict                   # its settings
    ssh: str                     # '' for this computer
    pool: str
    work: str
    slot_mode: str

    @property
    def gpus(self) -> dict:
        return self.said.get("gpus") or {}

    @property
    def runs_on_colab(self) -> bool:
        return not self.ssh and "colab" in (self.said.get("capabilities") or ())

    @property
    def baseline_cards(self) -> int:
        n = self.said.get("baseline_cards")
        return int(n) if isinstance(n, int) and n > 0 else 0


@dataclass(frozen=True)
class _Cluster:
    """What cluster.json says, with the defaults filled in."""

    doc: dict
    state_dir: Path
    control_host: str            # the node that has the Hub
    bind_host: str
    hub_port: int
    panel_port: int
    work: str                    # the workspace on this computer
    nodes: dict[str, _Node]

    def key_file(self, who: str) -> str:
        return str(self.state_dir / "keys" / f"{who}.key")

    @property
    def hub_url(self) -> str:
        """Where commands on the computer of the Hub reach it."""
        host = "127.0.0.1" if self.bind_host in ("127.0.0.1", "0.0.0.0", "localhost") else self.bind_host
        return f"http://{host}:{self.hub_port}"


def _pool_id(name) -> str:
    return name if str(name).startswith("pool:") else f"pool:{name}"


def _read(doc: dict) -> _Cluster:
    """Check the settings and fill in the defaults."""
    cluster_json.check(doc)
    hub, defaults = dict(doc.get("hub") or {}), dict(doc.get("defaults") or {})
    control_host, hub_work = str(hub.get("host") or "workstation").strip(), str(hub.get("work") or "~/workspace")
    bind_host, hub_port = cluster_json.parse_host_port(str(hub.get("listen") or "127.0.0.1:18800").strip(), 18800)
    only_node = {"ssh": str(hub.get("ssh") or ""), "pool": "pool:local", "work": hub_work, "slot_mode": "owned", "tunnel": False}
    panel_port = hub.get("panel_port")
    nodes = {}
    for name, said in (dict(doc.get("nodes") or {}) or {control_host: only_node}).items():
        said = said or {}
        ssh = str(said.get("ssh") or "").strip()
        pool = str(said.get("pool") or ("local" if name == control_host and not ssh else name)).strip()
        slot_mode = said.get("slot_mode") or defaults.get("slot_mode") or ("shared" if ssh else "owned")
        nodes[name] = _Node(name, said, ssh, _pool_id(pool), str(said.get("work") or ("~/workspace" if ssh else hub_work)), str(slot_mode))
    return _Cluster(doc, cluster_json.state_dir_of(doc), control_host, bind_host, hub_port,
                    8791 if panel_port is None else int(float(panel_port)), hub_work, nodes)


def _colab_agent(cluster: _Cluster) -> dict:
    """What the agent of a node needs that has its jobs run on machines of Google Colab: how to start, use and stop one, and which are up."""
    command, records = [sys.executable, "-m", "x_sched.kernel.colab"], cluster.state_dir / "colab"
    return {"gpu_source": "", "gpus_file": str(records / "up.json"), "telemetry_statusfile": str(records / "gpu-status.json"), "release_idle_s": 600,
            "acquire_cmd": shlex.join([*command, "acquire"]) + " {index}", "release_cmd": shlex.join([*command, "release"]) + " {index}",
            "exec_wrapper": [*command, "run"]}


def _agent_json(cluster: _Cluster, node: _Node) -> dict:
    """agent-<node>.json: where the agent finds the Hub and its files, and what it may use of the machine."""
    said, defaults = node.said, cluster.doc.get("defaults") or {}
    state_dir = str(said.get("state_dir") or "~/.xkernel") if node.ssh else str(cluster.state_dir)
    if node.ssh and not said.get("tunnel", True):
        hub_url = f"http://{cluster.bind_host}:{cluster.hub_port}"
    else:
        hub_url = f"http://127.0.0.1:{int(float(node.ssh and said.get('tunnel_port') or cluster.hub_port))}"
    ram_gib = int(float(said.get("ram_gib") or (64 if node.ssh else 24)))
    mem_floor, disk_floor = said.get("mem_floor_gib"), said.get("disk_floor_gib")
    always = {
        "host": node.name,
        "id": node.name,
        "hub": str(said.get("hub_url") or hub_url),
        "key_file": f"{state_dir}/keys/{node.name}.key",
        "root": f"{state_dir}/agent-{node.name}",
        "work": node.work,
        "pool": node.pool,
        "slot_mode": node.slot_mode,
        "gpu_source": str(said.get("gpu_source") or "nvidia-smi:"),
        "cpu": int(float(said.get("cpu") or os.cpu_count() or 8)),
        "ram_gib": ram_gib,
        "mem_floor_gib": float(mem_floor) if mem_floor is not None else round(min(16.0, max(1.5, ram_gib * 0.1)), 1),
        "disk_path": node.work,
        "disk_min_gb": float(disk_floor) if disk_floor is not None else 1.0,
        "auto_update": bool(said.get("auto_update", defaults.get("auto_update", True))),
    }
    if_set = {
        "shared_pools": [_pool_id(name) for name in said.get("shared_pools") or ()],
        "quota_group": str(said.get("quota_group") or ""),
        "extra_path": list(said.get("extra_path") or ()),
        "capabilities": list(said.get("capabilities") or ()),
        "extra_disk_floors": {path: float(v or 0) for path, v in (said.get("disk_floors_gib") or {}).items()},
        # from `x-sched node add` or the first `up`. An agent that does not know of its GPUs offers none
        "gpus": {str(i): dict(gpu) if isinstance(gpu, dict) else {"limit_gib": float(gpu or 0)} for i, gpu in node.gpus.items()},
        **{key: said.get(key) for key in ("tier", "gpu_total_gib", "sample_s", "job_machine", "code_sync")},
        "env": {str(k): str(v) for k, v in (said.get("env") or {}).items()},
    }
    colab = _colab_agent(cluster) if node.runs_on_colab else {}
    # agent_extra: any other setting of the agent, like hub_extra for the Hub
    return always | {k: v for k, v in if_set.items() if v not in (None, "", [], {})} | colab | (said.get("agent_extra") or {})


def _read_policy(path: Path) -> dict:
    """policy.json as it is. The Hub writes it, and so do people."""
    try:
        policy = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(policy, dict):
            return policy
        why = "it has to begin with { and end with }"
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        why = str(exc)
    raise cluster_json.ClusterConfigError(f"Cannot read {path}: {why}. It says which GPUs are lent, so x-sched does not replace it. "
                                          "Correct it, or delete it to begin without rules.")


def _policy_json(cluster: _Cluster, before: dict) -> dict:
    """policy.json: the rules that change while the Hub runs. What the file said `before` stays."""
    machines = dict(before.get("machines") or {})
    for node in cluster.nodes.values():
        rules = machines[node.name] = dict(machines.get(node.name) or {})
        rules.setdefault("label", str(node.said.get("label") or node.name))
        rules.setdefault("mode", str(node.said.get("mode") or "balanced"))
        if node.baseline_cards and node.gpus:
            rules.setdefault("base_cards", node.baseline_cards)
        rules.setdefault("own_whole", node.slot_mode == "owned")
    lines = {**(cluster.doc.get("lines") or {"default": 1.0}), **(before.get("line_weights") or {})}
    return {"revision": 1, "gpu_access": {}, **before, "line_weights": lines, "machines": machines}


_LINE_PALETTE = (("#3987e5", "#2a78d6"), ("#d95926", "#eb6834"), ("#199e70", "#1baf7a"), ("#c98500", "#eda100"),
                 ("#9b6bdf", "#8250df"), ("#d6409f", "#bf3989"), ("#2ab0c5", "#1b8fa1"))


def _machine_subtitle(node: _Node) -> str:
    """Human summary for the dashboard, e.g. `8× A800 80G · 128 cores · 1024 GB RAM`."""
    said, parts = node.said, []
    if node.gpus:
        first = next(iter(node.gpus.values()))
        first = first if isinstance(first, dict) else {}
        name = re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", str(first.get("name") or said.get("gpu_name") or "GPU")).strip()
        name = re.sub(r"-SXM\d.*|-PCIE.*|\s+\d+GB$", "", name, flags=re.I)
        total = first.get("total_gib") or said.get("gpu_total_gib")
        parts.append(f"{len(node.gpus)}× {name}" + (f" {round(float(total))}G" if total else ""))
    else:
        parts.append("CPU only")
    if said.get("cpu"):
        parts.append(f"{int(float(said['cpu']))} cores")
    if said.get("ram_gib"):
        parts.append(f"{round(float(said['ram_gib']))} GB RAM")
    return " · ".join(parts)


def _dash_lines(line_weights: dict, doc: dict) -> list[dict]:
    """Dashboard line legend with stable colors; prefixes come from `line_prefixes` ({prefix: line})."""
    names = dict(doc.get("line_names") or {})
    prefixes: dict[str, list[str]] = {}
    for pref, target in (doc.get("line_prefixes") or {}).items():
        prefixes.setdefault(str(target).strip().lower(), []).append(str(pref))
    out = []
    ids = [str(k).strip().lower() for k in line_weights if str(k).strip().lower() not in ("other",)]
    for i, lid in enumerate(ids):
        dark, light = _LINE_PALETTE[i % len(_LINE_PALETTE)]
        label = names.get(lid) or (lid.upper() if len(lid) <= 3 else lid.replace("-", " ").replace("_", " ").title())
        out.append({"id": lid, "name": label, "dark": dark, "light": light, "prefixes": prefixes.get(lid, [])})
    out.append({"id": "other", "name": "Other", "dark": "#8a8f99", "light": "#6b7280", "prefixes": []})
    return out


def _dashboard_json(cluster: _Cluster, policy: dict) -> dict:
    """dashboard.config.json: the order, the names and the colors of machines and lines."""
    machines = {}
    for name, node in cluster.nodes.items():
        rules = policy["machines"][name]
        machines[name] = {"name": rules["label"], "subtitle": _machine_subtitle(node), "own_whole": bool(rules["own_whole"])}
    return {"order": [name for name, node in cluster.nodes.items() if not node.said.get("retired")], "roles": {"local": cluster.control_host},
            "lines": _dash_lines(policy["line_weights"], cluster.doc), "machines": machines}


def _hub_json(cluster: _Cluster, modes: dict[str, str], reconnect: str) -> dict:
    """hub.json. `reconnect`: the command that connects silent nodes again, or ''."""
    doc, nodes = cluster.doc, cluster.nodes
    section = lambda key: dict(doc.get(key) or {})
    pools: dict[str, dict] = {}
    for node in nodes.values():
        data = {"data": str(node.said["data"])} if node.said.get("data") else {}
        pools.setdefault(node.pool, {"ssh": node.ssh, "work": node.work, **data})
        for name in node.said.get("shared_pools") or ():
            pools.setdefault(_pool_id(name), {"ssh": node.ssh})
    control_pool = nodes.get(cluster.control_host, next(iter(nodes.values()))).pool
    prime = [name for name, node in nodes.items() if node.said.get("prime")] or ([cluster.control_host] if [*nodes] == [cluster.control_host] else [])
    hub = {
        "listen": f"{cluster.bind_host}:{cluster.hub_port}",
        "db": str(cluster.state_dir / "hub.db"),
        "archive_dir": str(cluster.state_dir / "archive"),
        "code_dir": str(cluster.state_dir / "code"),
        "policy_path": str(cluster.state_dir / "policy.json"),
        "control_host": cluster.control_host,
        "colab_relay_pool": control_pool,
        **modes,
        "script_path_guard": cluster_json.script_path_guard(doc),
        "strict_outputs": cluster_json.profile_switch("strict_outputs", doc),
        "admins": ["admin", "panel"],
        "keys": {who: cluster.key_file(who) for who in _key_names(cluster)},
        "pools_of_host": {name: node.pool for name, node in nodes.items()},
        "pools": pools,
        "line_home": section("line_home"),
        "host_aliases": section("host_aliases"),
        "policy_twins": section("policy_twins"),
        "relay": {"local_pools": list(dict.fromkeys(node.pool for node in nodes.values() if not node.ssh)) or [control_pool],
                  "home_alias": section("home_alias"), **section("relay")},
        "pin_soften": {"enabled": True, "debug_max_24h": 2, "debug_max_est_s": 3600, "vram_min_gib": 22.0, "hw_fairness_group": True, **section("pin_soften")},
        "solver": {"cpu_control_hosts": [], "prime_hosts": prime, "host_baseline": {name: node.baseline_cards for name, node in nodes.items() if node.baseline_cards},
                   **section("solver")},
    }
    if reconnect and (ssh_of := {name: node.ssh for name, node in nodes.items() if node.ssh}):
        hub.update(revive=dict.fromkeys(ssh_of, reconnect), revive_after_s=75, revive_backoff_s=[15, 300], ssh_of=ssh_of)
    if doc.get("drive"):
        hub["drive"] = section("drive")
    if doc.get("booking_quota_group"):
        hub["booking_quota_group"] = str(doc["booking_quota_group"])
    if doc.get("colab_deny_inputs"):
        hub["colab_deny_inputs"] = list(doc["colab_deny_inputs"])
    return hub | section("hub_extra")


def _key_names(cluster: _Cluster) -> list[str]:
    """Who has a key: the user, the dashboard and every node."""
    return list(dict.fromkeys(["admin", "panel", *cluster.nodes]))


def _client_json(cluster: _Cluster) -> dict:
    """xctl.json: how commands on this computer reach the Hub."""
    patterns = [str(x) for x in cluster.doc.get("code_exclude") or ()]
    return {
        "hub": cluster.hub_url,
        "id": "admin",
        "key_file": cluster.key_file("admin"),
        "state_dir": str(cluster.state_dir),
        "cluster_config": str(cluster.state_dir / "cluster.json"),
        "panel_port": cluster.panel_port,
        "work": os.path.abspath(os.path.expanduser(cluster.work)),
        **({"code_exclude": patterns} if patterns else {}),
    }


def _env_sh(cluster: _Cluster, modes: dict[str, str]) -> str:
    values = {"XK_STATE_DIR": cluster.state_dir, "XK_CLUSTER_CONFIG": cluster.state_dir / "cluster.json", "XK_HUB": cluster.hub_url, "XK_KEY_FILE": cluster.key_file("admin"),
              **{f"XK_{name.upper()}": value for name, value in modes.items()}}
    return "# Generated by x-sched — source in ~/.bashrc or ~/.zshrc\n" + "".join(f"export {name}={shlex.quote(str(value))}\n" for name, value in values.items())


def _write(cluster: _Cluster, files: dict[str, dict | str]) -> str:
    """Write these files and the keys that are missing. Return a warning if other accounts can open the state directory."""
    keys = cluster.state_dir / "keys"
    if not cluster.state_dir.is_dir():
        cluster.state_dir.mkdir(mode=0o700, parents=True)
    keys.mkdir(mode=0o700, exist_ok=True)
    os.chmod(keys, 0o700)
    for path in map(Path, map(cluster.key_file, _key_names(cluster))):
        if not path.exists():
            cluster_json.replace_file(path, secrets.token_hex(32) + "\n")
        os.chmod(path, 0o600)
    for name, content in files.items():
        if isinstance(content, str):
            cluster_json.replace_file(cluster.state_dir / name, content)
        else:
            cluster_json.replace_json(cluster.state_dir / name, content)
    cluster_json.reset_profile_cache()
    return make_private(cluster.state_dir)


def render_cluster(doc_or_path: dict | str | os.PathLike[str], dry_run: bool = False, ssh_bin: str = "ssh", local_only: bool = False) -> dict:
    """Idempotently compile `cluster.json` into `hub.json`, `policy.json`, `agent-*.json`, `keys/`, and `env.sh`.
    `local_only`: the Hub does not connect to the other nodes on its own."""
    doc, source = cluster_json.load_doc_and_source(doc_or_path)
    cluster, modes = _read(doc), policy_profiles.resolve_policy(cluster_profile=doc, env={})
    state_dir = cluster.state_dir
    policy = _policy_json(cluster, _read_policy(state_dir / "policy.json"))
    reconnect = shlex.join([sys.executable, "-m", "x_sched.cluster.reconnect", "--ssh-bin", ssh_bin, str(state_dir)]) + " {hosts}"
    files = {
        "cluster.json": doc,
        "policy.json": policy,
        "dashboard.config.json": _dashboard_json(cluster, policy),
        "hub.json": _hub_json(cluster, modes, "" if local_only else reconnect),
        **{f"agent-{name}.json": _agent_json(cluster, node) for name, node in cluster.nodes.items()},
        "env.sh": _env_sh(cluster, modes),
        "xctl.json": _client_json(cluster),
    }
    names = list(files)
    if source and source.resolve() == (state_dir / "cluster.json").resolve():
        del files["cluster.json"]
    open_to_others = "" if dry_run else _write(cluster, files)
    return {
        "ok": True,
        "dry_run": dry_run,
        "state_dir": str(state_dir),
        "cluster_config": str(state_dir / "cluster.json"),
        "hub_json": str(state_dir / "hub.json"),
        "policy_json": str(state_dir / "policy.json"),
        "env_sh": str(state_dir / "env.sh"),
        "xctl_json": str(state_dir / "xctl.json"),
        "hub_url": cluster.hub_url,
        "panel_port": cluster.panel_port,
        **modes,
        "hosts": list(cluster.nodes),
        "written": [] if dry_run else [str(state_dir / name) for name in names],
        "warnings": [open_to_others] if open_to_others else [],
    }


# What x-sched keeps in its state directory. Anything else there means that the directory has another use as well.
_STATE_DIRS = ("keys", "logs", "pids", "archive", "code")
_STATE_NAMES = (*_STATE_DIRS, "*.json", "*.jsonl", "*.db*", "*.sqlite*", "*.lock", "env.sh", "hooks.py", "agent.py*", "agent-*", "agents", "colab", "efficiency",
                "envs", "git-mirror", "guard", "_xpool")           # the last one is from 3.4


def make_private(state_dir: Path) -> str:
    """Close the state directory to other accounts: it holds job commands, logs and the job database, and shared
    servers often run with umask 022. Return a warning if it has to stay open."""
    for name in _STATE_DIRS:                         # before a daemon creates them with its own umask
        (state_dir / name).mkdir(mode=0o700, exist_ok=True)
    own = (state_dir == Path("~/.xkernel").expanduser().resolve()
           or all(any(fnmatch.fnmatch(p.name, pat) for pat in _STATE_NAMES) for p in state_dir.iterdir()))
    targets = [(state_dir, 0o700)] if own else []
    targets += [(d, 0o700) for name in (*_STATE_DIRS, "agent-*") for d in state_dir.glob(name) if d.is_dir()]
    targets += [(f, 0o600) for pat in ("*.json", "*.db*", "*.sqlite*", "env.sh") for f in state_dir.glob(pat) if f.is_file()]
    for path, mode in targets:
        try:
            if not path.is_symlink():
                os.chmod(path, mode)
        except OSError:
            pass
    if state_dir.stat().st_mode & 0o077:
        why = "" if own else " It also holds other files, so x-sched left its mode alone."
        return (f"other accounts on this machine can open {state_dir}.{why} Set state_dir to a directory of its own, "
                f"or run: chmod 700 {shlex.quote(str(state_dir))}")
    return ""
