"""From `cluster.json` to the files that the Hub, the agents, the dashboard and the clients read."""
from __future__ import annotations

import fnmatch
import json
import os
import re
import secrets
import shlex
import sys
from pathlib import Path

from ..gates import profiles as policy_profiles
from . import cluster_json


def config_arg(cluster_file: Path) -> str:
    """What a command that we suggest needs to work on this cluster: nothing, if x-sched finds it by itself."""
    found = cluster_json.find_cluster_config()
    return "" if found and found.resolve() == cluster_file.resolve() else f" --config {shlex.quote(str(cluster_file))}"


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


def _check_node(h: str, node: dict) -> None:
    """People write these settings by hand. "50GB" would end in a traceback here, or stop the agent."""
    wrong = lambda key, want, value: cluster_json.ClusterConfigError(f"In cluster.json, {key} has to be {want}, not {json.dumps(value)}")
    if not isinstance(node, dict):
        raise wrong(f"node {h}", f'like {{"ssh": "{h}"}}', node)
    floors, gpus = node.get("disk_floors_gib") or {}, node.get("gpus")
    if not isinstance(floors, dict):
        raise wrong(f"disk_floors_gib of node {h}", 'like {"/data": 50}', floors)
    numbers = {k: node.get(k) for k in ("cpu", "ram_gib", "mem_floor_gib", "disk_floor_gib", "tunnel_port", "gpu_total_gib")}
    numbers.update({f'disk_floors_gib "{path}"': v for path, v in floors.items()})
    for i, g in gpus.items() if isinstance(gpus, dict) else ():
        numbers.update({f'{k} of GPU {i}': g.get(k) for k in ("total_gib", "limit_gib")} if isinstance(g, dict) else {f"GPU {i}": g})
    for key, value in numbers.items():
        try:
            float(value or 0)
        except (TypeError, ValueError):
            raise wrong(f"{key} of node {h}", "a number", value) from None


_LINE_PALETTE = (("#3987e5", "#2a78d6"), ("#d95926", "#eb6834"), ("#199e70", "#1baf7a"), ("#c98500", "#eda100"),
                 ("#9b6bdf", "#8250df"), ("#d6409f", "#bf3989"), ("#2ab0c5", "#1b8fa1"))


def _machine_subtitle(ncfg: dict, gpus_cfg: dict) -> str:
    """Human summary for the dashboard, e.g. `8× A800 80G · 128 cores · 1024 GB RAM`."""
    parts = []
    if gpus_cfg:
        first = next(iter(gpus_cfg.values()))
        first = first if isinstance(first, dict) else {}
        name = re.sub(r"^(NVIDIA\s+)?(GeForce\s+)?", "", str(first.get("name") or ncfg.get("gpu_name") or "GPU")).strip()
        name = re.sub(r"-SXM\d.*|-PCIE.*|\s+\d+GB$", "", name, flags=re.I)
        total = first.get("total_gib") or ncfg.get("gpu_total_gib")
        parts.append(f"{len(gpus_cfg)}× {name}" + (f" {int(round(float(total)))}G" if total else ""))
    else:
        parts.append("CPU only")
    if ncfg.get("cpu"):
        parts.append(f"{int(ncfg['cpu'])} cores")
    if ncfg.get("ram_gib"):
        parts.append(f"{int(round(float(ncfg['ram_gib'])))} GB RAM")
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


def render_cluster(doc_or_path: dict | str | os.PathLike[str], dry_run: bool = False, ssh_bin: str = "ssh", local_only: bool = False) -> dict:
    """Idempotently compile `cluster.json` into `hub.json`, `policy.json`, `agent-*.json`, `keys/`, and `env.sh`.
    `local_only`: the Hub does not connect to the other nodes on its own."""
    doc, src_path = cluster_json._load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    keys_dir = state_dir / "keys"

    hub_sec = dict(doc.get("hub") or {})
    defaults = dict(doc.get("defaults") or {})
    ctrl_host = str(hub_sec.get("host") or "workstation").strip()
    listen = str(hub_sec.get("listen") or "127.0.0.1:18800").strip()
    bind_host, hub_port = cluster_json._parse_host_port(listen, 18800)
    panel_port = int(hub_sec.get("panel_port", 8791))
    hub_work = str(hub_sec.get("work") or "~/workspace")

    raw_nodes = dict(doc.get("nodes") or {})
    if not raw_nodes:
        raw_nodes[ctrl_host] = {
            "ssh": str(hub_sec.get("ssh") or ""),
            "pool": "pool:local",
            "work": hub_work,
            "slot_mode": "owned",
            "tunnel": False,
        }

    all_hosts = list(raw_nodes.keys())
    key_principals = ["admin", "panel"] + [h for h in all_hosts if h not in ("admin", "panel")]

    pools_of_host: dict[str, str] = {}
    pools_cfg: dict[str, dict] = {}
    host_baseline: dict[str, int] = {}
    prime_hosts: list[str] = []
    cpu_control_hosts: list[str] = list((doc.get("solver") or {}).get("cpu_control_hosts") or [])
    local_pools: list[str] = []
    agent_cfgs: dict[str, dict] = {}

    for h, ncfg in raw_nodes.items():
        _check_node(h, ncfg or {})
        ncfg = dict(ncfg or {})
        ssh_target = str(ncfg.get("ssh") or "").strip()
        is_local = (ssh_target == "")
        raw_pool = str(ncfg.get("pool") or ("pool:local" if h == ctrl_host and is_local else f"pool:{h}")).strip()
        pool_id = raw_pool if raw_pool.startswith("pool:") else f"pool:{raw_pool}"
        pools_of_host[h] = pool_id

        p_entry: dict[str, object] = {"ssh": ssh_target}
        work_dir = str(ncfg.get("work") or (hub_work if is_local else "~/workspace"))
        p_entry["work"] = work_dir
        if ncfg.get("data"):
            p_entry["data"] = str(ncfg["data"])
        pools_cfg.setdefault(pool_id, p_entry)
        if is_local and pool_id not in local_pools:
            local_pools.append(pool_id)

        for sp in ncfg.get("shared_pools") or ():
            sp_id = sp if str(sp).startswith("pool:") else f"pool:{sp}"
            pools_cfg.setdefault(sp_id, {"ssh": ssh_target})

        if isinstance(ncfg.get("baseline_cards"), int) and ncfg["baseline_cards"] > 0:
            host_baseline[h] = int(ncfg["baseline_cards"])
        if ncfg.get("prime"):
            prime_hosts.append(h)

        remote_root = str(ncfg.get("state_dir") or "~/.xkernel")
        tunnel = bool(ncfg.get("tunnel", not is_local))
        near_port = int(ncfg.get("tunnel_port") or hub_port) if tunnel and not is_local else hub_port
        default_hub_url = f"http://127.0.0.1:{near_port}" if (is_local or tunnel) else f"http://{bind_host}:{hub_port}"
        hub_url = str(ncfg.get("hub_url") or default_hub_url)

        ram_gib = int(ncfg.get("ram_gib") or (24 if is_local else 64))
        default_mem_floor = round(min(16.0, max(1.5, ram_gib * 0.1)), 1)
        acfg: dict[str, object] = {
            "host": h,
            "id": h,
            "hub": hub_url,
            "key_file": str(keys_dir / f"{h}.key") if is_local else f"{remote_root}/keys/{h}.key",
            "root": str(state_dir / f"agent-{h}") if is_local else f"{remote_root}/agent-{h}",
            "work": work_dir,
            "pool": pool_id,
            "slot_mode": str(ncfg.get("slot_mode") or defaults.get("slot_mode") or ("owned" if is_local else "shared")),
            "gpu_source": str(ncfg.get("gpu_source") or "nvidia-smi:"),
            "cpu": int(ncfg.get("cpu") or (os.cpu_count() or 8)),
            "ram_gib": ram_gib,
            "mem_floor_gib": float(ncfg.get("mem_floor_gib", default_mem_floor)),
            "disk_path": work_dir,
            "disk_min_gb": float(ncfg.get("disk_floor_gib", 1.0)),
            "auto_update": bool(ncfg.get("auto_update", defaults.get("auto_update", True))),
        }
        if ncfg.get("shared_pools"):
            acfg["shared_pools"] = [sp if str(sp).startswith("pool:") else f"pool:{sp}" for sp in ncfg["shared_pools"]]
        if ncfg.get("quota_group"):
            acfg["quota_group"] = str(ncfg["quota_group"])
        if ncfg.get("extra_path"):
            acfg["extra_path"] = list(ncfg["extra_path"])
        if ncfg.get("capabilities"):
            acfg["capabilities"] = list(ncfg["capabilities"])
        if ncfg.get("disk_floors_gib"):
            acfg["extra_disk_floors"] = {path: float(v or 0) for path, v in ncfg["disk_floors_gib"].items()}
        # GPU inventory probed by `x-sched node add` / first-run `up` must reach the agent, otherwise it registers zero GPU slots.
        if isinstance(ncfg.get("gpus"), dict) and ncfg["gpus"]:
            acfg["gpus"] = {str(i): (dict(v) if isinstance(v, dict) else {"limit_gib": float(v)}) for i, v in ncfg["gpus"].items()}
        for k in ("tier", "gpu_total_gib", "sample_s", "job_machine", "code_sync"):
            if ncfg.get(k) not in (None, ""):
                acfg[k] = ncfg[k]
        if isinstance(ncfg.get("env"), dict) and ncfg["env"]:
            acfg["env"] = {str(k): str(v) for k, v in ncfg["env"].items()}
        if isinstance(ncfg.get("agent_extra"), dict):          # escape hatch for any other agent.json key (like hub_extra)
            acfg.update(ncfg["agent_extra"])
        agent_cfgs[h] = acfg

    ctrl_pool = pools_of_host.get(ctrl_host) or next(iter(pools_of_host.values()), "pool:local")
    if not local_pools:
        local_pools = [ctrl_pool]
    if not prime_hosts and ctrl_host in raw_nodes and len(raw_nodes) == 1:
        prime_hosts = [ctrl_host]

    policy_path = state_dir / "policy.json"
    existing_policy: dict = {}
    if policy_path.is_file():
        try:
            existing_policy = json.loads(policy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing_policy = {}

    line_weights = dict(doc.get("lines") or {"default": 1.0})
    line_weights.update(existing_policy.get("line_weights") or {})
    machines_pol = dict(existing_policy.get("machines") or {})
    dash_machines: dict[str, dict] = {}
    for h, ncfg in raw_nodes.items():
        ncfg = dict(ncfg or {})
        own_whole = str(ncfg.get("slot_mode") or defaults.get("slot_mode") or "") == "owned"
        cur_m = dict(machines_pol.get(h) or {})
        cur_m.setdefault("label", str(ncfg.get("label") or h))
        cur_m.setdefault("mode", str(ncfg.get("mode") or "balanced"))
        gpus_cfg = ncfg.get("gpus") if isinstance(ncfg.get("gpus"), dict) else {}
        if "base_cards" not in cur_m and h in host_baseline and gpus_cfg:
            cur_m["base_cards"] = host_baseline[h]
        cur_m.setdefault("own_whole", own_whole)
        machines_pol[h] = cur_m
        dash_machines[h] = {
            "label": cur_m["label"],
            "name": cur_m["label"],
            "subtitle": _machine_subtitle(ncfg, gpus_cfg),
            "gpu_count": len(gpus_cfg),
            "allowed_gpus": [str(x) for x in (ncfg.get("allowed_gpus") if ncfg.get("allowed_gpus") is not None else sorted(gpus_cfg, key=lambda k: (len(str(k)), str(k))))],
            "cpu_total": int(ncfg.get("cpu") or 0) or None,
            "own_whole": bool(cur_m.get("own_whole", own_whole)),
            "retired": bool(ncfg.get("retired", False)),
        }
    dash_doc = {
        "version": 2,
        "order": [h for h in raw_nodes if not dash_machines[h]["retired"]],
        "roles": {"local": ctrl_host},
        "lines": _dash_lines(line_weights, doc),
        "machines": dash_machines,
    }

    policy_doc = dict(existing_policy)
    policy_doc.setdefault("revision", 1)
    policy_doc.setdefault("gpu_access", {})
    policy_doc["line_weights"] = line_weights
    policy_doc["machines"] = machines_pol

    resolved_policy = policy_profiles.resolve_policy(cluster_profile=doc, env={})
    policy_name = resolved_policy["policy_profile"]
    gate_mode = resolved_policy["perf_gate_mode"]
    pin_mode = resolved_policy["pin_gate_mode"]

    hub_cfg: dict[str, object] = {
        "listen": f"{bind_host}:{hub_port}",
        "db": str(state_dir / "hub.db"),
        "archive_dir": str(state_dir / "archive"),
        "policy_path": str(policy_path),
        "control_host": ctrl_host,
        "colab_relay_pool": ctrl_pool,
        "policy_profile": policy_name,
        "perf_gate_mode": gate_mode,
        "pin_gate_mode": pin_mode,
        "script_path_guard": cluster_json.script_path_guard(doc),
        "strict_outputs": cluster_json.profile_switch("strict_outputs", doc),
        "admins": ["admin", "panel"],
        "keys": {who: str(keys_dir / f"{who}.key") for who in key_principals},
        "pools_of_host": pools_of_host,
        "pools": pools_cfg,
        "line_home": dict(doc.get("line_home") or {}),
        "host_aliases": dict(doc.get("host_aliases") or {}),
        "policy_twins": dict(doc.get("policy_twins") or {}),
        "relay": {
            "local_pools": local_pools,
            "home_alias": dict(doc.get("home_alias") or {}),
            **dict(doc.get("relay") or {}),
        },
        "pin_soften": {
            "enabled": True,
            "debug_max_24h": 2,
            "debug_max_est_s": 3600,
            "vram_min_gib": 22.0,
            "hw_fairness_group": True,
            **dict(doc.get("pin_soften") or {}),
        },
        "solver": {
            "cpu_control_hosts": cpu_control_hosts,
            "prime_hosts": prime_hosts,
            "host_baseline": host_baseline,
            **dict(doc.get("solver") or {}),
        },
    }
    if remote := {h: ssh for h, n in raw_nodes.items() if (ssh := str((n or {}).get("ssh") or "").strip()) and not local_only}:
        again = shlex.join([sys.executable, "-m", "x_sched.cluster.reconnect", "--ssh-bin", ssh_bin, str(state_dir)]) + " {hosts}"
        hub_cfg.update(revive=dict.fromkeys(remote, again), revive_after_s=75, revive_backoff_s=[15, 300], ssh_of=remote)
    if doc.get("booking_quota_group"):
        hub_cfg["booking_quota_group"] = str(doc["booking_quota_group"])
    if doc.get("colab_deny_inputs"):
        hub_cfg["colab_deny_inputs"] = list(doc["colab_deny_inputs"])
    if doc.get("gates") or defaults.get("gates"):
        hub_cfg["gates"] = list(doc.get("gates") or defaults.get("gates") or [])
    if isinstance(doc.get("hub_extra"), dict):
        hub_cfg.update(doc["hub_extra"])

    cluster_out = state_dir / "cluster.json"
    env_sh_path = state_dir / "env.sh"
    hub_url_client = f"http://127.0.0.1:{hub_port}" if bind_host in ("127.0.0.1", "0.0.0.0", "localhost") else f"http://{bind_host}:{hub_port}"
    env_sh_text = (
        "# Generated by x-sched — source in ~/.bashrc or ~/.zshrc\n"
        f"export XK_STATE_DIR={shlex.quote(str(state_dir))}\n"
        f"export XK_CLUSTER_CONFIG={shlex.quote(str(cluster_out))}\n"
        f"export XK_HUB={shlex.quote(hub_url_client)}\n"
        f"export XK_KEY_FILE={shlex.quote(str(keys_dir / 'admin.key'))}\n"
        f"export XK_POLICY_PROFILE={shlex.quote(policy_name)}\n"
        f"export XK_PERF_GATE_MODE={shlex.quote(gate_mode)}\n"
        f"export XK_PIN_GATE_MODE={shlex.quote(pin_mode)}\n"
    )

    written: list[str] = []
    open_to_others = ""
    if not dry_run:
        if not state_dir.is_dir():
            state_dir.mkdir(mode=0o700, parents=True)
        keys_dir.mkdir(exist_ok=True)
        os.chmod(keys_dir, 0o700)

        for who in key_principals:
            kp = keys_dir / f"{who}.key"
            if not kp.exists():
                kp.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
            os.chmod(kp, 0o600)

        def _atomic_json(target: Path, payload: dict) -> None:
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, target)
            written.append(str(target))

        if src_path is None or src_path.resolve() != cluster_out.resolve():
            _atomic_json(cluster_out, doc)
        else:
            written.append(str(cluster_out))

        _atomic_json(policy_path, policy_doc)
        _atomic_json(state_dir / "dashboard.config.json", dash_doc)
        _atomic_json(state_dir / "hub.json", hub_cfg)
        for h, acfg in agent_cfgs.items():
            _atomic_json(state_dir / f"agent-{h}.json", acfg)

        env_sh_path.write_text(env_sh_text, encoding="utf-8")
        os.chmod(env_sh_path, 0o600)
        written.append(str(env_sh_path))

        xctl_cfg_path = state_dir / "xctl.json"
        xctl_doc = {
            "hub": hub_url_client,
            "id": "admin",
            "key_file": str(keys_dir / "admin.key"),
            "state_dir": str(state_dir),
            "cluster_config": str(cluster_out),
            "panel_port": panel_port,
            "work": os.path.abspath(os.path.expanduser(hub_work)),
            **({"code_exclude": [re.compile(str(x)).pattern for x in doc["code_exclude"]]} if doc.get("code_exclude") else {}),
        }
        _atomic_json(xctl_cfg_path, xctl_doc)
        open_to_others = _make_private(state_dir)
        cluster_json.reset_profile_cache()

    return {
        "ok": True,
        "dry_run": dry_run,
        "state_dir": str(state_dir),
        "cluster_config": str(cluster_out),
        "hub_json": str(state_dir / "hub.json"),
        "policy_json": str(policy_path),
        "env_sh": str(env_sh_path),
        "xctl_json": str(state_dir / "xctl.json"),
        "hub_url": hub_url_client,
        "panel_port": panel_port,
        "policy_profile": policy_name,
        "perf_gate_mode": gate_mode,
        "pin_gate_mode": pin_mode,
        "hosts": all_hosts,
        "written": written,
        "warnings": [open_to_others] if open_to_others else [],
    }


# What x-sched keeps in its state directory. Anything else there means that the directory has another use as well.
_STATE_DIRS = ("keys", "logs", "pids", "archive", "code")
_STATE_NAMES = (*_STATE_DIRS, "*.json", "*.jsonl", "*.db*", "*.sqlite*", "*.lock", "env.sh", "agent.py*", "agent-*", "agents", "colab", "git-mirror")


def _make_private(state_dir: Path) -> str:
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
