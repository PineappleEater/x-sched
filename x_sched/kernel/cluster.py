#!/usr/bin/env python3
"""Declarative 1-file cluster configuration (`cluster.json`) & lifecycle manager.

Unifies GitHub `x-sched` and local lab workspaces so every user/team runs the
exact same scheduler codebase while customizing topology, pools, SSH aliases,
UI mappings, and line rules in a single `cluster.json` file.

Search order for `load_cluster_profile()`:
  1. Explicit `path` argument
  2. `$XK_CLUSTER_CONFIG` (set to `"none"` to force empty defaults in tests)
  3. `$XK_STATE_DIR/cluster.json` or `~/.xkernel/cluster.json`
  4. `<workspace>/experiments/plans/cluster.json` or `<workspace>/cluster.json`
  5. `{}` (clean generic defaults)
"""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path
from urllib.parse import urlsplit

from ..gates import profiles as policy_profiles

HERE = Path(__file__).resolve().parent
_CACHE: dict[str, object] = {"key": None, "doc": {}}
_EMPTY_LINES = frozenset({"", "other", "xkernel", "none", "unknown"})


def _candidate_paths(explicit: str | os.PathLike[str] | None = None) -> list[Path]:
    if explicit is not None:
        s = str(explicit).strip()
        p = Path(s).expanduser()
        return [] if s.lower() in ("", "none") else [p / "cluster.json" if p.is_dir() else p]
    env_cfg = os.environ.get("XK_CLUSTER_CONFIG")
    if env_cfg is not None:
        s = env_cfg.strip()
        return [] if s.lower() in ("", "none") else [Path(s).expanduser()]
    cands: list[Path] = []
    state_dir = os.environ.get("XK_STATE_DIR")
    if state_dir:
        cands.append(Path(state_dir).expanduser() / "cluster.json")
    # Workspace-local profile takes precedence over ~/.xkernel when running from a repo checkout
    ws_env = os.environ.get("PHD_WS") or os.environ.get("XK_WORKSPACE")
    if ws_env:
        ws = Path(ws_env).expanduser()
        cands.append(ws / "experiments" / "plans" / "cluster.json")
        cands.append(ws / "cluster.json")
    repo_root = HERE.parent.parent
    cands.append(repo_root / "experiments" / "plans" / "cluster.json")
    cands.append(Path("~/.xkernel/cluster.json").expanduser())
    return cands


def find_cluster_config(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    for p in _candidate_paths(explicit):
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def load_cluster_profile(path: str | os.PathLike[str] | None = None) -> dict:
    """Load `cluster.json` with `(path, mtime_ns)` caching; returns `{}` when absent."""
    p = find_cluster_config(path)
    if p is None:
        return {}
    try:
        st = p.stat()
        ck = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if _CACHE.get("key") == ck:
        return _CACHE["doc"]  # type: ignore[return-value]
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            doc = {}
    except (OSError, ValueError):
        doc = {}
    if path is None:
        _CACHE["key"] = ck
        _CACHE["doc"] = doc
    return doc


def reset_profile_cache() -> None:
    _CACHE["key"] = None
    _CACHE["doc"] = {}


def normalize_line(
    line: str | None,
    name: str = "",
    profile: dict | None = None,
    prefix_map: dict[str, str] | None = None,
) -> str:
    """Normalize project/line label from job `line` and `name` using `cluster.json` rules."""
    prof = load_cluster_profile() if profile is None else profile
    l = str(line or "").strip().lower()
    n = re.sub(r"^(xp-)+", "", str(name or "").strip().lower())

    # 1. Explicit ordered `line_rules` (supports both always-match and only_when_empty rules)
    for rule in prof.get("line_rules") or ():
        if not isinstance(rule, dict) or not rule.get("target"):
            continue
        target = str(rule["target"]).strip().lower()
        if rule.get("only_when_empty") and l not in _EMPTY_LINES:
            continue
        lines_match = {str(x).strip().lower() for x in (rule.get("lines") or ())}
        if l and l in lines_match:
            return target
        prefs = tuple(str(x).strip().lower() for x in (rule.get("prefixes") or ()) if str(x).strip())
        if prefs and n.startswith(prefs):
            return target

    # 2. Exact alias map (`line_exact`: {"old-name": "canonical"})
    exact = prof.get("line_exact") or {}
    if l and l in exact:
        return str(exact[l]).strip().lower()

    if l and l not in _EMPTY_LINES:
        return l

    # 3. Simple prefix map (`prefix_map` arg or `cluster.json` `line_prefixes`)
    pmap = prefix_map if prefix_map is not None else (prof.get("line_prefixes") or {})
    for pref, target in pmap.items():
        if pref and n.startswith(str(pref).lower()):
            return str(target).strip().lower()

    return l or "other"


def policy_settings(profile: dict | None = None, hub_cfg: dict | None = None) -> dict[str, str]:
    """Return resolved ``{'policy_profile', 'perf_gate_mode', 'pin_gate_mode'}`` (defaults to ``default``/``off``)."""
    prof = load_cluster_profile() if profile is None else profile
    return policy_profiles.resolve_policy(cluster_profile=prof, hub_cfg=hub_cfg)


def policy_profile_name(profile: dict | None = None, hub_cfg: dict | None = None) -> str:
    """Return the active policy profile name (``'default' | 'warn' | 'strict-lab'``)."""
    return policy_settings(profile=profile, hub_cfg=hub_cfg)["policy_profile"]


def perf_gate_mode(profile: dict | None = None, hub_cfg: dict | None = None) -> str:
    """Return ``'off' | 'warn' | 'enforce'`` for submit-time ``perf_gate`` checks (default: ``'off'``)."""
    return policy_settings(profile=profile, hub_cfg=hub_cfg)["perf_gate_mode"]


def pin_gate_mode(profile: dict | None = None, hub_cfg: dict | None = None) -> str:
    """Return ``'off' | 'warn' | 'enforce'`` for submit-time ``pin_policy`` checks (default: ``'off'``)."""
    return policy_settings(profile=profile, hub_cfg=hub_cfg)["pin_gate_mode"]


def stats_remote(profile: dict | None = None) -> str:
    """Return remote SSH host for `runstats` queries when local `runstats.json` is absent."""
    env_r = os.environ.get("XK_STATS_REMOTE")
    if env_r is not None:
        return env_r.strip()
    prof = load_cluster_profile() if profile is None else profile
    hub = prof.get("hub") or {}
    return str(hub.get("stats_remote") or hub.get("ssh") or "").strip()


def ui_settings(profile: dict | None = None) -> tuple[dict[str, str], tuple[str, ...], frozenset[str]]:
    """Return `(panel_to_xk, skip_hosts, own_whole_hosts)` from `cluster.json`."""
    prof = load_cluster_profile() if profile is None else profile
    ui = prof.get("ui") or {}
    panel_to_xk = {str(k): str(v) for k, v in (ui.get("panel_to_xk") or {}).items()}
    skip_raw = ui.get("skip_hosts")
    skip_hosts = tuple(str(x) for x in skip_raw) if isinstance(skip_raw, list) else ("colab",)
    own_whole = frozenset(str(x) for x in (ui.get("own_whole_hosts") or ()))
    for h, ncfg in (prof.get("nodes") or {}).items():
        if isinstance(ncfg, dict) and str(ncfg.get("slot_mode") or "") == "owned":
            own_whole |= {str(h)}
    return panel_to_xk, skip_hosts, own_whole


def ssh_aliases(profile: dict | None = None) -> dict[str, str | None]:
    """Return `{host: ssh_alias_or_None}` map for `gpu_idle_guard` / diagnostics."""
    out: dict[str, str | None] = {}
    env_raw = os.environ.get("CS_SSH_ALIASES") or os.environ.get("XK_SSH_ALIASES")
    if env_raw:
        try:
            out.update(json.loads(env_raw))
        except ValueError:
            pass
    prof = load_cluster_profile() if profile is None else profile
    for h, ncfg in (prof.get("nodes") or {}).items():
        if isinstance(ncfg, dict) and "ssh" in ncfg:
            s = str(ncfg.get("ssh") or "").strip()
            out.setdefault(str(h), s if s else None)
    for k, v in (prof.get("ssh_aliases") or {}).items():
        out[str(k)] = None if v is None or v == "" else str(v)
    return out


def home_aliases(profile: dict | None = None) -> dict[str, str]:
    """Return `{shared_pool: writable_pool}` map for `# home=` resolution."""
    prof = load_cluster_profile() if profile is None else profile
    return {str(k): str(v) for k, v in (prof.get("home_alias") or {}).items()}


def control_host(profile: dict | None = None, default: str = "hub-host") -> str:
    prof = load_cluster_profile() if profile is None else profile
    h = str(((prof.get("hub") or {}).get("host")) or "").strip()
    return h or default


def hub_work_default(profile: dict | None = None, default: str = "~/workspace") -> str:
    prof = load_cluster_profile() if profile is None else profile
    w = str(((prof.get("hub") or {}).get("work")) or "").strip()
    return w or default


def colab_relay_pool(profile: dict | None = None, default: str = "pool:hub") -> str:
    prof = load_cluster_profile() if profile is None else profile
    hub_sec = prof.get("hub") or {}
    if hub_sec.get("colab_relay_pool"):
        return str(hub_sec["colab_relay_pool"])
    ctrl = str(hub_sec.get("host") or "").strip()
    if ctrl:
        ncfg = (prof.get("nodes") or {}).get(ctrl) or {}
        if ncfg.get("pool"):
            p = str(ncfg["pool"])
            return p if p.startswith("pool:") else f"pool:{p}"
    return default


def local_pools(profile: dict | None = None) -> list[str]:
    prof = load_cluster_profile() if profile is None else profile
    relay_lp = ((prof.get("relay") or {}).get("local_pools"))
    if isinstance(relay_lp, list) and relay_lp:
        return [str(x) for x in relay_lp]
    out: list[str] = []
    for _, ncfg in (prof.get("nodes") or {}).items():
        if isinstance(ncfg, dict) and not str(ncfg.get("ssh") or "").strip() and ncfg.get("pool"):
            p = str(ncfg["pool"])
            p = p if p.startswith("pool:") else f"pool:{p}"
            if p not in out:
                out.append(p)
    return out or [colab_relay_pool(prof)]


def policy_host_maps(profile: dict | None = None) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    prof = load_cluster_profile() if profile is None else profile
    aliases = {str(k): str(v) for k, v in (prof.get("host_aliases") or {}).items()}
    twins = {str(k): tuple(str(x) for x in v) for k, v in (prof.get("policy_twins") or {}).items() if isinstance(v, (list, tuple))}
    return aliases, twins


def booking_quota_group(profile: dict | None = None) -> str:
    prof = load_cluster_profile() if profile is None else profile
    return str(prof.get("booking_quota_group") or "").strip()


def solver_defaults(profile: dict | None = None) -> dict[str, object]:
    prof = load_cluster_profile() if profile is None else profile
    slv = prof.get("solver") or {}
    prime = tuple(str(x) for x in (slv.get("prime_hosts") or ()))
    if not prime:
        prime = tuple(str(h) for h, c in (prof.get("nodes") or {}).items() if isinstance(c, dict) and c.get("prime"))
    base: dict[str, int] = {}
    for h, c in (prof.get("nodes") or {}).items():
        if isinstance(c, dict) and isinstance(c.get("baseline_cards"), int) and c["baseline_cards"] > 0:
            base[str(h)] = int(c["baseline_cards"])
    for k, v in (slv.get("host_baseline") or {}).items():
        base[str(k)] = int(v)
    cpu_ctrl = tuple(str(x) for x in (slv.get("cpu_control_hosts") or ()))
    extra_mounts = tuple(str(x) for x in (prof.get("extra_disk_mounts") or ()))
    return {
        "colab_relay_pool": colab_relay_pool(prof),
        "prime_hosts": prime,
        "host_baseline": base,
        "cpu_control_hosts": cpu_ctrl,
        "extra_disk_mounts": extra_mounts,
    }


def abs_path_regex(profile: dict | None = None) -> re.Pattern[str]:
    prof = load_cluster_profile() if profile is None else profile
    roots = [
        "data", "storage", "home", "root", "mnt", "nfs", "opt", "srv",
        "scratch", "Users", "media", "public", "share", "workspace",
    ]
    for extra in prof.get("extra_abs_roots") or ():
        s = str(extra).strip("/")
        if s and s not in roots:
            roots.append(s)
    return re.compile(r"(?<![\w$}.~-])/(" + "|".join(roots) + r")(/|\b)")


def colab_settings(profile: dict | None = None) -> dict[str, object]:
    prof = load_cluster_profile() if profile is None else profile
    c = dict(prof.get("colab") or {})
    cands = [str(x) for x in (c.get("rclone_conf_candidates") or ())]
    if c.get("rclone_conf") and str(c["rclone_conf"]) not in cands:
        cands.insert(0, str(c["rclone_conf"]))
    for d in ("~/.config/rclone/own-client.conf", "~/.xk-drive-eph/rclone.conf", "~/.config/rclone/rclone.conf"):
        if d not in cands:
            cands.append(d)
    rclone_bin = str(c.get("rclone") or "").strip()
    if not rclone_bin:
        local_rc = os.path.expanduser("~/.local/bin/rclone")
        rclone_bin = shutil.which("rclone") or ("~/.local/bin/rclone" if os.path.isfile(local_rc) else "rclone")
    rclone_conf = str(c.get("rclone_conf") or "").strip()
    if not rclone_conf:
        rclone_conf = next((p for p in cands if os.path.isfile(os.path.expanduser(p))), "~/.config/rclone/rclone.conf")
    return {
        "deny_inputs": tuple(str(x) for x in (c.get("deny_inputs") or prof.get("colab_deny_inputs") or ())),
        "extra_red_patterns": tuple(str(x) for x in (c.get("extra_red_patterns") or ())),
        "rclone": rclone_bin,
        "rclone_conf": rclone_conf,
        "rclone_conf_candidates": tuple(cands),
        "rclone_remote": str(c.get("rclone_remote") or "gdrive-own"),
        "drive_exclude_restricted_lines": frozenset(str(x).lower() for x in (c.get("drive_exclude_restricted_lines") or ())),
        "drive_sealed_subdir": str(c.get("drive_sealed_subdir") or "sealed/runs"),
        # Deployment-provided helper modules (importable via PYTHONPATH): Colab CLI bridge and Drive token renewal.
        "bridge_module": str(c.get("bridge_module") or "colab_bridge"),
        "token_renew_module": str(c.get("token_renew_module") or "source_drive"),
        # Workspace-relative helper scripts (e.g. a torch startup hook) bundled with every Colab job.
        "helpers": tuple(str(x) for x in (c.get("helpers") or ())),
    }


def script_path_guard(profile: dict | None = None) -> bool:
    """Whether path names such as `test`, `private` or `keys` mark data that jobs must not read or send elsewhere."""
    prof = load_cluster_profile() if profile is None else profile
    extra = prof.get("hub_extra") if isinstance(prof.get("hub_extra"), dict) else {}
    own = extra.get("script_path_guard", (prof.get("defaults") or {}).get("script_path_guard"))
    name = policy_profiles.resolve_policy(cluster_profile=prof, hub_cfg=extra, env={})["policy_profile"]
    return bool(policy_profiles.PROFILES[name]["script_path_guard"] if own is None else own)


def ssh_gate_group(alias: str, profile: dict | None = None) -> str:
    prof = load_cluster_profile() if profile is None else profile
    for prefix in prof.get("ssh_gate_prefixes") or ():
        p = str(prefix).strip("-")
        if p and (alias == p or alias.startswith(p + "-")):
            return p
    if re.search(r"-(h200|nas)$", alias):
        return alias.split("-", 1)[0]
    return alias


# ------------------------------------------------------------------ Compilation (`cluster.json` -> `~/.xkernel/*`)

def _parse_host_port(listen: str, default_port: int = 18800) -> tuple[str, int]:
    s = (listen or f"127.0.0.1:{default_port}").strip()
    if ":" in s:
        h, p = s.rsplit(":", 1)
        try:
            return (h or "127.0.0.1", int(p))
        except ValueError:
            pass
    return ("127.0.0.1", default_port)


def node_name(ssh_host: str, taken=()) -> str:
    """`gpu01` for `me@gpu01`: names of nodes are also names of files and pools."""
    name, full = (re.sub(r"[^a-zA-Z0-9._-]+", "-", s).strip("-") for s in (ssh_host.split("@")[-1], ssh_host))
    return (full if name in taken else name) or "node"


def config_arg(cluster_file: Path) -> str:
    """What a command that we suggest needs to work on this cluster: nothing, if x-sched finds it by itself."""
    found = find_cluster_config()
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
        name = node_name(nd, nodes_doc)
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
        "ui": {
            "panel_to_xk": {},
            "skip_hosts": ["colab"],
        },
    }


class ClusterConfigMissing(FileNotFoundError):
    """No cluster.json to work from: an expected situation on a fresh machine."""


def _load_doc_and_source(doc_or_path: dict | str | os.PathLike[str] | None) -> tuple[dict, Path | None]:
    if isinstance(doc_or_path, dict):
        return dict(doc_or_path), None
    p = find_cluster_config(doc_or_path)
    if p is None and doc_or_path is not None:
        raise ClusterConfigMissing(
            f"cluster config not found: {doc_or_path}. Check the path, or run `x-sched up` to create the default cluster.")
    if p is None:
        raise ClusterConfigMissing("no cluster.json found. Run `x-sched up` first, or pass the path to cluster.json.")
    return json.loads(p.read_text(encoding="utf-8")), p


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


def render_cluster(doc_or_path: dict | str | os.PathLike[str], dry_run: bool = False) -> dict:
    """Idempotently compile `cluster.json` into `hub.json`, `policy.json`, `agent-*.json`, `keys/`, and `env.sh`."""
    doc, src_path = _load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    keys_dir = state_dir / "keys"

    hub_sec = dict(doc.get("hub") or {})
    defaults = dict(doc.get("defaults") or {})
    ctrl_host = str(hub_sec.get("host") or "workstation").strip()
    listen = str(hub_sec.get("listen") or "127.0.0.1:18800").strip()
    bind_host, hub_port = _parse_host_port(listen, 18800)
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
            "disk_floor_gib": float(ncfg.get("disk_floor_gib", 5.0 if is_local else 20.0)),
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
            acfg["disk_floors_gib"] = dict(ncfg["disk_floors_gib"])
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
        "script_path_guard": script_path_guard(doc),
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
        reset_profile_cache()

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


# ------------------------------------------------------------------ Process, Tunnel & SSH Agent Lifecycle

def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:    # our own child has exited: reap it, or it would look alive
            return False
    except OSError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _process_command(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        pass
    try:
        return subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _is_ours(pid: int, *markers: str) -> bool:
    """True if `pid` is alive and is the daemon we started: PIDs are reused, notably after a reboot, so check the command."""
    return _pid_alive(pid) and any(m in _process_command(pid) for m in markers)


def _stop_and_wait(pid: int, timeout: float = 10.0) -> bool:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return not _pid_alive(pid)
    deadline = time.time() + timeout
    while _pid_alive(pid) and time.time() < deadline:
        time.sleep(0.1)
    return not _pid_alive(pid)


def _start_digest(cmd: list[str], *inputs: bytes) -> str:
    """Identify how a daemon is started: the version, its command and the files that it reads only once."""
    from .. import __version__

    h = hashlib.sha256(json.dumps([__version__, *cmd]).encode())
    for data in inputs:
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()


def _is_current(pid_file: Path, digest: str) -> bool:
    """False if the daemon was started with something else, so that `up` has to restart it."""
    try:
        return pid_file.with_suffix(".started").read_text(encoding="utf-8") == digest
    except OSError:
        return False


def _read_pid(pid_file: Path) -> int:
    try:
        return int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return 0


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_hub(hub_url: str, admin_key_file: Path, timeout: float = 1.5) -> tuple[str, dict | None]:
    """Look at what is behind the Hub's address and return `(state, snapshot)`.

    `ok`: this cluster's Hub. `down`: nothing listens there. `busy`: something listens but did not answer in time.
    `foreign`: the answer does not prove knowledge of our key, so it is another program, another user's Hub or an old one.
    """
    from .agent import Client, UnverifiedHub

    try:
        key = admin_key_file.read_bytes().strip()
        return "ok", Client(hub_url, "admin", key).call("GET", "/v1/snapshot", timeout=timeout)
    except (UnverifiedHub, urllib.error.HTTPError, http.client.HTTPException, ValueError):
        return "foreign", None
    except OSError as e:
        at = urlsplit(hub_url)
        if not _port_open(at.hostname or "127.0.0.1", at.port or 80):
            return "down", None
        return ("busy" if isinstance(getattr(e, "reason", e), TimeoutError) else "foreign"), None


def _install_local_agent(state_dir: Path) -> Path:
    """Local agents run a copy, as remote ones do: self-update rewrites that file and must not edit the installed package."""
    code, dst = (HERE / "agent.py").read_bytes(), state_dir / "agent.py"
    if not dst.is_file() or dst.read_bytes() != code:
        tmp = state_dir / f"agent.py.{os.getpid()}.new"
        tmp.write_bytes(code)
        os.replace(tmp, dst)
    return dst


def _spawn_daemon(cmd: list[str], log_file: Path, pid_file: Path, env: dict | None = None, digest: str = "") -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, "ab") as lf:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    pid_file.write_text(f"{proc.pid}\n", encoding="utf-8")
    pid_file.with_suffix(".started").write_text(digest, encoding="utf-8")
    return proc.pid


def manage_tunnels(
    doc_or_path: dict | str | os.PathLike[str],
    action: str = "ensure",
    ssh_bin: str = "ssh",
    silent: frozenset[str] = frozenset(),
) -> list[dict]:
    """Ensure, check, or stop SSH `-R` reverse tunnels for remote nodes with `tunnel: true`.

    `silent`: nodes that the Hub has not heard from for a while. Their tunnel is started again, because after a laptop has slept
    the process is still there but its connection is dead."""
    doc, _ = _load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    tunnels_file = state_dir / "tunnels.json"
    _, hub_port = _parse_host_port(str((doc.get("hub") or {}).get("listen") or "127.0.0.1:18800"), 18800)

    saved: dict[str, int] = {}
    if tunnels_file.is_file():
        try:
            saved = {k: int(v) for k, v in json.loads(tunnels_file.read_text(encoding="utf-8")).items()}
        except (OSError, ValueError):
            saved = {}

    results: list[dict] = []
    new_saved: dict[str, int] = {}
    for h, ncfg in (doc.get("nodes") or {}).items():
        ncfg = dict(ncfg or {})
        ssh_target = str(ncfg.get("ssh") or "").strip()
        if not ssh_target or not bool(ncfg.get("tunnel", True)):
            continue
        pid = saved.get(h, 0)
        spec = f"{int(ncfg.get('tunnel_port') or hub_port)}:127.0.0.1:{hub_port}"
        command = _process_command(pid) if _pid_alive(pid) else ""
        ours = ":127.0.0.1:" in command and ssh_target in command
        alive = ours and spec in command             # otherwise it still forwards an earlier Hub port

        if action == "stop":
            if ours:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            results.append({"node": h, "ssh": ssh_target, "status": "stopped", "pid": pid})
            continue

        if action == "check":
            if alive:
                new_saved[h] = pid
            results.append({"node": h, "ssh": ssh_target, "status": "up" if alive else "down", "pid": pid if alive else 0})
            continue

        # action == "ensure"
        if alive and h not in silent:
            new_saved[h] = pid
            results.append({"node": h, "ssh": ssh_target, "status": "already_up", "pid": pid})
            continue
        if ours:
            _stop_and_wait(pid)

        cmd = [
            ssh_bin,
            "-N",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-R", spec,
            ssh_target,
        ]
        log_f = state_dir / "logs" / f"tunnel-{h}.log"
        pid_f = state_dir / "pids" / f"tunnel-{h}.pid"
        at, new_pid = time.time(), _spawn_daemon(cmd, log_f, pid_f)
        time.sleep(0.15)
        if _pid_alive(new_pid):
            new_saved[h] = new_pid
            results.append({"node": h, "ssh": ssh_target, "status": "started", "pid": new_pid, "forward": spec, "at": at})
        else:
            err = ""
            try:
                err = log_f.read_text(encoding="utf-8", errors="replace").strip()[-240:]
            except OSError:
                pass
            results.append({"node": h, "ssh": ssh_target, "status": "failed", "error": err or "ssh tunnel exited immediately", "at": at})

    if state_dir.exists() and new_saved != saved:
        tunnels_file.write_text(json.dumps(new_saved, indent=2) + "\n", encoding="utf-8")
    return results


def _tunnel_error(state_dir: Path, node: str) -> str:
    """The last words of the SSH process that kept the tunnel of this node."""
    log = state_dir / "logs" / f"tunnel-{node}.log"
    said = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] if log.is_file() else []
    return said[0][-240:] if said else f"see {log}"


def _move_tunnels(cluster_file: Path, nodes: list[str], ssh_bin: str) -> tuple[dict[str, str], dict[str, str]]:
    """Give nodes another port for their tunnel. Something there holds the one they have: another program, or the remote end of a tunnel
    that broke off. Return {node: what has changed} and {node: why it cannot work}."""
    doc = json.loads(cluster_file.read_text(encoding="utf-8"))
    hub_port = _parse_host_port(str((doc.get("hub") or {}).get("listen") or ""), 18800)[1]
    moved, stuck = {}, {}
    for h in nodes:
        node = doc["nodes"][h]
        port, free = int(node.get("tunnel_port") or hub_port), probe_host_hardware(str(node["ssh"]), ssh_bin=ssh_bin, port=hub_port).get("free_port")
        if free == port:
            stuck[h] = "its SSH server does not let x-sched forward a port. Ask for AllowTcpForwarding in its sshd_config"
        elif free:
            node["tunnel_port"], moved[h] = free, f"port {port} is in use there, so its tunnel now uses port {free}"
    if moved:
        cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return moved, stuck


_REMOTE_BOOTSTRAP_PY = r"""
import base64, json, os, signal, subprocess, sys, time
payload = json.loads(sys.stdin.read())
root = os.path.expanduser(payload["state_dir"])
if not os.path.isdir(root):
    os.makedirs(root, mode=0o700)
elif os.path.basename(root.rstrip("/")) == ".xkernel":
    os.chmod(root, 0o700)
for d in ("keys", "logs", "pids"):
    os.makedirs(os.path.join(root, d), exist_ok=True)
    os.chmod(os.path.join(root, d), 0o700)
os.makedirs(os.path.expanduser(payload["work"]), exist_ok=True)

def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None

key_p = os.path.join(root, "keys", payload["host"] + ".key")
cfg_p = os.path.join(root, f"agent-{payload['host']}.json")
changed = read(key_p) != payload["key_text"] or read(cfg_p) != payload["agent_cfg_text"]
with open(key_p, "w", encoding="utf-8") as f:
    f.write(payload["key_text"])
os.chmod(key_p, 0o600)

with open(cfg_p + ".tmp", "w", encoding="utf-8") as f:
    f.write(payload["agent_cfg_text"])
os.replace(cfg_p + ".tmp", cfg_p)

agent_p = os.path.join(root, "agent.py")
agent_bytes = base64.b64decode(payload["agent_b64"])
need_write = True
if os.path.isfile(agent_p):
    try:
        need_write = open(agent_p, "rb").read() != agent_bytes
    except OSError:
        need_write = True
if need_write:
    with open(agent_p + ".tmp", "wb") as f:
        f.write(agent_bytes)
    os.chmod(agent_p + ".tmp", 0o755)
    os.replace(agent_p + ".tmp", agent_p)

pid_p = os.path.join(root, "pids", f"agent-{payload['host']}.pid")
pid = 0
try:
    pid = int(open(pid_p).read().strip())
except Exception:
    pid = 0

def command(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], stdout=subprocess.PIPE, universal_newlines=True).stdout

def running(pid):
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return cfg_p in command(pid)  # after a reboot the PID may belong to another process
    except OSError:
        return False

alive = running(pid)
status = "already_running"
if alive and changed:  # the agent reads its settings once; its jobs keep running and are adopted
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not running(pid):
            break
        time.sleep(0.1)
    alive, status = running(pid), "restarted"
if not alive:
    log_p = os.path.join(root, "logs", f"agent-{payload['host']}.log")
    with open(log_p, "ab") as lf:
        p = subprocess.Popen(
            [sys.executable, agent_p, cfg_p],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid = p.pid
    with open(pid_p, "w", encoding="utf-8") as pf:
        pf.write(f"{pid}\n")
    status = "restarted" if status == "restarted" else "started"

print(json.dumps({"ok": True, "host": payload["host"], "status": status, "pid": pid}))
"""


def _bootstrap_remote_agent(
    host: str,
    ssh_target: str,
    remote_state_dir: str,
    work_dir: str,
    key_file: Path,
    agent_cfg_file: Path,
    ssh_bin: str = "ssh",
    python_bin: str = "python3",
) -> dict:
    agent_py = HERE / "agent.py"
    payload = {
        "host": host,
        "state_dir": remote_state_dir,
        "work": work_dir,
        "key_text": key_file.read_text(encoding="utf-8"),
        "agent_cfg_text": agent_cfg_file.read_text(encoding="utf-8"),
        "agent_b64": base64.b64encode(agent_py.read_bytes()).decode("ascii"),
    }
    cmd = [
        ssh_bin,
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        ssh_target,
        f"{shlex.quote(python_bin)} -c {shlex.quote(_REMOTE_BOOTSTRAP_PY)}",
    ]
    try:
        cp = subprocess.run(
            cmd,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=25,
        )
    except subprocess.TimeoutExpired:
        return {"host": host, "ssh": ssh_target, "ok": False, "error": "ssh bootstrap timed out (25s)"}
    except OSError as e:
        return {"host": host, "ssh": ssh_target, "ok": False, "error": str(e)}

    if cp.returncode != 0:
        return {
            "host": host,
            "ssh": ssh_target,
            "ok": False,
            "error": (cp.stderr or cp.stdout or f"rc={cp.returncode}").strip()[-300:],
        }
    for line in reversed(cp.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {"host": host, "ssh": ssh_target, "ok": True, "raw": cp.stdout.strip()[-200:]}


def deploy_cluster(
    doc_or_path: dict | str | os.PathLike[str],
    dry_run: bool = False,
    local_only: bool = False,
    start_panel: bool = True,
    ssh_bin: str = "ssh",
    wait_s: float = 15.0,
    _moves: tuple[dict[str, str], ...] = (),
) -> dict:
    """Compile `cluster.json` and idempotently bring up Hub, Panel, SSH tunnels, and all Node Agents."""
    doc, src_path = _load_doc_and_source(doc_or_path)
    rendered = render_cluster(doc if src_path is None else src_path, dry_run=dry_run)
    if dry_run:
        return {**rendered, "stage": "dry_run_complete"}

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

    bind_host, hub_port = _parse_host_port(str(hub_sec.get("listen") or "127.0.0.1:18800"), 18800)
    panel_port = int(hub_sec.get("panel_port", 8791))
    hub_url = rendered["hub_url"]
    admin_key = keys_dir / "admin.key"

    child_env = dict(os.environ)
    child_env["XK_STATE_DIR"] = str(state_dir)
    child_env["XK_CLUSTER_CONFIG"] = str(state_dir / "cluster.json")
    child_env["XK_HUB"] = hub_url
    child_env["XK_KEY_FILE"] = str(admin_key)
    # Child daemons are started with `python -m x_sched...`: make the package importable from a plain checkout too.
    pkg_root = str(HERE.parent.parent)
    child_env["PYTHONPATH"] = os.pathsep.join([pkg_root] + [x for x in child_env.get("PYTHONPATH", "").split(os.pathsep) if x and x != pkg_root])

    # 1. Start Hub idempotently
    hub_status = "already_running"
    hub_cmd = [sys.executable, "-m", "x_sched.kernel.hub", str(state_dir / "hub.json")]
    hub_digest = _start_digest(hub_cmd, (state_dir / "hub.json").read_bytes(), *(k.read_bytes() for k in sorted(keys_dir.glob("*.key"))))
    hub_pid = _read_pid(pids_dir / "hub.pid")
    ours = _is_ours(hub_pid, str(state_dir))
    found, snap = probe_hub(hub_url, admin_key, timeout=0.8)
    for _ in range(5):                               # our own Hub may be starting, stopping or busy
        if found == "ok" or not ours:
            break
        time.sleep(0.3)
        found, snap = probe_hub(hub_url, admin_key, timeout=2.0)
    silent = frozenset(h for h, v in ((snap or {}).get("hosts") or {}).items() if v.get("stale"))
    if found in ("foreign", "busy") and not ours:
        return {**rendered, "ok": False, "error": (
            f"Port {hub_port} is already used by another program. It may be another user's x-sched or an old one of yours. "
            f"Set hub.listen in {state_dir / 'cluster.json'} to a free port and run `x-sched up` again.")}
    if found == "busy":
        return {**rendered, "ok": False, "error": (
            f"The Hub (PID {hub_pid}) is running but does not answer. See {logs_dir / 'hub.log'}. "
            "`x-sched down` and then `x-sched up` restarts it; running jobs continue.")}
    if snap is None or (ours and not _is_current(pids_dir / "hub.pid", hub_digest)):
        # Ours, but another version, on an earlier port, or without the keys and nodes that were added since it started.
        # Running jobs are detached and continue.
        if ours and not _stop_and_wait(hub_pid):
            return {**rendered, "ok": False, "error": f"The running Hub (PID {hub_pid}) did not stop. Stop it, then run `x-sched up` again."}
        snap = None
        hub_pid = _spawn_daemon(hub_cmd, logs_dir / "hub.log", pids_dir / "hub.pid", env=child_env, digest=hub_digest)
        hub_status = "restarted" if ours else "started"
        deadline = time.time() + 8.0
        while time.time() < deadline:
            _, snap = probe_hub(hub_url, admin_key, timeout=0.8)
            if snap is not None:
                break
            if not _pid_alive(hub_pid):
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
    panel_srv = HERE.parent / "panel" / "server.py"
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
        panel_digest = _start_digest(panel_cmd, (keys_dir / "panel.key").read_bytes(), nodes_shown)

        p_pid = _read_pid(pids_dir / "panel.pid")
        ours = _is_ours(p_pid, str(state_dir))
        found = panel_auth.probe(panel_port, token, login)
        if ours and (found != "ok" or not _is_current(pids_dir / "panel.pid", panel_digest)):
            _stop_and_wait(p_pid)                    # an older version, or started with other settings
            found = panel_auth.probe(panel_port, token, login)
        if found == "ok":
            panel_info = {"status": "already_running", "url": panel_url, "pid": p_pid}
        elif found == "foreign":
            panel_info = {"status": "port_in_use", "error": (
                f"port {panel_port} is already used by another program. Set hub.panel_port in {state_dir / 'cluster.json'} "
                "to a free port and run `x-sched up` again")}
        else:
            p_pid = _spawn_daemon(panel_cmd, logs_dir / "panel.log", pids_dir / "panel.pid", env=child_env, digest=panel_digest)
            panel_info = {"status": "restarted" if ours else "started", "url": panel_url, "pid": p_pid}

    # 3. Ensure SSH reverse tunnels for remote nodes
    tunnels: list[dict] = []
    if not local_only:
        tunnels = manage_tunnels(doc, action="ensure", ssh_bin=ssh_bin, silent=silent)
    started = {t["node"]: t.get("at", 0) for t in tunnels}

    # 4. Start local & remote node agents
    agents_out: list[dict] = []
    raw_nodes = dict(doc.get("nodes") or {})
    if not raw_nodes:
        ctrl = str(hub_sec.get("host") or "workstation").strip()
        raw_nodes = {ctrl: {"ssh": "", "work": str(hub_sec.get("work") or "~/workspace")}}

    for h, ncfg in raw_nodes.items():
        ncfg = dict(ncfg or {})
        ssh_target = str(ncfg.get("ssh") or "").strip()
        cfg_file, before = state_dir / f"agent-{h}.json", time.time()
        if not ssh_target:
            os.makedirs(os.path.expanduser(str(ncfg.get("work") or hub_sec.get("work") or "~/workspace")), exist_ok=True)
            pid_file = pids_dir / f"agent-{h}.pid"
            cur_pid = _read_pid(pid_file)
            cmd = [sys.executable, str(_install_local_agent(state_dir)), str(cfg_file)]
            digest = _start_digest(cmd, cfg_file.read_bytes(), (keys_dir / f"{h}.key").read_bytes())
            status = "started"
            if _is_ours(cur_pid, str(cfg_file)):
                status = "already_running" if _is_current(pid_file, digest) else "restarted"
            if status == "restarted":                # it reads its settings once; its jobs keep running and are adopted
                _stop_and_wait(cur_pid)
            if status != "already_running":
                cur_pid = _spawn_daemon(cmd, logs_dir / f"agent-{h}.log", pid_file, env=child_env, digest=digest)
                started[h] = before
            agents_out.append({"host": h, "mode": "local", "ok": True, "status": status, "pid": cur_pid})
        elif not local_only:
            res = _bootstrap_remote_agent(
                host=h,
                ssh_target=ssh_target,
                remote_state_dir=str(ncfg.get("state_dir") or "~/.xkernel"),
                work_dir=str(ncfg.get("work") or "~/workspace"),
                key_file=keys_dir / f"{h}.key",
                agent_cfg_file=cfg_file,
                ssh_bin=ssh_bin,
                python_bin=str(ncfg.get("python") or "python3"),
            )
            res["mode"] = "ssh"
            agents_out.append(res)
            if res.get("status") != "already_running":
                started[h] = before

    # 5. Wait until the Hub hears from the nodes. What it heard before their agent or tunnel was started just now does not count.
    expected = [a["host"] for a in agents_out if a.get("ok")]
    deadline = time.time() + max(0.2, wait_s)
    while True:
        heard = (probe_hub(hub_url, admin_key, timeout=1.0)[1] or {}).get("hosts") or {}
        nodes_online = sorted(h for h in expected if h in heard and not heard[h]["stale"] and heard[h]["last"] >= started.get(h, 0))
        nodes_pending = [h for h in expected if h not in nodes_online]
        pending_why = {t["node"]: f"the SSH tunnel is down: {_tunnel_error(state_dir, t['node'])}"
                       for t in (manage_tunnels(doc, action="check", ssh_bin=ssh_bin) if nodes_pending and not local_only else ())
                       if t["node"] in nodes_pending and t["status"] == "down"}
        if len(pending_why) == len(nodes_pending) or time.time() >= deadline:
            break
        time.sleep(0.2)
    refused = [h for h, said in pending_why.items() if "forwarding failed" in said]
    if refused and src_path is not None and len(_moves) < 3:
        moved, stuck = _move_tunnels(src_path, refused, ssh_bin)
        pending_why.update(stuck)
        if moved:                                    # everything that runs stays as it is, and these nodes start with their new port
            res = deploy_cluster(src_path, start_panel=start_panel, ssh_bin=ssh_bin, wait_s=wait_s, _moves=(*_moves, moved))
            earlier = {a["host"]: a.get("status") for a in agents_out}
            for part, status in [(res.get("hub") or {}, hub_status), (res.get("panel") or {}, panel_info["status"]),
                                 *((a, earlier.get(a["host"])) for a in res.get("agents") or ())]:
                if part.get("status") == "already_running":
                    part["status"] = status
            return res
    if panel_info["status"] in ("started", "restarted"):     # the link has to work when it is printed
        deadline = time.time() + 5.0
        while panel_auth.probe(panel_port, token, login) != "ok" and time.time() < deadline:
            if not _pid_alive(int(panel_info["pid"])):
                panel_info = {"status": "failed", "error": f"the dashboard exited at once; see {logs_dir / 'panel.log'}"}
                break
            time.sleep(0.1)
    open_to_others = _make_private(state_dir)        # again, for files the daemons just created
    return {
        "ok": all(a.get("ok", False) for a in agents_out),
        "warnings": [f"{h}: {said}" for moved in _moves for h, said in moved.items()] + ([open_to_others] if open_to_others else []),
        "state_dir": str(state_dir),
        "cluster_config": str(state_dir / "cluster.json"),
        "env_sh": str(state_dir / "env.sh"),
        "hub": {"status": hub_status, "url": hub_url, "pid": hub_pid},
        "panel": panel_info,
        "tunnels": tunnels,
        "agents": agents_out,
        "nodes_online": nodes_online,
        "nodes_pending": nodes_pending,
        "pending_why": pending_why,
        "activate_cmd": f"source {shlex.quote(str(state_dir / 'env.sh'))}",
        "keepalive_cron": f"*/5 * * * * {shlex.quote(sys.executable)} -m x_sched up {shlex.quote(str(state_dir / 'cluster.json'))} >/dev/null 2>&1",
    }


def stop_cluster(doc_or_path: dict | str | os.PathLike[str], ssh_bin: str = "ssh") -> dict:
    """Stop local Panel, local Agents, SSH reverse tunnels, and Hub cleanly (never kills detached user jobs)."""
    doc, _ = _load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    pids_dir = state_dir / "pids"
    stopped: list[dict] = []

    if pids_dir.is_dir():
        for pf in sorted(pids_dir.glob("*.pid")):
            if pf.name.startswith("tunnel-"):
                continue
            pid = _read_pid(pf)
            if _is_ours(pid, str(state_dir), "x_sched.gates.auto_guard"):
                try:
                    os.kill(pid, signal.SIGTERM)
                    stopped.append({"service": pf.stem, "pid": pid, "status": "stopped"})
                except OSError as e:
                    stopped.append({"service": pf.stem, "pid": pid, "status": "error", "error": str(e)})
            for f in (pf, pf.with_suffix(".started")):
                f.unlink(missing_ok=True)

    tunnels = manage_tunnels(doc, action="stop", ssh_bin=ssh_bin)
    deadline = time.time() + 10
    while any(s["status"] == "stopped" and _pid_alive(s["pid"]) for s in stopped) and time.time() < deadline:
        time.sleep(0.05)                             # the next `up` needs their ports
    return {"ok": True, "state_dir": str(state_dir), "stopped": stopped, "tunnels": tunnels}


# ---------------------------------------------------------------- Hardware probe & ergonomic node management
_PROBE_PY = r"""
import json, os, shutil, socket, subprocess, sys
gpus, gpu_error, no_size = [], "", []
smi = shutil.which("nvidia-smi") or next((p for p in ("/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi") if os.path.isfile(p)), None)
if smi:
    try:
        r = subprocess.run([smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=25)      # slow with many GPUs and no persistence mode
        if r.returncode == 0:
            for ln in r.stdout.strip().splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if len(parts) >= 3 and parts[0].isdigit():
                    if not parts[2].replace(".", "").isdigit():      # [N/A]: it shares the memory of the machine, or is broken
                        no_size.append(parts[0])
                        continue
                    mib = float(parts[2])
                    gib = round(mib / 1024.0, 1)
                    tier = f"{int(round(gib))}g"
                    gpus.append({"index": parts[0], "name": parts[1], "total_gib": gib, "limit_gib": gib, "tier": tier})
        if not gpus and not no_size:
            said = [ln for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip() and not ln.split(",")[0].strip().isdigit()]
            gpu_error = (said or ["it lists no GPU"])[0].strip()[:200]
    except Exception as e:
        gpus, gpu_error = [], str(e)[:200]
ram_gib = None
try:
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for ln in fh:
            if ln.startswith("MemTotal:"):
                ram_gib = round(int(ln.split()[1]) / (1024 * 1024), 1)
                break
except OSError:
    try:
        r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
        if r.returncode == 0 and r.stdout.strip().isdigit():
            ram_gib = round(int(r.stdout.strip()) / (1024 ** 3), 1)
    except Exception:
        pass
def used(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0
port = int(sys.argv[1]) if len(sys.argv) > 1 else 0
while port and used(port):
    port += 1
print(json.dumps({
    "ok": True,
    "free_port": port,
    "hostname": socket.gethostname().split(".")[0],
    "cpus": os.cpu_count() or 1,
    "ram_gib": ram_gib,
    "gpus": gpus,
    "gpu_error": gpu_error,
    "no_size": no_size,
    "nvidia_smi": smi,
    "work": os.path.join(os.path.expanduser("~"), "workspace"),
    "python": shutil.which("python3") or "python3",
}))
""".strip()


def free_port(wanted: int) -> int:
    """`wanted`, or the next port that no program on this machine listens on."""
    import socket
    while wanted < 65535:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", wanted)) != 0:
                break
        wanted += 1
    return wanted


def _hardware_settings(hw: dict) -> dict:
    """What `cluster.json` records about a machine: without `gpus`, its agent offers no GPU."""
    out: dict[str, object] = {}
    if hw.get("cpus"):
        out["cpu"] = int(hw["cpus"])
    if hw.get("ram_gib"):
        out["ram_gib"] = float(hw["ram_gib"])
    if hw.get("gpus"):
        out["gpus"] = {
            str(g["index"]): {
                "total_gib": float(g["total_gib"]),
                "limit_gib": float(g["limit_gib"]),
                "tier": str(g["tier"]),
                **({"name": str(g["name"])} if g.get("name") else {}),
            }
            for g in hw["gpus"]
        }
        out["baseline_cards"] = len(hw["gpus"])
    return out


def _update_hardware(node: dict, hw: dict, name: str = "") -> list[str]:
    """Put what a probe found into the entry of a node. What the user has set lower stays. Return what the user should know.
    `name`: what to write after `x-sched node add` to run this again."""
    new, had, notes = _hardware_settings(hw), node.get("gpus") if isinstance(node.get("gpus"), dict) else None, []
    for key, unit in (("cpu", "CPU cores"), ("ram_gib", "GiB of memory")):
        if 0 < (own := float(node.get(key) or 0)) < 0.98 * float(new.get(key) or 0):      # the memory varies a little with the kernel
            notes.append(f"x-sched still uses {own:g} of its {new.pop(key):g} {unit}, as set in cluster.json ({key})")
    found, cards, no_size = new.pop("gpus", {}), new.pop("baseline_cards", 1), hw.get("no_size") or []
    if bare := [i for i in no_size if i not in (had or {})]:
        notes.append(f"x-sched does not use its GPU {', '.join(bare)}, because nvidia-smi does not say how much memory it has")
    if wrong := hw.get("gpu_error") or ("" if found or not had or hw.get("nvidia_smi") else "it is not installed, or not in the PATH of SSH commands"):
        notes.append(f"nvidia-smi does not work there: {wrong}. " + (
            "Its GPUs stay in the cluster. If they are gone for good, remove \"gpus\" from this node in cluster.json" if had
            else f"So x-sched uses no GPU there. When it works, run: x-sched node add {name}"))
    elif had is None:
        node.update({"gpus": found} if found else {}, baseline_cards=cards)
    else:
        def same(a, b) -> bool:
            size = a.get("total_gib") if isinstance(a, dict) else None            # a bare number is a limit
            return size is None or abs(float(size) - b["total_gib"]) <= 0.5 + 0.05 * b["total_gib"]
        node["gpus"] = {i: g if i in no_size or same(g, found[i]) else found[i] for i, g in had.items() if i in found or i in no_size}
        for i, g in node["gpus"].items():                                         # older versions set a limit 2 GiB below the size
            if g is not had[i] and (limit := float(had[i].get("limit_gib") or 0)) and limit < float(had[i]["total_gib"]) - 2.1:
                notes.append(f"its GPU {i} now has {g['total_gib']:g} GiB, so your limit of {limit:g} GiB for the old one no longer applies")
        if gone := sorted(set(had) - set(node["gpus"])):
            notes.append(f"it has no GPU {', '.join(gone)} any more")
        if more := sorted(set(found) - set(had)):
            notes.append(f"x-sched does not use its GPU {', '.join(more)}, which cluster.json does not list. To use all GPUs, remove \"gpus\" from this node there and run this command again")
        if node.get("baseline_cards"):
            node["baseline_cards"] = max(1, min(int(node["baseline_cards"]), len(node["gpus"])))
        if had and not node["gpus"]:                                              # an empty list means: use none
            del node["gpus"]
    node.update(new)
    return notes


def probe_nodes(doc: dict, ssh_bin: str = "ssh") -> tuple[dict[str, str], dict[str, str]]:
    """Record the hardware of all nodes in a new `cluster.json` document.

    Return {node: error} for the nodes that did not answer, and {node: what the user should know} for the others."""
    from concurrent.futures import ThreadPoolExecutor
    _, hub_port = _parse_host_port(str(doc["hub"]["listen"]), 18800)
    nodes, failed, notes = doc["nodes"], {}, {}
    with ThreadPoolExecutor(max(1, min(16, len(nodes)))) as pool:
        found = pool.map(lambda n: probe_host_hardware(str(n.get("ssh") or ""), ssh_bin=ssh_bin, port=hub_port if n.get("ssh") else 0), nodes.values())
        for (name, node), hw in zip(nodes.items(), found):
            if hw.get("ok"):
                if said := _update_hardware(node, hw, name + config_arg(Path(doc["state_dir"]).expanduser() / "cluster.json")):
                    notes[name] = "; ".join(said)
                if hw.get("free_port", hub_port) not in (0, hub_port):
                    node["tunnel_port"] = hw["free_port"]
            else:
                failed[name] = str(hw.get("error"))
    return failed, notes


def probe_host_hardware(ssh_host: str = "", ssh_bin: str = "ssh", timeout: int = 40, port: int = 0) -> dict:
    """Inspect local or remote SSH host hardware (GPUs, CPU cores, RAM, workspace, python3).

    `free_port` in the result is `port`, or the next one that no program there uses."""
    if not ssh_host:
        cmd = [sys.executable, "-c", _PROBE_PY, str(port)]
    else:
        cmd = [
            ssh_bin, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "StrictHostKeyChecking=accept-new",
            ssh_host, f"python3 -c {shlex.quote(_PROBE_PY)} {port}",
        ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "error": str(e)}
    if r.returncode != 0:
        err = (r.stderr or r.stdout or f"exit {r.returncode}").strip().splitlines()
        return {"ok": False, "error": err[-1] if err else f"exit {r.returncode}"}
    try:
        out = json.loads((r.stdout or "").strip().splitlines()[-1])
        if isinstance(out, dict):
            out.setdefault("ok", True)
            return out
    except (ValueError, IndexError):
        pass
    return {"ok": False, "error": f"unexpected probe output: {(r.stdout or '')[:160]}"}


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
    existing = find_cluster_config(config_path)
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

    import socket
    local_host = (host or socket.gethostname().split(".")[0] or "workstation").strip()
    local_host = re.sub(r"[^a-zA-Z0-9._-]+", "-", local_host).strip("-") or "workstation"
    local_work = str(Path(work or "~/workspace").expanduser().resolve())
    doc = scaffold_cluster_doc(
        host=local_host,
        nodes=(),
        work=local_work,
        port=free_port(18800),
        panel_port=free_port(8791),
        state_dir=str(cluster_file.parent.resolve()),
        policy_profile=policy_profile,
    )
    for name, said in (probe_nodes(doc)[1] if probe_local else {}).items():
        print(f"{name}: {said}", file=sys.stderr)
    cluster_file.parent.mkdir(parents=True, exist_ok=True)
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_cluster(cluster_file)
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
    existing = find_cluster_config(config_path)
    known = json.loads(existing.read_text(encoding="utf-8")) if existing else {}
    hub_port = _parse_host_port(str((known.get("hub") or {}).get("listen") or ""), 18800)[1] if known else free_port(18800)
    nodes = dict(known.get("nodes") or {})
    same = ssh_host if ssh_host in nodes else next((n for n, c in nodes.items() if c.get("ssh") == ssh_host), "")
    target = name or same or ssh_host
    if target not in nodes:
        target = node_name(target)
    replaced, before = target in nodes, dict(nodes.get(target) or {})
    if replaced and (not name and same or not before.get("ssh")):
        ssh_host = str(before.get("ssh") or "")
    here, port = replaced and not ssh_host, int(before.get("tunnel_port") or hub_port)
    if probe:
        hw = probe_host_hardware(ssh_host, ssh_bin=ssh_bin, port=0 if here else port)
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
    notes = _update_hardware(node_entry, hw, target + (config_arg(existing) if existing else "")) if probe else []
    if here:
        notes.append(f"this is the machine you are on. To add another one that SSH calls {target}, choose a name: x-sched node add {target} --name NAME")
    own = any(t["node"] == target and t["status"] == "up" for t in (manage_tunnels(known, "check") if replaced else ()))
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
    doc = json.loads(cluster_file.read_text(encoding="utf-8"))
    nodes = dict(doc.get("nodes") or {})
    nodes[target] = node_entry
    doc["nodes"] = nodes
    cluster_file.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = render_cluster(cluster_file)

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
) -> dict:
    """Remove a remote node from cluster.json, stop its tunnel if running, and re-render configs."""
    doc, src_path = _load_doc_and_source(config_path)
    if src_path is None:
        raise FileNotFoundError("cluster.json path could not be resolved")
    ctrl_host = str((doc.get("hub") or {}).get("host") or "").strip()
    if name == ctrl_host:
        return {"ok": False, "error": f"cannot remove control host '{name}'; use `x-sched down` instead"}
    nodes = dict(doc.get("nodes") or {})
    if name not in nodes:
        return {"ok": False, "error": f"node '{name}' not found in {src_path} (known: {sorted(nodes)})"}
    # Stop tunnel for this node if running
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    tpid_f = state_dir / "pids" / f"tunnel-{name}.pid"
    if tpid_f.is_file():
        pid = _read_pid(tpid_f)
        if _is_ours(pid, ":127.0.0.1:"):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        try:
            tpid_f.unlink()
        except OSError:
            pass
    nodes.pop(name, None)
    doc["nodes"] = nodes
    src_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rendered = render_cluster(src_path)
    return {"ok": True, "removed": name, "cluster_config": str(src_path), "hosts": rendered["hosts"]}
