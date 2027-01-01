"""Finds, reads and checks `cluster.json`, the one file that describes a cluster. Everybody else asks here for its settings.

Where `load_cluster_profile()` looks:
  1. Explicit `path` argument
  2. `$XK_CLUSTER_CONFIG` (set to `"none"` to force empty defaults in tests)
  3. `$XK_STATE_DIR/cluster.json`
  4. `~/.xkernel/cluster.json`
  5. `{}` (clean generic defaults)
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
from pathlib import Path

from . import profiles as policy_profiles

_CACHE: dict[str, object] = {"key": None, "doc": {}}

# Settings that had another place up to 3.4, as (section, name): where they were, and where they are now. The old ones still count
_MOVED = {
    ("colab", "rclone_remote"): ("drive", "remote"), ("relay", "drive_remote"): ("drive", "remote"),
    ("colab", "rclone"): ("drive", "rclone"), ("relay", "rclone"): ("drive", "rclone"),
    ("colab", "rclone_conf"): ("drive", "rclone_conf"), ("relay", "rclone_conf"): ("drive", "rclone_conf"),
    ("relay", "drive_prefix"): ("drive", "folder"), ("relay", "drive_proxy"): ("drive", "proxy"), ("relay", "envs_src"): ("hub_extra", "envs_dir"),
}


def _up_to_date(doc: dict) -> dict:
    """cluster.json with the settings of earlier versions where this one looks for them."""
    for (before, name), (now, new) in _MOVED.items():
        old, section = doc.get(before), doc.get(now) or {}
        if isinstance(old, dict) and old.get(name) and isinstance(section, dict):
            doc = {**doc, now: {new: old[name], **section}}
    return doc


def _candidate_paths(explicit: str | os.PathLike[str] | None = None) -> list[Path]:
    if explicit is not None:
        s = str(explicit).strip()
        p = Path(s).expanduser()
        return [] if s.lower() in ("", "none") else [p / "cluster.json" if p.is_dir() else p]
    env_cfg = os.environ.get("XK_CLUSTER_CONFIG")
    if env_cfg is not None:
        s = env_cfg.strip()
        return [] if s.lower() in ("", "none") else [Path(s).expanduser()]
    return [Path(folder).expanduser() / "cluster.json" for folder in dict.fromkeys((os.environ.get("XK_STATE_DIR") or "~/.xkernel", "~/.xkernel"))]


def state_dir() -> str:
    """Where x-sched keeps what belongs to this cluster: `$XK_STATE_DIR`, or what its cluster.json says."""
    return os.path.expanduser(str(os.environ.get("XK_STATE_DIR") or load_cluster_profile().get("state_dir") or "~/.xkernel"))


def state_dir_of(doc: dict) -> Path:
    """The same for the cluster that `doc` describes."""
    return Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()


def find_cluster_config(explicit: str | os.PathLike[str] | None = None) -> Path | None:
    for p in _candidate_paths(explicit):
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def config_arg(cluster_file: Path) -> str:
    """What a command that we suggest needs to work on this cluster: nothing, if x-sched finds it by itself. `up` leaves a copy in the state directory."""
    found, file = find_cluster_config(), cluster_file.resolve()
    return "" if found and (found.resolve() == file or Path(state_dir()).resolve() == file.parent) else f" --config {shlex.quote(str(cluster_file))}"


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
        doc = _up_to_date(doc) if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        doc = {}
    if path is None:
        _CACHE["key"] = ck
        _CACHE["doc"] = doc
    return doc


def reset_profile_cache() -> None:
    _CACHE["key"] = None
    _CACHE["doc"] = {}


def policy_settings(profile: dict | None = None, hub_cfg: dict | None = None) -> dict[str, str]:
    """Return resolved ``{'policy_profile', 'perf_gate_mode', 'pin_gate_mode'}`` (defaults to ``default``/``off``)."""
    prof = load_cluster_profile() if profile is None else profile
    return policy_profiles.resolve_policy(cluster_profile=prof, hub_cfg=hub_cfg)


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


def ssh_aliases(profile: dict | None = None) -> dict[str, str | None]:
    """Return `{host: ssh_alias_or_None}` map for `gpu_idle_guard` / diagnostics."""
    out: dict[str, str | None] = {}
    env_raw = os.environ.get("CS_SSH_ALIASES") or os.environ.get("XK_SSH_ALIASES")
    if env_raw:
        try:
            out.update(json.loads(env_raw))
        except (TypeError, ValueError):
            pass
    prof = load_cluster_profile() if profile is None else profile
    for h, ncfg in (prof.get("nodes") or {}).items():
        if isinstance(ncfg, dict) and "ssh" in ncfg:
            s = str(ncfg.get("ssh") or "").strip()
            out.setdefault(str(h), s if s else None)
    own = prof.get("ssh_aliases")
    for k, v in own.items() if isinstance(own, dict) else ():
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


def drive_settings(profile: dict | None = None) -> dict[str, str]:
    """Google Drive for large files and archived results, by way of rclone: the `remote` in its settings, the `folder` of x-sched there, the
    `proxy` for it if it needs one of its own, and where the program and its settings file are."""
    said = (load_cluster_profile() if profile is None else profile).get("drive") or {}
    own, usual = os.path.expanduser("~/.local/bin/rclone"), [os.path.join(os.environ.get("XDG_CONFIG_HOME") or "~/.config", "rclone/rclone.conf"),
                                                             "~/.config/rclone/rclone.conf", "~/.rclone.conf"]
    program = os.environ.get("XK_RCLONE") or said.get("rclone") or shutil.which("rclone") or (own if os.path.isfile(own) else "rclone")
    conf = (os.environ.get("XK_RCLONE_CONF") or said.get("rclone_conf") or os.environ.get("RCLONE_CONFIG")
            or next((path for path in usual if os.path.isfile(os.path.expanduser(path))), usual[0]))                    # where rclone looks itself
    return {"remote": str(said.get("remote") or "gdrive"), "folder": str(said.get("folder") or "x-sched").strip("/"), "proxy": str(said.get("proxy") or ""),
            "rclone": os.path.expanduser(str(program)), "rclone_conf": os.path.expanduser(str(conf))}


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


def code_dir(hub_cfg: dict) -> str:
    """Where the Hub keeps the code of jobs."""
    return os.path.expanduser(str(hub_cfg.get("code_dir") or os.path.join(state_dir(), "code")))


def envs_dir(hub_cfg: dict) -> str:
    """Where the recipes of environments are: `build_env.sh`, and for each tag a directory with its `lock.txt`."""
    return os.path.expanduser(str(hub_cfg.get("envs_dir") or os.path.join(state_dir(), "envs")))


def script_path_guard(profile: dict | None = None) -> bool:
    """Whether path names such as `test`, `private` or `keys` mark data that jobs must not read or send elsewhere."""
    return profile_switch("script_path_guard", profile)


def profile_switch(key: str, profile: dict | None = None) -> bool:
    """A rule that the policy profile turns on or off, unless `defaults` or `hub_extra` in cluster.json do."""
    prof = load_cluster_profile() if profile is None else profile
    extra = prof.get("hub_extra") if isinstance(prof.get("hub_extra"), dict) else {}
    own = extra.get(key, (prof.get("defaults") or {}).get(key))
    name = policy_profiles.resolve_policy(cluster_profile=prof, hub_cfg=extra, env={})["policy_profile"]
    return bool(policy_profiles.PROFILES[name][key] if own is None else own)


def parse_host_port(listen: str, default_port: int = 18800) -> tuple[str, int]:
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


class ClusterConfigError(ValueError):
    """cluster.json has a mistake that its author can correct."""


class ClusterConfigMissing(FileNotFoundError):
    """No cluster.json to work from: an expected situation on a fresh machine."""


def load_doc_and_source(doc_or_path: dict | str | os.PathLike[str] | None) -> tuple[dict, Path | None]:
    if isinstance(doc_or_path, dict):
        return _up_to_date(dict(doc_or_path)), None
    p = find_cluster_config(doc_or_path)
    if p is None and doc_or_path is not None:
        raise ClusterConfigMissing(
            f"cluster config not found: {doc_or_path}. Check the path, or run `x-sched up` to create the default cluster.")
    if p is None:
        raise ClusterConfigMissing("no cluster.json found. Run `x-sched up` first, or pass the path to cluster.json.")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ClusterConfigError(f"{p} is not valid JSON: {e}") from None
    if not isinstance(doc, dict):
        raise ClusterConfigError(f"{p} has to begin with {{ and end with }}")
    return _up_to_date(doc), p


# One example for each setting that is more than a word or a number
_EXAMPLES = {
    "hub": {"host": "workstation"}, "defaults": {"slot_mode": "shared", "gates": ["my_gate"]}, "nodes": {"gpu01": {"ssh": "gpu01"}},
    "solver": {"prime_hosts": ["gpu01"], "cpu_control_hosts": ["gpu01"]}, "ssh_aliases": {"gpu01": "me@gpu01"},
    "lines": {"default": 1}, "line_names": {"nlp": "Language"}, "line_prefixes": {"bert-": "nlp"}, "line_home": {"nlp": "pool:gpu01"},
    "host_aliases": {"gpu01-old": "gpu01"}, "policy_twins": {"gpu01": ["gpu01-docker"]}, "home_alias": {"pool:nas": "pool:gpu01"},
    "relay": {"local_pools": ["pool:local"]}, "pin_soften": {"enabled": False}, "hub_extra": {"max_retries": 2},
    "colab": {"bridge_module": "my_colab", "deny_inputs": ["patients"], "extra_red_patterns": ["patient"], "helpers": ["tools/startup.py"]},
    "drive": {"remote": "gdrive", "folder": "x-sched"},
    "gates": ["my_gate"], "colab_deny_inputs": ["patients"], "code_exclude": ["^data/"]}
_NODE_EXAMPLES = {
    "gpus": {"0": {"limit_gib": 22}}, "disk_floors_gib": {"/data": 50}, "env": {"HF_HOME": "/data/hf"}, "agent_extra": {"sample_s": 5},
    "shared_pools": ["nas"], "extra_path": ["~/.local/bin"], "capabilities": ["netns"]}


def check(doc: dict) -> None:
    """People write cluster.json by hand. What is wrong in it would end in a traceback somewhere else, or stop an agent. Raises ClusterConfigError."""
    def wrong(key: str, want: str, value) -> ClusterConfigError:
        return ClusterConfigError(f"In cluster.json, {key} has to be {want}, not {json.dumps(value)}")

    def check_types(settings: dict, where: str, examples: dict) -> None:
        for key, example in examples.items():
            if (value := settings.get(key)) and not isinstance(value, (type(example), str) if key == "gates" else type(example)):
                raise wrong(key + where, f"like {json.dumps(example)}", value)
            if value and isinstance(example, dict):
                check_types(value, f" of {key}{where}", {name: inside for name, inside in example.items() if isinstance(inside, list)})

    def check_number(key: str, value) -> None:
        try:
            possible = math.isfinite(float(value or 0))
        except (TypeError, ValueError):
            possible = False
        if not possible:
            raise wrong(key, "a number", value)

    check_types(doc, "", _EXAMPLES)
    check_number("hub.panel_port", (doc.get("hub") or {}).get("panel_port"))
    for pattern in doc.get("code_exclude") or ():
        try:
            re.compile(str(pattern))
        except re.error as exc:
            raise wrong("code_exclude", f"a list of regular expressions ({exc})", pattern) from None
    for name, node in (doc.get("nodes") or {}).items():
        node = node or {}
        if not isinstance(node, dict):
            raise wrong(f"node {name}", f'like {{"ssh": "{name}"}}', node)
        check_types(node, f" of node {name}", _NODE_EXAMPLES)
        for key in ("cpu", "ram_gib", "mem_floor_gib", "disk_floor_gib", "tunnel_port", "gpu_total_gib"):
            check_number(f"{key} of node {name}", node.get(key))
        for path, value in (node.get("disk_floors_gib") or {}).items():
            check_number(f'disk_floors_gib "{path}" of node {name}', value)
        for i, gpu in (node.get("gpus") or {}).items():
            for where, value in {f"{key} of ": gpu.get(key) for key in ("total_gib", "limit_gib")}.items() if isinstance(gpu, dict) else (("", gpu),):
                check_number(f"{where}GPU {i} of node {name}", value)


def replace_file(path: Path, text: str) -> None:
    """Nobody reads half a file, a file that only the user can read stays that way, and a link stays a link."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(tmp, path.stat().st_mode & 0o777 if path.exists() else 0o600)
    os.replace(tmp, path)


def replace_json(path: Path, doc: dict) -> None:
    replace_file(path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
