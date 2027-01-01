"""Finds and reads `cluster.json`, the one file that describes a cluster. Everybody else asks here for its settings.

Where `load_cluster_profile()` looks:
  1. Explicit `path` argument
  2. `$XK_CLUSTER_CONFIG` (set to `"none"` to force empty defaults in tests)
  3. `$XK_STATE_DIR/cluster.json` or `~/.xkernel/cluster.json`
  4. `<workspace>/experiments/plans/cluster.json` or `<workspace>/cluster.json`
  5. `{}` (clean generic defaults)
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

from ..gates import profiles as policy_profiles

_CACHE: dict[str, object] = {"key": None, "doc": {}}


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
    repo_root = Path(__file__).resolve().parents[2]
    cands.append(repo_root / "experiments" / "plans" / "cluster.json")
    cands.append(Path("~/.xkernel/cluster.json").expanduser())
    return cands


def state_dir() -> str:
    """Where x-sched keeps what belongs to this cluster."""
    return os.path.expanduser(os.environ.get("XK_STATE_DIR") or "~/.xkernel")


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
        return dict(doc_or_path), None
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
    return doc, p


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
