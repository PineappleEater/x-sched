"""Nodes that do not answer: how often a login was refused, why a node is offline, and what the user can do about it."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from . import cluster_json, connections



MAX_DENIED = 3                                       # servers lock out addresses after more failed logins


def login(ssh_host: str, ssh_bin: str = "ssh") -> str:
    """What SSH says if it cannot log in, or ''. One attempt: servers lock out addresses after a few failures."""
    try:
        r = connections._ssh(ssh_bin, ssh_host, "true", timeout=20)
    except subprocess.TimeoutExpired:
        return "SSH did not answer in 20 seconds"
    except OSError as e:
        return str(e)
    return ((r.stderr.strip() or connections._SILENT).splitlines()[-1].strip()[-240:]) if r.returncode == 255 else ""


def login_result(error: str) -> str:
    """'ok', 'refused' if the server turned us away or may have done so, or 'failed' if it could not be reached."""
    return "refused" if error == connections._SILENT or connections._DENIED.search(error) else "failed" if error else "ok"


def offline_nodes(state_dir: Path, heard: dict[str, float] | None = None) -> dict[str, dict]:
    """{node: {why, at, ssh, denied}}: why the last try to connect to a node failed, and how many logins in a row its server has refused.
    `heard`: when the Hub last heard from each node. What was noted before that no longer matters."""
    try:
        known = json.loads((state_dir / "offline.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {h: v for h, v in known.items() if v["at"] >= (heard or {}).get(h, 0)}


def refused_logins(offline: dict[str, dict], ssh_host: str) -> int:
    """Nodes on the same server share the count."""
    return max((v["denied"] for v in offline.values() if v["ssh"] == ssh_host), default=0)


def note_offline(state_dir: Path, doc: dict, tried: dict[str, str], denied: dict[str, int]) -> None:
    """Record the result of connecting nodes, {node: what went wrong or ''}, and {node: refused logins in a row}. The newest count holds for a server."""
    nodes = doc.get("nodes") or {}
    ssh = {h: str(nodes[h]["ssh"]).strip() for h in tried}
    known = {h: {**v, "denied": 0 if v["ssh"] in ssh.values() else v["denied"]} for h, v in offline_nodes(state_dir).items() if h in nodes and h not in tried}
    known.update({h: dict(why=why.rstrip("."), at=time.time(), ssh=ssh[h], denied=denied.get(h, 0)) for h, why in tried.items() if why})
    cluster_json._replace_json(state_dir / "offline.json", known)


def what_next(ssh_host: str, denied: int, watched: bool, off: bool) -> str:
    """Who does what about a node that does not report. `watched`: the Hub connects it again on its own."""
    if off and watched:
        return "All its GPUs are switched off in the dashboard, so x-sched does not connect it"
    if denied >= MAX_DENIED:
        return f"x-sched has stopped trying. When `ssh {ssh_host}` works without a password, run `x-sched up`"
    return "x-sched keeps trying to connect" if watched else "If the machine is on, `x-sched up` connects it again"
