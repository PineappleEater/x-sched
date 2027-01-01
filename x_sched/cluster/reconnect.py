"""Connect nodes again that have gone silent. The Hub starts this: `python -m x_sched.cluster.reconnect STATE_DIR NODE...`

When a laptop has slept or changed networks, the SSH tunnels to the nodes are dead, although their processes may still be there. When a server
was restarted, its agent is gone too. This does for a few nodes what `x-sched up` does for all. It uses the same SSH logins as `up`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from . import daemons, deploy, silent_nodes



def reconnect(state_dir: Path, nodes: list[str], ssh_bin: str = "ssh", wait_s: float = 15.0) -> dict[str, str]:
    """Return {node: why it is still offline, or ''} for the nodes that this has tried."""
    with daemons.only_one(state_dir):
        (state_dir / "pids" / "reconnect.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")       # `up` and `down` end it
        doc = json.loads((state_dir / "cluster.json").read_text(encoding="utf-8"))
        hub_url = json.loads((state_dir / "xctl.json").read_text(encoding="utf-8"))["hub"]
        found, snap = daemons.probe_hub(hub_url, state_dir / "keys" / "admin.key", timeout=5.0)
        if found != "ok":                            # `x-sched down` was faster
            return {}
        known = (snap or {}).get("hosts") or {}
        before = silent_nodes.offline_nodes(state_dir, {h: v["last"] for h, v in known.items()})
        ssh = {h: str((doc["nodes"].get(h) or {}).get("ssh") or "").strip() for h in nodes}
        denied = {h: silent_nodes.refused_logins(before, ssh[h]) for h in nodes}
        todo = [h for h in nodes if ssh[h] and (h not in known or known[h]["stale"]) and denied[h] < silent_nodes.MAX_DENIED]
        if not todo:
            return {}
        link = deploy.connect(doc, [state_dir / "cluster.json"], state_dir, hub_url, todo, ssh_bin=ssh_bin, silent=frozenset(todo), wait_s=wait_s)
        result = {**dict.fromkeys(todo, ""), **dict.fromkeys(link["nodes_pending"], "its agent was started, but the Hub has not heard from it yet"),
                  **{a["host"]: str(a.get("error")) for a in link["agents"] if not a.get("ok")}, **link["pending_why"]}
        silent_nodes.note_offline(state_dir, doc, result, {h: dict(ok=0, failed=denied[h], refused=denied[h] + 1)[link["logins"][h]] for h in todo})
        return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m x_sched.cluster.reconnect", description="Connect nodes again that have gone silent")
    ap.add_argument("--ssh-bin", default="ssh")
    ap.add_argument("state_dir", type=Path)
    ap.add_argument("nodes", nargs="+")
    args = ap.parse_args(argv)
    try:
        result = reconnect(args.state_dir, args.nodes, args.ssh_bin)
    except (OSError, ValueError, KeyError, TimeoutError) as e:
        result = {"reconnect": f"{type(e).__name__}: {e}"}
    log = args.state_dir / "logs" / "reconnect.log"
    if log.is_file() and log.stat().st_size > 200_000:
        log.write_text("", encoding="utf-8")
    with open(log, "a", encoding="utf-8") as f:
        f.writelines(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {h}: {why or 'connected again'}\n" for h, why in result.items())
    return 1 if any(result.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
