"""One local GPU idle monitor per cluster, managed by x-sched up/down.

Use `up --no-guard`, XK_AUTO_GUARD=0 or defaults.auto_guard=false to opt out.
Submission gate modes are independent of runtime monitoring.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

from ..client import hub_api
from ..cluster import cluster_json, daemons

INTERVAL_S = 60


def enabled(profile: dict) -> bool:
    switches = [os.environ.get("XK_AUTO_GUARD", "1"), os.environ.get("XK_GPU_IDLE_GUARD", "1")]
    for section in (profile, profile.get("defaults") or {}, profile.get("hub_extra") or {}):
        for key in ("auto_guard", "gpu_idle_guard", "guard"):
            value = section.get(key, True)
            switches.append(value.get("enabled", True) if isinstance(value, dict) else value)
    return all(str(s).strip().lower() not in ("0", "false", "off", "no", "disabled") for s in switches)


def ensure(deployment: dict, *, disabled: bool = False) -> dict:
    """Pass the locked PID file to the child so even concurrent up calls start one worker."""
    import fcntl

    state = Path(deployment["state_dir"])
    config = state / "cluster.json"
    pid_file = state / "pids" / "guard.pid"
    disabled = disabled or not enabled(cluster_json.load_cluster_profile(config))
    if disabled and not pid_file.exists():
        return {"status": "disabled"}
    with pid_file.open("a+") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pid = daemons._read_pid(pid_file)
            if disabled:
                if pid > 1:
                    os.kill(pid, signal.SIGTERM)
                return {"status": "disabled"}
            return {"status": "already_running", "pid": pid}
        # An unlocked file can contain a recycled PID. Never signal it.
        lease.truncate(0)
        if disabled:
            pid_file.unlink(missing_ok=True)
            return {"status": "disabled"}
        env = dict(os.environ, XK_STATE_DIR=str(state), XK_CLUSTER_CONFIG=str(config),
                   XK_HUB=deployment["hub"]["url"], XK_ID="admin", XK_KEY_FILE=str(state / "keys/admin.key"))
        root = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        with (state / "logs" / "guard.log").open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "x_sched.gates.auto_guard", str(state)], env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=(lease.fileno(),),
            )
        lease.write(f"{proc.pid}\n")
        return {"status": "started", "pid": proc.pid}


def check_once(state: Path) -> None:
    """Use a fresh Hub snapshot only. Do not probe devices, SSH or attach to jobs."""
    from . import gpu_idle_guard as guard

    snap = hub_api.client().call("GET", "/v1/snapshot", timeout=5)
    now = time.time()
    if not 0 <= now - float(snap.get("ts") or 0) <= 2 * INTERVAL_S:
        return
    tasks = snap.get("tasks") or {}
    if not any(a.get("state") in ("running", "done") and a.get("receipt")
               and (tasks.get(a.get("task")) or {}).get("gpu_gib")
               for a in (snap.get("attempts") or {}).values()):
        return
    guard.tick(snap, ws=state, now=now, dump=lambda *_: "")


def run(state: Path, stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            if not enabled(cluster_json.load_cluster_profile(state / "cluster.json")):
                return
            check_once(state)
        except (Exception, SystemExit) as exc:
            # xctl raises SystemExit when the key is temporarily unavailable.
            logging.warning("GPU idle check failed: %s", exc)
        stop.wait(INTERVAL_S)


if __name__ == "__main__":
    stopped = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopped.set())
    state_dir = Path(os.environ["XK_STATE_DIR"])
    try:
        run(state_dir, stopped)
    finally:
        pid_path = state_dir / "pids" / "guard.pid"
        if daemons._read_pid(pid_path) == os.getpid():
            pid_path.unlink(missing_ok=True)
