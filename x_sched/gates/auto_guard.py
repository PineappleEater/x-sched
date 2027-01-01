"""One local GPU idle monitor per cluster, managed by x-sched up/down.

Use `up --no-guard`, XK_AUTO_GUARD=0 or defaults.auto_guard=false to opt out.
Submission gate modes are independent of runtime monitoring.
"""
from __future__ import annotations

import fcntl
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..client import hub_api
from ..cluster import cluster_json, daemons
from . import gpu_idle_guard

INTERVAL_S = 60


def enabled(profile: dict) -> bool:
    switches = [os.environ.get("XK_AUTO_GUARD", "1"), os.environ.get("XK_GPU_IDLE_GUARD", "1")]
    for section in (profile, profile.get("defaults") or {}, profile.get("hub_extra") or {}):
        for key in ("auto_guard", "gpu_idle_guard", "guard"):
            value = section.get(key, True)
            switches.append(value.get("enabled", True) if isinstance(value, dict) else value)
    return all(str(s).strip().lower() not in ("0", "false", "off", "no", "disabled") for s in switches)


def ensure(deployment: dict, *, disabled: bool = False) -> dict:
    """Have one guard run, and one of this version. It keeps its PID file locked, so that two `x-sched up` at the same time start only one."""
    state = Path(deployment["state_dir"])
    config, pid_file = state / "cluster.json", state / "pids" / "guard.pid"
    command = [sys.executable, "-m", "x_sched.gates.auto_guard", str(state)]
    digest, status = daemons.start_digest(command), "started"
    disabled = disabled or not enabled(cluster_json.load_cluster_profile(config))
    while pid_file.exists() or not disabled:
        with pid_file.open("a+") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pid = daemons.read_pid(pid_file)
                if not disabled and daemons.is_current(pid_file, digest) or pid <= 1 or not daemons.stop_and_wait(pid):
                    return {"status": "already_running", "pid": pid}
                status = "restarted"                           # it has removed its file
                continue
            # An unlocked file can contain a recycled PID. Never signal it.
            lease.truncate(0)
            if disabled:
                pid_file.unlink(missing_ok=True)
                break
            pid_file.with_suffix(".started").write_text(digest, encoding="utf-8")
            gpu_idle_guard.take_over_old_files(state)
            pid = _start(command, state, deployment["hub"]["url"], lease.fileno())
            lease.write(f"{pid}\n")
            return {"status": status, "pid": pid}
    return {"status": "disabled"}


def _start(command: list[str], state: Path, hub_url: str, lock: int) -> int:
    env = dict(os.environ, XK_STATE_DIR=str(state), XK_CLUSTER_CONFIG=str(state / "cluster.json"), XK_HUB=hub_url, XK_ID="admin",
               XK_KEY_FILE=str(state / "keys/admin.key"))
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    with (state / "logs" / "guard.log").open("ab") as log:
        return subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock,)).pid


def check_once(state: Path) -> None:
    """Use a fresh Hub snapshot only. Do not probe devices, SSH or attach to jobs."""
    snap = hub_api.client().call("GET", "/v1/snapshot", timeout=5)
    now = time.time()
    if not 0 <= now - float(snap.get("ts") or 0) <= 2 * INTERVAL_S:
        return
    tasks = snap.get("tasks") or {}
    if not any(a.get("state") in ("running", "done") and a.get("receipt")
               and (tasks.get(a.get("task")) or {}).get("gpu_gib")
               for a in (snap.get("attempts") or {}).values()):
        return
    gpu_idle_guard.tick(snap, ws=state, now=now, dump=lambda *_: "")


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
        if daemons.read_pid(pid_path) == os.getpid():
            pid_path.unlink(missing_ok=True)
