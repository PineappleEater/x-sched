"""The processes on this computer: the Hub, the dashboard, the local agent and the tunnels. Starts them, and finds them again by their PID files."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit

from ..kernel import agent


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
    from ..kernel.agent import Client, UnverifiedHub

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
    code, dst = Path(agent.__file__).read_bytes(), state_dir / "agent.py"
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


@contextmanager
def only_one(state_dir: Path, wait_s: float = 90.0):
    """One at a time: `x-sched up`, `down`, and the Hub when it connects nodes again. Whoever comes later ends what the Hub has begun."""
    import fcntl
    pid_file, deadline, tell = state_dir / "pids" / "reconnect.pid", time.time() + wait_s, time.time() + min(2.0, wait_s / 2)
    with open(state_dir / "up.lock", "a", encoding="utf-8") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise TimeoutError("another `x-sched up` is still running. Try again when it has finished") from None
                if _is_ours(pid := _read_pid(pid_file), "x_sched.cluster.reconnect"):
                    with suppress(OSError):          # and its ssh processes, or they go on and start an agent
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                elif time.time() > tell:
                    tell = deadline + 1
                    print("Waiting for another `x-sched up` to finish", file=sys.stderr, flush=True)
                time.sleep(0.05)
        yield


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
