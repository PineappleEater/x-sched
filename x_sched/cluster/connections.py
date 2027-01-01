"""SSH to the nodes: commands, and the tunnels through which their agents reach the Hub."""
from __future__ import annotations

import base64
import json
import os
import random
import re
import shlex
import signal
import subprocess
import time
from pathlib import Path

from . import cluster_json, daemons


OWN = ("-o", "ControlMaster=no", "-o", "ControlPath=none")
USE_SHARED: set[str] = set()                        # servers that want more than a key
DENIED = re.compile(r"permission denied|host key verification failed|identification has changed|authentication fail", re.I)
SILENT = "SSH ended without a reason"               # like the one on a jump host with `ssh -q` or `LogLevel QUIET`, whatever went wrong there


def ssh(ssh_bin: str, ssh_host: str, command: str, timeout: float, stdin: str = "", options: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    """Run a command on another machine, over a connection of our own. The one that the user's terminals share (ControlMaster) hangs after a
    laptop has slept. It is for servers that do not let us in without it. Ports that the user's configuration forwards are left to the terminals."""
    run = lambda *own: subprocess.run([ssh_bin, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "LogLevel=ERROR", "-o", "ClearAllForwardings=yes",
                                       *own, *options, ssh_host, command],
                                      input=stdin, capture_output=True, text=True, timeout=timeout)
    if ssh_host not in USE_SHARED:
        r = run(*OWN)
        if r.returncode != 255 or not DENIED.search(r.stderr) or ask_shared(ssh_bin, "check", ssh_host):
            return r
        USE_SHARED.add(ssh_host)
    return run()


def python_command(python_bin: str, script: str, *args: str) -> str:
    """A command line that runs a script on another machine. It has no line breaks: csh does not accept them in quotes."""
    return shlex.join([python_bin, "-c", "import base64, sys; exec(base64.b64decode(sys.argv.pop(1)))", base64.b64encode(script.encode()).decode(), *args])


def ask_shared(ssh_bin: str, what: str, ssh_host: str, *forward: str) -> str:
    """Ask the connection that the user's terminals share, if there is one. Return '' or what is wrong. This opens no connection.
    With the user's configuration, `ssh -O cancel` would also end the forwarding of the ports that are listed there."""
    run = lambda *args: subprocess.run([ssh_bin, *args, ssh_host], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10)
    try:
        if not (path := re.search(r"^controlpath (.+)$", run("-G").stdout, re.M)):
            return "the connection is not shared"
        r = run("-F", "/dev/null", "-S", path[1], "-O", what, *forward)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    return "" if r.returncode == 0 else (r.stderr.strip() or "no answer").splitlines()[0][-240:]


def manage_tunnels(
    doc_or_path: dict | str | os.PathLike[str],
    action: str = "ensure",
    ssh_bin: str = "ssh",
    silent: frozenset[str] = frozenset(),
    only: list[str] | None = None,
) -> list[dict]:
    """Ensure, check, or stop SSH `-R` reverse tunnels for remote nodes with `tunnel: true` (or those in `only`).

    `silent`: nodes that the Hub has not heard from for a while. Their tunnel is started again, because after a laptop has slept
    the process is still there but its connection is dead. A tunnel through the connection that the user's terminals share has no process,
    and its PID file says so."""
    doc, _ = cluster_json.load_doc_and_source(doc_or_path)
    state_dir = Path(doc.get("state_dir") or "~/.xkernel").expanduser().resolve()
    _, hub_port = cluster_json.parse_host_port(str((doc.get("hub") or {}).get("listen") or "127.0.0.1:18800"), 18800)

    results: list[dict] = []
    for h, ncfg in (doc.get("nodes") or {}).items():
        ncfg = dict(ncfg or {})
        ssh_target = str(ncfg.get("ssh") or "").strip()
        if not ssh_target or not bool(ncfg.get("tunnel", True)) or only is not None and h not in only:
            continue
        log_f, pid_f = state_dir / "logs" / f"tunnel-{h}.log", state_dir / "pids" / f"tunnel-{h}.pid"
        pid, port = daemons.read_pid(pid_f), int(ncfg.get("tunnel_port") or hub_port)
        spec = f"{port}:127.0.0.1:{hub_port}"
        command = daemons.process_command(pid) if daemons.pid_alive(pid) else ""
        ours = "-o ServerAliveCountMax=3 -R " in command        # also those of earlier versions, but no other `ssh` that has this PID now
        forward = ["-R", f"127.0.0.1:{spec}"]        # without the address, one of IPv4 and IPv6 is enough for OpenSSH; the agent uses IPv4
        shared = pid_f.is_file() and pid_f.read_text(encoding="utf-8").strip() == f"shared {spec}"
        # An earlier one may go to another port or server.
        alive = ours and spec in command and command.split()[-1] == ssh_target or shared and not ask_shared(ssh_bin, "check", ssh_target)
        if alive and log_f.is_file() and re.search(rf"forwarding failed for listen port {port}\b", log_f.read_text(encoding="utf-8", errors="replace")):
            alive = False
        if shared and alive:
            USE_SHARED.add(ssh_target)

        if action == "stop":
            if ours:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
            elif shared:
                ask_shared(ssh_bin, "cancel", ssh_target, *forward)
                pid_f.unlink()
            results.append({"node": h, "ssh": ssh_target, "status": "stopped", "pid": pid})
            continue

        if action == "check":
            results.append({"node": h, "ssh": ssh_target, "status": "up" if alive else "down", "pid": pid if alive else 0})
            continue

        # action == "ensure"
        if alive and h not in silent:
            results.append({"node": h, "ssh": ssh_target, "status": "already_up", "pid": pid})
            continue
        if ours:
            daemons.stop_and_wait(pid)
        if ssh_target in USE_SHARED:
            at, error = time.time(), ask_shared(ssh_bin, "forward", ssh_target, *forward)
            for file, text in ((pid_f, "" if error else f"shared {spec}"), (log_f, error)):
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(f"{text}\n", encoding="utf-8")
            results.append({"node": h, "ssh": ssh_target, "status": "failed" if error else "shared", "forward": spec, **({"error": error} if error else {}), "at": at})
            continue

        cmd = [
            ssh_bin,
            "-N",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
            *OWN,                                   # otherwise it ends with the user's terminals, or they with it
            "-o", "ExitOnForwardFailure=no",         # the user's configuration may forward a port that one of their terminals has; `alive` looks for ours
            "-o", "LogLevel=INFO",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            *forward,
            ssh_target,
        ]
        log_f.unlink(missing_ok=True)                # what it says is about this process only
        at, new_pid = time.time(), daemons.spawn_daemon(cmd, log_f, pid_f)
        time.sleep(0.15)
        if daemons.pid_alive(new_pid):
            results.append({"node": h, "ssh": ssh_target, "status": "started", "pid": new_pid, "forward": spec, "at": at})
        else:
            err = ""
            try:
                err = log_f.read_text(encoding="utf-8", errors="replace").strip()[-240:]
            except OSError:
                pass
            results.append({"node": h, "ssh": ssh_target, "status": "failed", "error": err or "ssh tunnel exited immediately", "at": at})
    return results


def tunnel_error(state_dir: Path, node: str) -> str:
    """The last words of the SSH process that kept the tunnel of this node."""
    log = state_dir / "logs" / f"tunnel-{node}.log"
    said = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] if log.is_file() else []
    return said[0][-240:] if said else f"see {log}"


USED_PY = r"""
import socket
def used(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return True
    with socket.socket() as s:  # some other program may hold it without listening there
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return True
    return False
"""

_PORT_PY = USED_PY + r"""
import sys
mine, port = int(sys.argv[1]), int(sys.argv[2])
while used(port):
    port += 1
print(int(used(mine)), port)
"""


def move_tunnel(doc: dict, cluster_files: list[Path], state_dir: Path, h: str, ssh_bin: str, tries: int) -> str:
    """Give a node another port for its tunnel if something there holds the one it has: another program, or the remote end of a tunnel that
    broke off. Return 'moved', 'free' if nothing holds it, or what went wrong."""
    node, hub_port = doc["nodes"][h], cluster_json.parse_host_port(str((doc.get("hub") or {}).get("listen") or ""), 18800)[1]
    port = int(node.get("tunnel_port") or hub_port)
    start = port + random.randrange(1, 100) if tries else hub_port      # others may be looking for a port there at the same moment
    try:
        r = ssh(ssh_bin, str(node["ssh"]).strip(), python_command(str(node.get("python") or "python3"), _PORT_PY, str(port), str(start)), timeout=30)
        taken, free = map(int, r.stdout.split()[-2:])
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    except ValueError:
        return (r.stderr.strip() or "no answer").splitlines()[-1]
    if not taken:
        return "free"
    node["tunnel_port"] = free
    for file in cluster_files:                       # the user may have changed something else in the meantime
        now = json.loads(file.read_text(encoding="utf-8"))
        if h in (now.get("nodes") or {}):
            now["nodes"][h]["tunnel_port"] = free
            cluster_json.replace_json(file, now)
    settings = json.loads((state_dir / f"agent-{h}.json").read_text(encoding="utf-8"))
    if not node.get("hub_url"):
        settings["hub"] = f"http://127.0.0.1:{free}"
        cluster_json.replace_json(state_dir / f"agent-{h}.json", settings)
    return "moved"
