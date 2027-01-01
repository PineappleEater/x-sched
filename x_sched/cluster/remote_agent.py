"""Installs, starts and stops the agent on another machine, over SSH."""
from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path

from ..kernel import agent
from . import connections, silent_nodes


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
key, cfg, new = read(key_p), read(cfg_p), payload["agent_cfg_text"]
changed = key != payload["key_text"] or cfg != new

def finds_hub():  # Only the port of the Hub has changed. This agent looks for it within a minute, and with a restart the items of its arrays would start again
    try:
        if key != payload["key_text"] or dict(json.loads(cfg), hub="") != dict(json.loads(new), hub=""):
            return False
        home = os.path.expanduser(json.loads(new)["root"])
        jobs = os.path.join(home, "running")
        return read(os.path.join(home, "agent.lock")) == "%d\n" % pid and any(
            json.loads(read(os.path.join(jobs, f)) or "{}").get("array") for f in os.listdir(jobs) if f.endswith(".json"))
    except (OSError, TypeError, ValueError):
        return False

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
if alive and changed and not finds_hub():  # it reads its settings once; its jobs keep running and are adopted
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


def bootstrap_remote_agent(
    host: str,
    ssh_target: str,
    remote_state_dir: str,
    work_dir: str,
    key_file: Path,
    agent_cfg_file: Path,
    ssh_bin: str = "ssh",
    python_bin: str = "python3",
) -> dict:
    agent_py = Path(agent.__file__)
    payload = {
        "host": host,
        "state_dir": remote_state_dir,
        "work": work_dir,
        "key_text": key_file.read_text(encoding="utf-8"),
        "agent_cfg_text": agent_cfg_file.read_text(encoding="utf-8"),
        "agent_b64": base64.b64encode(agent_py.read_bytes()).decode("ascii"),
    }
    try:
        cp = connections.ssh(ssh_bin, ssh_target, connections.python_command(python_bin, _REMOTE_BOOTSTRAP_PY), timeout=25, stdin=json.dumps(payload))
    except subprocess.TimeoutExpired:
        return {"host": host, "ssh": ssh_target, "ok": False, "error": "ssh bootstrap timed out (25s)"}
    except OSError as e:
        return {"host": host, "ssh": ssh_target, "ok": False, "error": str(e)}

    if cp.returncode != 0:
        return {
            "host": host,
            "ssh": ssh_target,
            "ok": False,
            "error": (said := ((cp.stderr.strip() or cp.stdout.strip()).splitlines() or [connections.SILENT if cp.returncode == 255 else f"exit code {cp.returncode}"])[-1][-300:]),
            "login": silent_nodes.login_result(said) if cp.returncode == 255 else "ok",
        }
    for line in reversed(cp.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except ValueError:
            continue
    return {"host": host, "ssh": ssh_target, "ok": True, "raw": cp.stdout.strip()[-200:]}


_REMOTE_STOP_PY = r"""
import os, signal, subprocess, sys
root, host = os.path.expanduser(sys.argv[1]), sys.argv[2]
pid_file = os.path.join(root, "pids", "agent-%s.pid" % host)
if os.path.isfile(pid_file):
    with open(pid_file) as f:
        pid = int(f.read())
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            said = f.read().decode("utf-8", "replace")
    except OSError:
        said = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], stdout=subprocess.PIPE, universal_newlines=True).stdout
    if os.path.join(root, "agent-%s.json" % host) in said:  # after a reboot the PID may belong to another process
        os.kill(pid, signal.SIGTERM)
    os.remove(pid_file)
""".strip()


def stop_remote_agent(name: str, node: dict, ssh_bin: str) -> str:
    """Return what went wrong, or ''. The jobs of the agent go on."""
    remote = connections.python_command(str(node.get("python") or "python3"), _REMOTE_STOP_PY, str(node.get("state_dir") or "~/.xkernel"), name)
    try:
        r = connections.ssh(ssh_bin, str(node["ssh"]).strip(), remote, timeout=25)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    return "" if r.returncode == 0 else (r.stderr.strip() or f"exit code {r.returncode}").splitlines()[-1]
