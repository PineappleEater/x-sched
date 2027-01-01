"""A whole cluster in a throwaway home directory, with an `ssh` that reaches a second machine, or only its state directory."""
from __future__ import annotations

import io
import json
import os
import secrets
import socket
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from unittest import mock

from support.hubs import run_att, serve
from support.processes import end_processes_of
from support.wait import wait_until

from x_sched import cli
from x_sched.client import hub_api
from x_sched.cluster import cluster_json, deploy, render, silent_nodes
from x_sched.kernel.hub import Hub

FAKE_SSH = """#!/bin/bash
for arg in "$@"; do
  if [ "$arg" = "-N" ]; then exec {python} {tunnel} "$@"; fi
  if [ "$arg" = "gpu99" ]; then echo "ssh: Could not resolve hostname gpu99" >&2; exit 255; fi
done
case "${{@: -1}}" in *$'\n'*) echo "csh would say: Unmatched quote" >&2; exit 1;; esac
cd {home} && HOME={home} exec bash -c "${{@: -1}}"
"""

# The file `dead` names a tunnel whose connection is gone although its process is still there.
TUNNEL = """
import os, socket, sys, threading
near, far = sys.argv[sys.argv.index("-R") + 1].removeprefix("127.0.0.1:").split(":127.0.0.1:")
def dead():
    try:
        return open(os.path.join(os.path.dirname(__file__), "dead")).read() == str(os.getpid())
    except OSError:
        return False
def pump(a, b):
    try:
        while data := a.recv(65536):
            if not dead():
                b.sendall(data)
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass
try:
    server = socket.create_server(("127.0.0.1", int(near)))
except OSError:
    sys.exit(f"Error: remote port forwarding failed for listen port {near}")
while True:
    a = server.accept()[0]
    try:
        b = socket.create_connection(("127.0.0.1", int(far)))
    except OSError:
        a.close()
        continue
    for pair in ((a, b), (b, a)):
        threading.Thread(target=pump, args=pair, daemon=True).start()
"""


def free_port() -> int:
    """A port for a server that starts later. The system gives those from 32768 on to connections, and one of them could take it until then."""
    while True:
        port = 20000 + secrets.randbelow(12768)
        with suppress(OSError), socket.create_server(("127.0.0.1", port)):
            return port


def run_cli(argv, entry=cli.main):
    """Run a command in this process: (exit code, what it prints, what it complains about)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = entry(argv)
    return rc, out.getvalue(), err.getvalue()


class ClusterCase(unittest.TestCase):
    """A real Hub, dashboard and agent in a throwaway home directory, and `ssh gpu01` with a home of its own."""

    def setUp(self):
        saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(saved), cluster_json.reset_profile_cache()))
        for name in [n for n in os.environ if n.startswith(("XK_", "XSCHED_", "XP_"))]:
            del os.environ[name]
        cluster_json.reset_profile_cache()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        self.home, self.remote = self.root / "home", self.root / "remote"
        for d in (self.home, self.remote / "workspace", self.root / "bin"):
            d.mkdir(parents=True)
        self.ssh = self.root / "bin" / "ssh"
        (self.root / "bin" / "tunnel.py").write_text(TUNNEL)
        self.set_ssh(FAKE_SSH.format(python=sys.executable, home=self.remote, tunnel=self.root / "bin" / "tunnel.py"))
        os.environ.update(HOME=str(self.home), PATH=f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}")
        self.state = self.home / ".xkernel"

    def set_ssh(self, script: str) -> None:
        """Replace the `ssh` of the user. Linux does not let a program that runs be written to, and the Hub may be running it."""
        new = self.ssh.with_suffix(".new")
        new.write_text(script)
        new.chmod(0o755)
        new.replace(self.ssh)

    def start(self, panel: bool = True) -> Path:
        doc = render.scaffold_cluster_doc(host="box", work=str(self.root / "work"), port=free_port(), panel_port=free_port() if panel else 0,
                                           state_dir=str(self.state))
        doc["nodes"]["box"]["gpu_source"] = "mock:"
        path = self.state / "cluster.json"
        self.state.mkdir()
        path.write_text(json.dumps(doc))
        self.addCleanup(self.stop, path)
        self.assertEqual(self.up(path)["nodes_online"], ["box"])
        return path

    def up(self, path: Path) -> dict:
        doc = json.loads(path.read_text())
        self.assertNotIn(":18800", doc["hub"]["listen"], "a real cluster may use the default port")
        for name, node in doc["nodes"].items():                     # the computer that runs the tests may be busy, and its disk nearly full
            doc["nodes"][name] = {"mem_floor_gib": 0.1, "disk_floor_gib": 0.1, **node, "agent_extra": {"cpu_overload_mult": 0, **node.get("agent_extra", {})}}
        path.write_text(json.dumps(doc))
        res = deploy.deploy_cluster(path, wait_s=60)
        self.assertTrue(res["ok"], res)
        return res

    def edit(self, path: Path, change) -> dict:
        doc = json.loads(path.read_text())
        change(doc)
        path.write_text(json.dumps(doc))
        return self.up(path)

    def stop(self, path: Path) -> None:
        deploy.stop_cluster(path)
        end_processes_of(self.root)                                  # jobs, and the agents of other machines: `down` leaves them running

    def hold(self, name: str):
        """Start a job that ends when the returned function is called. Jobs that come `--after` it wait as long as the test needs."""
        began, end = self.root / f"{name}.began", self.root / f"{name}.end"
        run_cli(["run", "--cpu-only", "-n", name, "--", f"touch {began}; until [ -e {end} ]; do sleep 0.1; done"])
        wait_until(began.exists)                                     # the Hub says `running` already when it sends the job to the node
        return end.touch

    def attempts(self, name: str) -> list[str]:
        """Their states. Unlike that of the job, `running` means that the node has started it."""
        return [a["state"] for a in hub_api.get(f"/v1/task/{name}")["attempts"]]

    def finish(self, name: str) -> dict:
        ask = lambda: hub_api.get(f"/v1/task/{name}")
        wait_until(lambda: ask()["task"]["state"] in ("done", "failed"), every=0.1, instead=ask)
        return ask()

    def wait(self, what, limit: float = 25.0):
        return wait_until(what, limit, 0.1, instead=lambda: (self.said(), silent_nodes.offline_nodes(self.state)))

    def said(self) -> str:
        log = self.state / "logs" / "reconnect.log"
        return log.read_text() if log.is_file() else ""


class StateCase(unittest.TestCase):
    """A state directory of its own, and a Hub that runs in the test."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        self.state = self.tmp / "xk"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("XK_", "XSCHED_"))}
        env.update(XK_STATE_DIR=str(self.state), HOME=str(self.tmp))
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        cluster_json.reset_profile_cache()
        self.addCleanup(cluster_json.reset_profile_cache)

    def init(self, **defaults):
        self.port = free_port()
        run_cli(["init", str(self.state), "--host", "devbox", "--work", str(self.tmp), "--port", str(self.port), "--panel-port", "0"])
        if defaults:
            path = self.state / "cluster.json"
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["defaults"].update(defaults)
            path.write_text(json.dumps(doc), encoding="utf-8")
            render.render_cluster(path)

    def start_hub(self, **config):
        hub = Hub({**json.loads((self.state / "hub.json").read_text(encoding="utf-8")), **config})
        serve(self, hub, self.port)
        return hub

    def write_log(self, hub, name, text):
        """The job runs on the node devbox, and has written `text`."""
        root = json.loads((self.state / "agent-devbox.json").read_text(encoding="utf-8"))["root"]
        logs = Path(root).expanduser() / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{name}.log").write_text(text, encoding="utf-8")
        run_att(hub, hub.tasks[name], "devbox/0", time.time())
