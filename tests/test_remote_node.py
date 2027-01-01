"""One person, several machines: a second machine joins a running cluster over SSH and stays usable when settings change.

A fake `ssh` gives the "remote" machine its own home directory. Both share the loopback interface, so on the remote machine the
port of the Hub is taken, as on a server where someone else runs x-sched.
"""
from __future__ import annotations

import base64
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from unittest import mock

from test_config_rules import _make_hub

from x_sched import cli, mcp_server
from x_sched.client import hub_api
from x_sched.cluster import cluster_json, daemons, deploy, remote_agent, render, silent_nodes
from x_sched.kernel import agent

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
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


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
        doc["nodes"]["box"].update(gpu_source="mock:", mem_floor_gib=0.1, disk_floor_gib=0.1)
        path = self.state / "cluster.json"
        self.state.mkdir()
        path.write_text(json.dumps(doc))
        self.addCleanup(self.stop, path)
        self.assertEqual(self.up(path)["nodes_online"], ["box"])
        return path

    def up(self, path: Path) -> dict:
        self.assertNotIn(":18800", json.loads(path.read_text())["hub"]["listen"], "a real cluster may use the default port")
        res = deploy.deploy_cluster(path, wait_s=15)
        self.assertTrue(res["ok"], res)
        return res

    def edit(self, path: Path, change) -> dict:
        doc = json.loads(path.read_text())
        change(doc)
        path.write_text(json.dumps(doc))
        return self.up(path)

    def stop(self, path: Path) -> None:
        deploy.stop_cluster(path)
        for pid_file in (self.remote / ".xkernel" / "pids").glob("*.pid"):      # `down` leaves remote agents running
            os.kill(int(pid_file.read_text()), signal.SIGTERM)

    def finish(self, name: str) -> dict:
        for _ in range(300):
            doc = hub_api.get(f"/v1/task/{name}")
            if doc["task"]["state"] in ("done", "failed"):
                return doc
            time.sleep(0.1)
        self.fail(f"{name} did not finish: {doc}")

    def wait(self, what, limit: float = 25.0):
        end = time.time() + limit
        while not (res := what()):
            self.assertLess(time.time(), end, (self.said(), silent_nodes.offline_nodes(self.state)))
            time.sleep(0.1)
        return res

    def said(self) -> str:
        log = self.state / "logs" / "reconnect.log"
        return log.read_text() if log.is_file() else ""


class RemoteNodeTests(ClusterCase):
    def test_a_node_joins_a_running_cluster_and_follows_it(self):
        path = self.start()
        added = deploy.add_node_to_cluster("gpu01")["deploy"]
        self.assertEqual(added["nodes_online"], ["box", "gpu01"], "the running Hub must learn about the new node")
        self.assertEqual(added["hub"]["status"], "restarted")
        near = json.loads(path.read_text())["nodes"]["gpu01"]["tunnel_port"]
        self.assertGreater(near, int(added["hub"]["url"].rpartition(":")[2]), "the port of the Hub is taken there")

        low_limits = dict(mem_floor_gib=0.1, disk_floor_gib=0.1)          # the default would pause a node with a full disk
        res = self.edit(path, lambda doc: doc["nodes"]["gpu01"].update(low_limits, work="~/workspace"))
        self.assertEqual([a["status"] for a in res["agents"]], ["already_running", "restarted"], "only gpu01 changed")
        again = self.up(path)
        self.assertEqual({again["hub"]["status"], again["panel"]["status"], *(a["status"] for a in again["agents"])}, {"already_running"})
        self.assertEqual([t["status"] for t in again["tunnels"]], ["already_up"])

        # A job on the new node, and its log.
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "hello", "--", "echo from $HOME"]), 0)
        doc = self.finish("hello")
        self.assertEqual((doc["task"]["state"], doc["attempts"][-1]["host"]), ("done", "gpu01"), doc["attempts"])
        self.assertFalse((self.remote / "~").exists(), "~ in the state path must be expanded")
        disks = self.wait(lambda: hub_api.get("/v1/telemetry")["hosts"].get("gpu01", {}).get("disks"))
        self.assertEqual([d["path"] for d in disks], ["~/workspace"], "the dashboard shows how full it is")
        shown, run = [], subprocess.run
        with mock.patch.object(subprocess, "run", side_effect=lambda cmd: shown.append(run(cmd, capture_output=True, text=True)) or shown[0]):
            self.assertEqual(cli.main(["logs", "hello"]), 0)
        self.assertIn(f"from {self.remote}", shown[0].stdout)
        self.assertEqual(mcp_server._tool_job_logs({"name": "hello"})["lines"], shown[0].stdout.splitlines())

        # The Hub checks declared files over SSH, also on macOS. The next job reads them on the same node.
        pipe = self.home / "pipe"
        pipe.mkdir()
        (pipe / "make.sh").write_text("#!/bin/bash\n# outputs=out.txt\necho made > out.txt\n")
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(pipe)
        os.environ["PWD"] = str(pipe)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cli.main(["run", "--cpu-only", "-n", "wait", "--", "sleep", "2"])
            cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "make", "--after", "wait", "make.sh"])
            cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "read", "--after", "make", "--", "cat out.txt"])
        self.wait(lambda: hub_api.get("/v1/task/wait")["task"]["state"] in ("running", "done"))
        os.rename(pipe, self.home / "pipe2")                              # both nodes share this disk: hide it from gpu01
        self.assertEqual(self.finish("read")["attempts"][-1]["cwd"], str(self.remote / "workspace" / "pipe"))
        self.assertEqual((self.remote / ".xkernel" / "agent-gpu01" / "logs" / "read.log").read_text().splitlines()[-1], "made")

        # Only gpu01 has the project, and its copy is older. It is found under the same name in the home directory.
        (self.remote / "proj").mkdir()
        for home, text in ((self.home, "new"), (self.remote, "old")):
            (home / "proj").mkdir(exist_ok=True)
            (home / "proj" / "show.py").write_text(f"print('{text}')\n")
        os.chdir(self.home / "proj")
        self.addCleanup(os.chdir, "/")
        os.environ["PWD"] = str(self.home / "proj")
        with redirect_stdout(io.StringIO()):
            cli.main(["run", "--cpu-only", "-n", "hold", "--", "sleep", "3"])
            cli.main(["run", "--cpu-only", "-n", "moved", "--after", "hold", "--", sys.executable, "show.py"])
        for _ in range(100):                                              # a directory must not disappear while a job starts there
            if hub_api.get("/v1/task/hold")["task"]["state"] == "running":
                break
            time.sleep(0.1)
        (self.home / "proj").rename(self.home / "elsewhere")              # both nodes share this disk: hide it from gpu01
        doc = self.finish("moved")
        hosts = [a["host"] for a in doc["attempts"]]
        self.assertIn(hosts, (["gpu01"], ["box", "gpu01"]), "a node without the directory is asked once")
        last = doc["attempts"][-1]
        self.assertEqual((last["cwd"], last["notes"]), (str(self.remote / "proj"), [
            f"show.py in {self.remote / 'proj'} differs from your copy at submission. The job uses the version on gpu01."]))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["why", "moved"]), 0)
        self.assertIn("note: show.py in", out.getvalue())
        self.assertIn(f"in {self.remote / 'proj'}\n", out.getvalue())

        # The Hub moves to another port: the tunnel, both agents and the dashboard have to follow.
        port = free_port()
        res = self.edit(path, lambda doc: doc["hub"].update(listen=f"127.0.0.1:{port}"))
        self.assertEqual(res["nodes_online"], ["box", "gpu01"])
        self.assertEqual((res["panel"]["status"], [t["status"] for t in res["tunnels"]]), ("restarted", ["started"]))
        self.assertIn(f"-R 127.0.0.1:{near}:127.0.0.1:{port} gpu01", daemons._process_command(res["tunnels"][0]["pid"]))
        self.assertFalse(daemons._pid_alive(again["tunnels"][0]["pid"]), "the tunnel to the old port must not stay behind")

        # Revoking the dashboard link: the Hub has to accept the new key.
        (self.state / "keys" / "panel.key").unlink()
        res = self.up(path)
        self.assertEqual((res["hub"]["status"], res["panel"]["status"]), ("restarted", "restarted"))
        self.assertNotEqual(res["panel"]["url"], again["panel"]["url"])
        self.assertIn("hosts", agent.Client(res["hub"]["url"], "panel", (self.state / "keys" / "panel.key").read_bytes().strip()).call("GET", "/v1/snapshot"))

    def test_a_node_that_is_removed(self):
        path = self.start(panel=False)
        self.edit(path, lambda doc: doc["nodes"].update(gpu01=dict(ssh="gpu01", tunnel_port=free_port(), mem_floor_gib=0.1, disk_floor_gib=0.1)))
        agent, tunnel = (int(p.read_text()) for p in (self.remote / ".xkernel" / "pids" / "agent-gpu01.pid", self.state / "pids" / "tunnel-gpu01.pid"))
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            for name, node in (("long", "gpu01"), ("elsewhere", "box")):
                cli.main(["run", "--cpu-only", "--node", node, "-n", name, "--", f"until [ -e {self.root}/end ]; do sleep 0.1; done"])
            for name, node in (("stuck", "gpu01"), ("free", "box")):
                cli.main(["ctl", "submit", "--name", name, "--after", "long", "--machines", node, "--pin-reason", "test", "--gpu-gib", "0", "--cmd", "true"])
            self.wait(lambda: {hub_api.get(f"/v1/task/{name}")["task"]["state"] for name in ("long", "elsewhere")} == {"running"})
            self.assertEqual(cli.main(["node", "rm", "gpu01"]), 0)
            self.assertEqual(cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "next", "--", "true"]), 1)
        self.assertIn("Removed node gpu01 (remaining: box)\n  Note:   jobs still run there: long. They go on, but x-sched follows them only if you add the node again\n"
                      "  Note:   jobs that may only run there wait: stuck. Cancel them, or add the node again\n", out.getvalue())
        self.assertIn("Rejected next: UNKNOWN_POOL: no node or pool named gpu01", out.getvalue())
        self.assertEqual(list(hub_api.get("/v1/snapshot")["hosts"]), ["box"])
        for _ in range(50):
            if not (daemons._pid_alive(agent) or daemons._pid_alive(tunnel)):
                break
            time.sleep(0.1)
        self.assertFalse(daemons._pid_alive(agent) or daemons._pid_alive(tunnel))
        self.assertFalse((self.remote / ".xkernel" / "pids" / "agent-gpu01.pid").exists())

        with redirect_stdout(out), redirect_stderr(out):                  # added again: x-sched follows the job that is still there
            cli.main(["node", "add", "gpu01"])
        (self.root / "end").touch()
        self.assertEqual([self.finish(name)["task"]["state"] for name in ("long", "stuck")], ["done", "done"])
        doc, agent = path.read_text(), self.remote / ".xkernel" / "pids" / "agent-gpu01.pid"
        with redirect_stdout(out):
            self.assertEqual(cli.main(["node", "rm", "gpu01", "--no-deploy"]), 0)
        self.assertEqual(list(json.loads(path.read_text())["nodes"]), ["box"])
        self.assertTrue(daemons._pid_alive(int(agent.read_text())))
        self.assertIn("gpu01", hub_api.get("/v1/snapshot")["hosts"], "nobody has told the Hub")
        path.write_text(doc)
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        self.addCleanup(lambda: (other.kill(), other.wait()))
        os.kill(int(agent.read_text()), signal.SIGTERM)                   # after a restart of the server, its PID belongs to another program
        agent.write_text(f"{other.pid}\n")
        self.assertEqual(deploy.remove_node_from_cluster("gpu01")["warnings"], [])
        self.assertIsNone(other.poll())
        doc = json.loads(path.read_text())
        doc["nodes"]["gpu99"] = dict(ssh="gpu99")
        path.write_text(json.dumps(doc))
        self.assertEqual(deploy.remove_node_from_cluster("gpu99")["warnings"],
                         ["the agent there could not be stopped: ssh: Could not resolve hostname gpu99. Without the Hub it starts no jobs"])

    def test_agent_moves_state_that_an_earlier_version_kept_under_a_literal_tilde(self):
        old = self.remote / "~" / ".xkernel" / "agent-gpu01"
        (old / "running").mkdir(parents=True)
        (old / "outbox.json").write_text("[]")
        (self.remote / ".xkernel" / "keys").mkdir(parents=True)
        (self.remote / ".xkernel" / "keys" / "gpu01.key").write_text("k")
        cfg = self.root / "agent.json"
        cfg.write_text(json.dumps({"host": "gpu01", "hub": "http://127.0.0.1:1", "key_file": "~/.xkernel/keys/gpu01.key",
                                   "root": "~/.xkernel/agent-gpu01", "work": "~/workspace"}))
        code = ("import json, sys; from x_sched.kernel.agent import Agent; a = Agent(sys.argv[1]); "
                "print(json.dumps([a.root, a.work]))")
        env = dict(os.environ, HOME=str(self.remote), PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        for _ in range(2):
            out = subprocess.run([sys.executable, "-c", code, str(cfg)], cwd=self.remote, env=env, capture_output=True, text=True)
            self.assertEqual(json.loads(out.stdout), [str(self.remote / ".xkernel" / "agent-gpu01"), str(self.remote / "workspace")], out.stderr)
        (old / "running" / "a.rc").write_text("0")                        # a job started by the old version ends now
        self.assertEqual((self.remote / ".xkernel" / "agent-gpu01" / "running" / "a.rc").read_text(), "0")


class ReconnectTests(ClusterCase):
    """After the laptop has slept, or the server was restarted, nobody has to run `x-sched up`."""

    def pair(self) -> Path:
        path = self.start(panel=False)
        def quick(doc):
            doc["hub_extra"] = dict(stale_s=2, revive_after_s=2, revive_backoff_s=[0.5, 1], round_s=0.2)
            doc["nodes"]["gpu01"] = dict(ssh="gpu01", tunnel_port=free_port(), mem_floor_gib=0.1, disk_floor_gib=0.1)
            for node in doc["nodes"].values():
                node["agent_extra"] = dict(poll_wait_s=0.5, retry_min_s=0.2, retry_max_s=0.4)
        self.assertEqual(self.edit(path, quick)["nodes_online"], ["box", "gpu01"])
        return path

    def tunnel(self) -> int:
        return daemons._read_pid(self.state / "pids" / "tunnel-gpu01.pid")

    def hold(self, port: int) -> socket.socket | None:
        try:
            return socket.create_server(("127.0.0.1", port))
        except OSError:                                                   # the process that had it is not quite gone
            return None

    def heard_since(self, at: float) -> bool:
        gpu01 = hub_api.get("/v1/snapshot")["hosts"].get("gpu01") or {"last": 0}
        return gpu01["last"] > at and not gpu01["stale"]

    def refuse(self, text: str) -> Path:
        """From now on, `ssh` fails. Return a file with one line for each try."""
        tries = self.root / "tries"
        tries.unlink(missing_ok=True)
        self.set_ssh(f'#!/bin/bash\n[ "$1" = -G ] || echo "$*" >> {tries}\necho {text!r} >&2\nexit 255\n')
        return tries

    def test_the_hub_connects_a_node_again(self):
        path = self.pair()
        first, agent = self.tunnel(), self.remote / ".xkernel" / "pids" / "agent-gpu01.pid"
        old_agent = int(agent.read_text())
        os.kill(first, signal.SIGKILL)                                    # the server was restarted
        os.kill(old_agent, signal.SIGKILL)
        at = time.time()
        self.wait(lambda: self.heard_since(at))
        self.assertNotEqual(int(agent.read_text()), old_agent)
        self.wait(lambda: self.said().endswith(" gpu01: connected again\n"))
        self.assertEqual(hub_api.get("/v1/snapshot")["offline"], {})

        slept = self.tunnel()                                             # the process is still there, but nothing gets through
        (self.root / "bin" / "dead").write_text(str(slept))
        at = time.time() + 1
        self.wait(lambda: self.tunnel() != slept and self.heard_since(at))
        self.assertFalse(daemons._pid_alive(slept))

        doc = json.loads(path.read_text())
        doc["nodes"]["gpu01"]["label"] = "a change that the user has not applied yet"
        path.unlink()
        path.symlink_to(self.root / "dotfiles.json")
        path.write_text(json.dumps(doc))
        port = doc["nodes"]["gpu01"]["tunnel_port"]
        os.kill(self.tunnel(), signal.SIGKILL)
        with self.wait(lambda: self.hold(port)):                          # the server has not noticed yet, and keeps the port
            at = time.time() + 1
            self.wait(lambda: self.heard_since(at))
        now = json.loads(path.read_text())["nodes"]["gpu01"]
        self.assertNotEqual(now["tunnel_port"], port)
        self.assertEqual(now, {**doc["nodes"]["gpu01"], "tunnel_port": now["tunnel_port"]})
        self.assertTrue(path.is_symlink())
        again = self.up(path)
        self.assertEqual([t["status"] for t in again["tunnels"]], ["already_up"])
        self.assertEqual([a["status"] for a in again["agents"]], ["already_running", "already_running"])

    def test_items_of_an_array_go_on_when_the_port_changes(self):
        path = self.pair()
        begun, agent = self.remote / "begun", self.remote / ".xkernel" / "pids" / "agent-gpu01.pid"
        with redirect_stdout(io.StringIO()):
            cli.main(["ctl", "submit", "--name", "sweep", "--array", "2", "--max-workers", "1", "--machines", "gpu01", "--pin-reason", "test", "--gpu-gib", "0",
                      "--cpu", "1", "--cmd", f"echo $XK_ITEM >> {begun}; until [ -e {begun}.end ]; do sleep 0.1; done"])
        self.wait(begun.exists)
        old_agent, port = agent.read_text(), json.loads(path.read_text())["nodes"]["gpu01"]["tunnel_port"]
        os.kill(self.tunnel(), signal.SIGKILL)
        other = self.wait(lambda: self.hold(port))                        # a program that has nothing to do with x-sched
        self.addCleanup(other.close)
        def turn_away(server):
            with suppress(OSError):
                while True:
                    server.accept()[0].close()
        threading.Thread(target=turn_away, args=(other,), daemon=True).start()
        at = time.time() + 1
        self.wait(lambda: self.heard_since(at))
        self.assertNotEqual(json.loads(path.read_text())["nodes"]["gpu01"]["tunnel_port"], port)
        self.assertEqual((agent.read_text(), begun.read_text()), (old_agent, "0\n"))

        deploy.stop_cluster(path)                                        # a Hub that has just started knows nothing about the agent
        port = json.loads(path.read_text())["nodes"]["gpu01"]["tunnel_port"]
        another = self.wait(lambda: self.hold(port))
        self.addCleanup(another.close)
        threading.Thread(target=turn_away, args=(another,), daemon=True).start()
        self.assertEqual(self.up(path)["nodes_online"], ["box", "gpu01"])
        self.assertNotEqual(json.loads(path.read_text())["nodes"]["gpu01"]["tunnel_port"], port)
        self.assertEqual((agent.read_text(), begun.read_text()), (old_agent, "0\n"))
        Path(f"{begun}.end").touch()
        self.assertEqual(self.finish("sweep")["task"]["state"], "done")
        self.assertEqual(begun.read_text(), "0\n1\n")

    def test_a_refused_login_is_not_tried_for_ever(self):
        path = self.pair()
        ssh = self.ssh.read_text()
        with redirect_stdout(io.StringIO()):
            cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "long", "--", "sleep", "60"])
        self.wait(lambda: hub_api.get("/v1/task/long")["task"]["state"] == "running")
        tries = self.refuse("me@gpu01: Permission denied (publickey).")
        res = deploy.deploy_cluster(path)                                # the tunnel is still there
        self.assertEqual((res["ok"], res["nodes_online"], res["offline"], res["warnings"]),
                         (False, ["box", "gpu01"], {}, ["gpu01 works, but x-sched could not log in to it: me@gpu01: Permission denied (publickey). "
                                                        "If its connection breaks, it stays offline until `ssh gpu01` works without a password"]))
        self.set_ssh(ssh)
        obstacle = self.remote / ".xkernel" / "agent-gpu01.json.tmp"
        obstacle.mkdir()
        res = deploy.deploy_cluster(path)
        self.assertEqual((res["nodes_online"], res["offline"]), (["box", "gpu01"], {}))
        self.assertRegex(res["warnings"][0], "^gpu01 works, but x-sched could not update its agent: IsADirectoryError: .*json.tmp'$")
        obstacle.rmdir()
        self.assertEqual(deploy.deploy_cluster(path)["warnings"], [])
        tries = self.refuse("me@gpu01: Permission denied (publickey).")
        os.kill(self.tunnel(), signal.SIGKILL)
        self.wait(lambda: silent_nodes.offline_nodes(self.state).get("gpu01", {}).get("denied") == silent_nodes.MAX_DENIED)
        time.sleep(2)
        self.assertEqual(len(tries.read_text().splitlines()), silent_nodes.MAX_DENIED, "one login for each try")
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main(["status"])
            cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "late", "--", "true"])
            self.wait(lambda: cli.main(["why", "late"]) == 0)
            cli.main(["why", "long"])
        self.assertIn("gpu01 has not reported for", hub_api.get("/v1/task/long")["attempts"][0]["notes"][0])
        said = "me@gpu01: Permission denied (publickey). x-sched has stopped trying. When `ssh gpu01` works without a password, run `x-sched up`"
        self.assertEqual(out.getvalue().count(said), 3, out.getvalue())
        self.assertRegex(out.getvalue(), "placed on gpu01/cpu.*\n  note: gpu01 has not reported for [0-9]+ s: me@gpu01: Permission denied")
        self.assertRegex(out.getvalue(), "\ngpu01 .* STALE.*\n  has not reported for")

        self.set_ssh(ssh)
        self.assertEqual(self.up(path)["nodes_online"], ["box", "gpu01"])
        self.assertEqual(self.finish("late")["task"]["state"], "done")
        long = hub_api.get("/v1/task/long")
        self.assertEqual((long["task"]["state"], long["attempts"][0]["notes"], len(long["attempts"])), ("running", [], 1))
        hub_api.post("/v1/cancel", {"task": "long"})
        self.assertEqual(silent_nodes.offline_nodes(self.state), {})

    def test_a_node_that_was_off_when_the_cluster_started(self):
        path, ssh = self.start(panel=False), self.ssh.read_text()
        self.refuse("ssh: connect to host gpu01 port 22: Connection refused")
        doc = json.loads(path.read_text())
        doc["hub_extra"] = dict(stale_s=2, revive_after_s=1, revive_backoff_s=[0.5, 1], round_s=0.2)
        doc["nodes"]["gpu01"] = dict(ssh="gpu01", tunnel_port=free_port(), mem_floor_gib=0.1, disk_floor_gib=0.1)
        for node in doc["nodes"].values():
            node["agent_extra"] = dict(poll_wait_s=0.5, retry_min_s=0.2, retry_max_s=0.4)
        path.write_text(json.dumps(doc))
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli.main(["up", str(path), "--no-guard", "--local-only"]), 0)
            self.assertNotIn("revive", json.loads((self.state / "hub.json").read_text()), "the user wants this machine only")
            self.assertEqual(cli.main(["up", str(path), "--no-guard"]), 1)
            cli.main(["run", "--cpu-only", "--node", "gpu01", "-n", "first", "--", "true"])
            self.wait(lambda: cli.main(["why", "first"]) == 0 and "gpu01     has not" in out.getvalue())
            cli.main(["status"])
        said = "has not reported since x-sched started: ssh: connect to host gpu01 port 22: Connection refused. x-sched keeps trying to connect\n"
        self.assertRegex(out.getvalue(), f"\ngpu01 +{said}", "status")
        self.assertIn(f" gpu01     {said}", out.getvalue(), "why")
        self.assertIn("  Offline:   gpu01: ssh: connect to host gpu01 port 22: Connection refused. x-sched keeps trying to connect\n", out.getvalue())
        self.assertIn("port 22: Connection refused. x-sched keeps trying", mcp_server._tool_cluster_status({})["nodes"]["gpu01"]["offline"])
        policy = json.loads((self.state / "policy.json").read_text())
        (self.state / "policy.json").write_text(json.dumps(dict(policy, gpu_access=dict(gpu01={"0": dict(state="off")}))))
        self.assertIn("switched off in the dashboard, so x-sched does not connect it", deploy.deploy_cluster(path)["offline"]["gpu01"])
        (self.state / "policy.json").write_text(json.dumps(policy))
        doc["hub_extra"]["revive"] = {}                                   # the user does not want the Hub to connect nodes
        path.write_text(json.dumps(doc))
        self.assertIn("Connection refused. If the machine is on, `x-sched up` connects it again", deploy.deploy_cluster(path)["offline"]["gpu01"])
        del doc["hub_extra"]["revive"]
        path.write_text(json.dumps(doc))
        tries = self.refuse("me@gpu01: Permission denied (publickey).")
        res = deploy.deploy_cluster(path)
        self.assertIn("denied (publickey). x-sched has stopped trying.", res["offline"]["gpu01"])
        self.assertEqual(res["warnings"], [])
        self.refuse("ssh: connect to host gpu01 port 22: No route to host")
        self.assertIn("No route to host. x-sched has stopped trying.", deploy.deploy_cluster(path)["offline"]["gpu01"], "nothing has changed about the login")
        tries = self.refuse("me@gpu01: Permission denied (publickey).")
        time.sleep(4)
        self.assertFalse(tries.exists(), "the user has been told, and the Hub does not try again")
        self.set_ssh(ssh)
        self.up(path)
        self.assertEqual(self.finish("first")["task"]["state"], "done")

    def test_down_and_up_end_what_the_hub_has_begun(self):
        path, ssh = self.pair(), self.ssh.read_text()
        self.set_ssh("#!/bin/bash\nexec sleep 20\n")                # the server does not answer
        os.kill(self.tunnel(), signal.SIGKILL)
        running = lambda: daemons._is_ours(daemons._read_pid(self.state / "pids" / "reconnect.pid"), str(self.state))
        self.wait(running)
        self.set_ssh(ssh)
        at = time.time()
        self.assertEqual(self.up(path)["nodes_online"], ["box", "gpu01"])
        self.assertLess(time.time() - at, 10)
        self.set_ssh("#!/bin/bash\nexec sleep 20\n")
        os.kill(self.tunnel(), signal.SIGKILL)
        self.wait(running)
        self.set_ssh(ssh)
        at = time.time()
        deploy.stop_cluster(path)
        self.assertLess(time.time() - at, 5)
        self.assertFalse(running() or daemons._pid_alive(self.tunnel()))

    def test_a_node_that_is_removed_while_the_hub_connects_it(self):
        self.pair()
        begun, agent = self.root / "begun", self.remote / ".xkernel" / "pids" / "agent-gpu01.pid"
        bootstrap = base64.b64encode(remote_agent._REMOTE_BOOTSTRAP_PY.encode()).decode()
        slow = f'#!/bin/bash\ncase "$*" in *{bootstrap[:60]}*) cat > {begun}.in; exec < {begun}.in; touch {begun}; sleep 2;; esac\n'
        self.set_ssh(slow + self.ssh.read_text().split("\n", 1)[1])
        os.kill(int(agent.read_text()), signal.SIGKILL)
        os.kill(self.tunnel(), signal.SIGKILL)
        self.wait(begun.exists)                                           # the Hub is about to start the agent
        self.assertEqual(deploy.remove_node_from_cluster("gpu01")["warnings"], [])
        time.sleep(2.5)
        self.assertFalse(agent.exists())

    def test_two_up_at_the_same_time(self):
        path = self.start(panel=False)
        deploy.stop_cluster(path)
        with ThreadPoolExecutor(2) as pool:
            both = list(pool.map(lambda _: deploy.deploy_cluster(path), range(2)))
        self.assertEqual(sorted(res["hub"]["status"] for res in both), ["already_running", "started"])
        self.assertEqual(sorted(res["agents"][0]["status"] for res in both), ["already_running", "started"])
        with mock.patch.object(daemons, "only_one", side_effect=lambda *a, real=daemons.only_one: real(*a, wait_s=0.2)), daemons.only_one(self.state):
            self.assertIn("another `x-sched up` is still running", deploy.deploy_cluster(path)["error"])


class ReviveTests(unittest.TestCase):
    def test_one_process_for_all_nodes_that_are_due(self):
        with tempfile.TemporaryDirectory() as td:
            hub = _make_hub(td, extra_cfg=dict(revive={"a": "again {hosts}", "my b": "again {hosts}", "c": "other", "d": "other", "e": "again {hosts}"}, revive_after_s=10, revive_backoff_s=[5, 20]))
            self.addCleanup(hub.db.con.close)
            hub.since, started = 1000.0, []
            hub.hosts["e"] = {"last": 1005.0}
            busy = mock.Mock(poll=lambda: None)
            with mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **kw: started.append(cmd) or busy):
                hub.revive(1010.0)
                self.assertEqual(started, [], "nothing is late yet")
                hub.revive(1011.0)
                self.assertEqual(started, ["again a 'my b'", "other", "other"])
                hub.revive(1017.0)
                self.assertEqual(started[3:], ["other", "other"], "the first one is still at work")
                busy.poll = lambda: 1
                hub.revive(1018.0)
                self.assertEqual(started[5:], ["again a 'my b' e"])
                hub.revive(1019.0)
                self.assertEqual(len(started), 6, "a pause before the next try")


if __name__ == "__main__":
    unittest.main()
