"""One person, several machines: a second machine joins a running cluster over SSH and stays usable when settings change.

A fake `ssh` gives the "remote" machine its own home directory. It shares the loopback interface, so no tunnel is needed.
"""
from __future__ import annotations

import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched import cli, mcp_server
from x_sched.kernel import cluster, xctl

FAKE_SSH = """#!/bin/bash
for arg in "$@"; do
  if [ "$arg" = "-N" ]; then exec {python} -c 'import time; time.sleep(600)' "$@"; fi
done
cd {home} && HOME={home} exec bash -c "${{@: -1}}"
"""


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as s:
        return s.getsockname()[1]


class RemoteNodeTests(unittest.TestCase):
    def setUp(self):
        saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(saved), cluster.reset_profile_cache()))
        for name in [n for n in os.environ if n.startswith(("XK_", "XSCHED_", "XP_"))]:
            del os.environ[name]
        cluster.reset_profile_cache()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        self.home, self.remote = self.root / "home", self.root / "remote"
        for d in (self.home, self.remote / "workspace", self.root / "bin"):
            d.mkdir(parents=True)
        self.ssh = self.root / "bin" / "ssh"
        self.ssh.write_text(FAKE_SSH.format(python=sys.executable, home=self.remote))
        self.ssh.chmod(0o755)
        os.environ.update(HOME=str(self.home), PATH=f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}")
        self.state = self.home / ".xkernel"

    def start(self) -> Path:
        doc = cluster.scaffold_cluster_doc(host="box", work=str(self.root / "work"), port=free_port(), panel_port=free_port(),
                                           state_dir=str(self.state))
        doc["nodes"]["box"].update(gpu_source="mock:", mem_floor_gib=0.1, disk_floor_gib=0.1)
        path = self.state / "cluster.json"
        self.state.mkdir()
        path.write_text(json.dumps(doc))
        self.addCleanup(self.stop, path)
        self.assertEqual(self.up(path)["nodes_online"], ["box"])
        return path

    def up(self, path: Path) -> dict:
        res = cluster.deploy_cluster(path, wait_s=15)
        self.assertTrue(res["ok"], res)
        return res

    def edit(self, path: Path, change) -> dict:
        doc = json.loads(path.read_text())
        change(doc)
        path.write_text(json.dumps(doc))
        return self.up(path)

    def stop(self, path: Path) -> None:
        cluster.stop_cluster(path)
        for pid_file in (self.remote / ".xkernel" / "pids").glob("*.pid"):      # `down` leaves remote agents running
            os.kill(int(pid_file.read_text()), signal.SIGTERM)

    def finish(self, name: str) -> dict:
        for _ in range(300):
            doc = xctl.get(f"/v1/task/{name}")
            if doc["task"]["state"] in ("done", "failed"):
                return doc
            time.sleep(0.1)
        self.fail(f"{name} did not finish: {doc}")

    def test_a_node_joins_a_running_cluster_and_follows_it(self):
        path = self.start()
        added = cluster.add_node_to_cluster("gpu01")["deploy"]
        self.assertEqual(added["nodes_online"], ["box", "gpu01"], "the running Hub must learn about the new node")
        self.assertEqual(added["hub"]["status"], "restarted")

        low_limits = dict(mem_floor_gib=0.1, disk_floor_gib=0.1)          # the default would pause a node with a full disk
        res = self.edit(path, lambda doc: doc["nodes"]["gpu01"].update(low_limits))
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
        shown, run = [], subprocess.run
        with mock.patch.object(subprocess, "run", side_effect=lambda cmd: shown.append(run(cmd, capture_output=True, text=True)) or shown[0]):
            self.assertEqual(cli.main(["logs", "hello"]), 0)
        self.assertIn(f"from {self.remote}", shown[0].stdout)
        self.assertEqual(mcp_server._tool_job_logs({"name": "hello"})["lines"], shown[0].stdout.splitlines())

        # The Hub moves to another port: the tunnel, both agents and the dashboard have to follow.
        port = free_port()
        res = self.edit(path, lambda doc: doc["hub"].update(listen=f"127.0.0.1:{port}"))
        self.assertEqual(res["nodes_online"], ["box", "gpu01"])
        self.assertEqual((res["panel"]["status"], [t["status"] for t in res["tunnels"]]), ("restarted", ["started"]))
        self.assertIn(f"-R {port}:127.0.0.1:{port} gpu01", cluster._process_command(res["tunnels"][0]["pid"]))
        self.assertFalse(cluster._pid_alive(again["tunnels"][0]["pid"]), "the tunnel to the old port must not stay behind")

        # Revoking the dashboard link: the Hub has to accept the new key.
        (self.state / "keys" / "panel.key").unlink()
        res = self.up(path)
        self.assertEqual((res["hub"]["status"], res["panel"]["status"]), ("restarted", "restarted"))
        self.assertNotEqual(res["panel"]["url"], again["panel"]["url"])
        self.assertIn("hosts", xctl.Client(res["hub"]["url"], "panel", (self.state / "keys" / "panel.key").read_bytes().strip()).call("GET", "/v1/snapshot"))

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
        env = dict(os.environ, HOME=str(self.remote), PYTHONPATH=str(cluster.HERE.parent.parent))
        for _ in range(2):
            out = subprocess.run([sys.executable, "-c", code, str(cfg)], cwd=self.remote, env=env, capture_output=True, text=True)
            self.assertEqual(json.loads(out.stdout), [str(self.remote / ".xkernel" / "agent-gpu01"), str(self.remote / "workspace")], out.stderr)
        (old / "running" / "a.rc").write_text("0")                        # a job started by the old version ends now
        self.assertEqual((self.remote / ".xkernel" / "agent-gpu01" / "running" / "a.rc").read_text(), "0")


if __name__ == "__main__":
    unittest.main()
