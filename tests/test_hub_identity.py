#!/usr/bin/env python3
"""Clients obey only their own Hub, `up`/`down` touch only their own processes, and the state directory is private."""
from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched.kernel import agent as A
from x_sched.kernel import cluster
from x_sched.panel.auth import login_token, probe

KEY = b"this-cluster"
BODY = b'{"ok": true}'


@contextlib.contextmanager
def serve(respond, asked=None):
    """Serve `respond(request_signature) -> (status, body, reply_signature)` on a free port. `asked` collects the requests."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if asked is not None:
                asked.append(self.command)
            status, body, sig = respond(self.headers.get("X-XK-Sig", ""))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if sig:
                self.send_header("X-XK-Reply-Sig", sig)
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

    class Server(socketserver.ThreadingTCPServer):                           # HTTPServer would look up the host name each time
        allow_reuse_address = True                                           # or Linux keeps the port busy for a minute afterwards

    srv = Server(("127.0.0.1", 0), Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


class ReplySignatureTests(unittest.TestCase):
    def test_client_accepts_only_a_reply_signed_for_its_own_request(self):
        good = lambda sig: (200, BODY, A.sign_reply(KEY, sig, 200, BODY))  # noqa: E731
        with serve(good) as url:
            self.assertEqual(A.Client(url, "admin", KEY).call("GET", "/v1/snapshot"), {"ok": True})
            self.assertEqual(A.Client(url, "admin", KEY).call("POST", "/v1/poll", {"a": 1}, raw=True), BODY)
        bad = {
            "unsigned": lambda sig: (200, BODY, ""),
            "signed with another key": lambda sig: (200, BODY, A.sign_reply(b"another-cluster", sig, 200, BODY)),
            "body changed": lambda sig: (200, b'{"ok": false}', A.sign_reply(KEY, sig, 200, BODY)),
            "status changed": lambda sig: (201, BODY, A.sign_reply(KEY, sig, 200, BODY)),
            "recorded reply to another request": lambda sig: (200, BODY, A.sign_reply(KEY, "0" * 64, 200, BODY)),
            "not ASCII": lambda sig: (200, BODY, "\xe9" * 64),
        }
        for name, respond in bad.items():
            for raw in (False, True):
                with self.subTest(name, raw=raw), serve(respond) as url, self.assertRaises(A.UnverifiedHub):
                    A.Client(url, "admin", KEY).call("GET", "/v1/snapshot", raw=raw)
        with serve(lambda sig: (200, BODY, A.sign_reply(b"", sig, 200, BODY))) as url, self.assertRaises(A.UnverifiedHub):
            A.Client(url, "admin", b"").call("GET", "/v1/snapshot")            # an empty key proves nothing

    def test_a_hub_has_to_prove_itself_before_it_is_asked_to_do_anything(self):
        """A Hub up to 3.4.1 would start the job and only then send a reply without a signature."""
        asked, signed = [], lambda sig: (200, BODY, A.sign_reply(KEY, sig, 200, BODY))
        with mock.patch.object(A.Client, "proven", set()):
            with serve(lambda sig: (200, BODY, ""), asked) as url, self.assertRaises(A.UnverifiedHub):
                A.Client(url, "admin", KEY).call("POST", "/v1/submit", {"tasks": []})
            self.assertEqual(asked, ["GET"])
            asked.clear()
            with serve(signed, asked) as url:
                for _ in range(2):
                    A.Client(url, "admin", KEY).call("POST", "/v1/submit", {"tasks": []})
            self.assertEqual(asked, ["GET", "POST", "POST"], "once is enough")
            asked.clear()
            with serve(lambda sig: signed(sig) if len(asked) < 3 else (200, BODY, ""), asked) as url:
                client = A.Client(url, "admin", KEY)
                client.call("POST", "/v1/submit", {"tasks": []})
                for _ in range(2):                                             # something else has taken the port
                    self.assertRaises(A.UnverifiedHub, client.call, "POST", "/v1/submit", {"tasks": []})
            self.assertEqual(asked, ["GET", "POST", "POST", "GET"])

    def test_agent_obeys_no_command_and_installs_no_code_from_an_impostor(self):
        order = json.dumps({"cmds": [{"id": 7, "cmd": "run", "attempt": "a1"}], "agent_sha": "f" * 64,
                            "policy_overrides": {"mem_floor_gib": 0}}).encode()
        with tempfile.TemporaryDirectory() as td, serve(lambda sig: (200, order, "")) as url:
            root = Path(td)
            (root / "node.key").write_bytes(KEY)
            cfg = {"host": "gpu01", "root": str(root / "state"), "work": str(root), "hub": url, "key_file": str(root / "node.key")}
            (root / "agent.json").write_text(json.dumps(cfg))
            agent = A.Agent(str(root / "agent.json"))
            self.assertEqual(mode(root / "state"), 0o700)
            before, out = dict(getattr(agent, "policy_ov", {}) or {}), io.StringIO()
            with mock.patch.object(agent, "handle") as handle, mock.patch.object(agent, "self_update") as update, redirect_stdout(out):
                self.assertFalse(agent.sync(0))
                self.assertFalse(agent.sync(0))
            handle.assert_not_called()
            update.assert_not_called()
            self.assertEqual((set(agent.handled), dict(getattr(agent, "policy_ov", {}) or {})), (set(), before))
            self.assertEqual(out.getvalue().count("hub_unverified"), 1, "log once, not on every retry")

    def test_agent_picks_up_a_new_key_without_a_restart(self):
        new, reply = b"issued-later", b'{"cmds": []}'

        def hub(sig: str):
            ok = agent.client.key == new
            return (200, reply, A.sign_reply(new, sig, 200, reply)) if ok else (401, b'{"error": "authentication failed"}', "")

        with tempfile.TemporaryDirectory() as td, serve(hub) as url:
            root = Path(td)
            (root / "node.key").write_bytes(KEY)
            cfg = {"host": "gpu01", "root": str(root / "state"), "work": str(root), "hub": url, "key_file": str(root / "node.key")}
            (root / "agent.json").write_text(json.dumps(cfg))
            agent = A.Agent(str(root / "agent.json"))
            self.assertFalse(agent.sync(0))
            (root / "node.key").write_bytes(new + b"\n")
            self.assertFalse(agent.sync(0))
            self.assertTrue(agent.sync(0))


class HubProbeTests(unittest.TestCase):
    def test_probe_tells_down_busy_and_foreign_apart(self):
        with tempfile.TemporaryDirectory() as td:
            key = Path(td) / "admin.key"
            key.write_bytes(KEY)
            with serve(lambda sig: (200, BODY, A.sign_reply(KEY, sig, 200, BODY))) as url:
                self.assertEqual(cluster.probe_hub(url, key), ("ok", {"ok": True}))
            self.assertEqual(cluster.probe_hub(url, key), ("down", None))
            for status in (200, 401, 404, 500):
                with self.subTest(status=status), serve(lambda sig, s=status: (s, b"hello", "")) as url:
                    self.assertEqual(cluster.probe_hub(url, key), ("foreign", None))
            with socket.create_server(("127.0.0.1", 0)) as silent:             # accepts connections, never answers
                url = f"http://127.0.0.1:{silent.getsockname()[1]}"
                self.assertEqual(cluster.probe_hub(url, key, timeout=0.3), ("busy", None))


class ClusterLifecycleTests(unittest.TestCase):
    def setUp(self):
        saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(saved), cluster.reset_profile_cache()))
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()

    def config(self, state: Path) -> Path:
        with socket.create_server(("127.0.0.1", 0)) as s:
            port = s.getsockname()[1]
        doc = cluster.scaffold_cluster_doc(host="box", work=str(self.root / "work"), port=port, panel_port=0, state_dir=str(state))
        doc["nodes"]["box"]["gpu_source"] = "mock:"
        path = self.root / "cluster.json"
        path.write_text(json.dumps(doc))
        self.addCleanup(cluster.stop_cluster, path)
        return path

    def spawn(self, *argv: str) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", *argv], stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (proc.kill(), proc.wait(), proc.stdout.close()))
        return proc

    def test_up_replaces_its_own_old_hub_and_keeps_state_private(self):
        state = self.root / ".xkernel"
        path = self.config(state)
        port = json.loads(path.read_text())["hub"]["listen"].rsplit(":", 1)[1]
        state.mkdir(mode=0o755)
        (state / "pids").mkdir()
        old = self.spawn(
            "import http.server, sys\n"
            "class H(http.server.BaseHTTPRequestHandler):\n"
            "    def log_message(self, *a): pass\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.send_header('Content-Length', '2'); self.end_headers(); self.wfile.write(b'{}')\n"
            "s = http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), H); print('ready', flush=True); s.serve_forever()\n",
            port, str(state / "hub.json"))
        self.assertEqual(old.stdout.readline().strip(), "ready")
        (state / "pids" / "hub.pid").write_text(str(old.pid))

        up = cluster.deploy_cluster(path, start_panel=False)
        self.assertTrue(up["ok"], up)
        self.assertEqual((up["hub"]["status"], up["nodes_online"]), ("restarted", ["box"]))
        self.assertNotEqual(up["hub"]["pid"], old.pid)
        self.assertEqual(cluster.deploy_cluster(path, start_panel=False)["hub"], dict(up["hub"], status="already_running"))

        agent_command = cluster._process_command(up["agents"][0]["pid"])
        self.assertIn(str(state / "agent.py"), agent_command)
        self.assertNotIn(str(cluster.HERE), agent_command, "a local agent must not run, and rewrite, the installed package")
        self.assertEqual([mode(state / p) for p in (".", "keys", "logs", "pids", "agent-box")], [0o700] * 5)
        for name in ("cluster.json", "hub.json", "xctl.json", "hub.db", "agent-box.json"):
            self.assertEqual(mode(state / name), 0o600, name)

    def test_other_accounts_cannot_open_the_state_directory(self):
        os.environ["HOME"] = str(self.root / "home")
        real = self.root / "quota" / "xk"                 # ~/.xkernel is often a link to a larger disk
        real.mkdir(parents=True, mode=0o755)
        (self.root / "home").mkdir()
        (self.root / "home" / ".xkernel").symlink_to(real)
        project = self.root / "project"
        for state in (real, self.root / "own", project):
            if state != real:
                state.mkdir(mode=0o755)
            if state == project:
                (state / "train.py").touch()              # used for something else: closing it could lock out colleagues
            res = cluster.render_cluster(self.config(state))
            self.assertEqual([mode(state / d) for d in cluster._STATE_DIRS], [0o700] * len(cluster._STATE_DIRS))
            self.assertEqual((mode(state), len(res["warnings"])), (0o755, 1) if state == project else (0o700, 0), res["warnings"])
        self.assertIn(f"chmod 700 {project}", res["warnings"][0])

    def test_up_leaves_other_programs_alone(self):
        state = self.root / "custom"
        path = self.config(state)
        doc = json.loads(path.read_text())
        with serve(lambda sig: (200, BODY, "")) as url:
            doc["hub"]["listen"] = url.removeprefix("http://")
            path.write_text(json.dumps(doc))
            up = cluster.deploy_cluster(path, start_panel=False)
            self.assertFalse(up["ok"])
            self.assertIn("already used by another program", up["error"])
            self.assertFalse((state / "pids" / "hub.pid").exists())
            self.assertEqual(cluster.probe_hub(url, state / "keys" / "admin.key")[0], "foreign", "it must still be running")

    def test_up_prints_the_sign_in_link_only_for_its_own_panel(self):
        state = self.root / "custom"
        path = self.config(state)
        doc = json.loads(path.read_text())
        with serve(lambda sig: (200, b'{"proof": "x", "login": true}', "")) as url:
            port = int(url.rsplit(":", 1)[1])
            doc["hub"]["panel_port"] = port
            path.write_text(json.dumps(doc))
            up = cluster.deploy_cluster(path)
            self.assertEqual((up["ok"], up["panel"]["status"]), (True, "port_in_use"))
            token = login_token((state / "keys" / "panel.key").read_bytes().strip())
            self.assertNotIn(token, json.dumps(up), "the program on that port must not get the token")

        def panel(want: str) -> dict:
            info = cluster.deploy_cluster(path)["panel"]
            self.assertEqual(info["status"], want, info)
            self.assertEqual(probe(port, token, doc["hub"].get("panel_login", True)), "ok", "the link must work when it is printed")
            return info

        first = panel("started")
        self.assertEqual(first["url"], f"http://127.0.0.1:{port}/?token={token}")
        self.assertEqual(panel("already_running")["pid"], first["pid"])
        doc["hub"]["panel_login"] = False
        path.write_text(json.dumps(doc))
        self.assertEqual(panel("restarted")["url"], f"http://127.0.0.1:{port}/")

    def test_down_never_signals_a_reused_pid(self):
        state = self.root / "custom"
        path = self.config(state)
        cluster.render_cluster(path)
        other = self.spawn("import time; time.sleep(30)")
        for name in ("hub", "agent-box", "guard", "tunnel-gpu01"):
            (state / "pids" / f"{name}.pid").write_text(str(other.pid))
        (state / "tunnels.json").write_text(json.dumps({"gpu01": other.pid}))
        doc = json.loads(path.read_text())
        doc["nodes"]["gpu01"] = {"ssh": "gpu01", "work": "~/work"}
        path.write_text(json.dumps(doc))
        self.assertEqual(cluster.manage_tunnels(path, action="check")[0]["status"], "down")
        self.assertEqual(cluster.stop_cluster(path)["stopped"], [])
        self.assertTrue(cluster.remove_node_from_cluster("gpu01", config_path=path)["ok"])
        self.assertIsNone(other.poll())
        self.assertFalse((state / "pids" / "hub.pid").exists())


if __name__ == "__main__":
    unittest.main()
