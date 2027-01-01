"""Rules for nodes that have gone silent: who is tried, how often, and what the user is told. test_remote_node.py runs the real thing."""
from __future__ import annotations

import base64
import io
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from unittest import mock

from support.home import new_folder
from support.hubs import new_hub

from x_sched import cli
from x_sched.cluster import cluster_json, connections, daemons, deploy, hardware, reconnect, remote_agent, render, silent_nodes
from x_sched.kernel import hub_http
from x_sched.kernel.schema import Attempt, Req


class TempCase(unittest.TestCase):
    def setUp(self):
        td = new_folder(self)
        self.state = Path(td).resolve() / "state"
        for d in ("pids", "logs"):
            (self.state / d).mkdir(parents=True)

    def ssh(self, script: str) -> str:
        """A fake `ssh`. It writes its last argument, the command for the other machine, to a file."""
        path = self.state / "ssh"
        path.write_text(f"#!/bin/bash\nprintf '%s\\n' \"${{@: -1}}\" > {self.state}/asked\n{script}\n")
        path.chmod(0o755)
        return str(path)


class AttemptTests(TempCase):
    LINK = dict(nodes_pending=[], pending_why={}, agents=[])

    def setUp(self):
        super().setUp()
        self.doc = dict(nodes={"box": {}, **{h: dict(ssh=f"me@{h}") for h in "abcdefghi"}, "a2": dict(ssh="me@a")})
        for name, content in (("cluster", self.doc), ("xctl", dict(hub="http://127.0.0.1:1"))):
            (self.state / f"{name}.json").write_text(json.dumps(content))

    def test_login(self):
        for script, said in (("echo Warning >&2; echo 'me@a: Permission denied (publickey).' >&2; exit 255", "me@a: Permission denied (publickey)."),
                             ("exit 255", "SSH ended without a reason"),
                             ("echo 'true: command not found' >&2; exit 127", "")):           # it is in: what comes next says more
            self.assertEqual(silent_nodes.login("a", self.ssh(script)), said)
        self.assertEqual(silent_nodes.login_result("SSH ended without a reason"), "refused", "maybe by a jump host, and that may lock the user out")
        self.assertIn("No such file", silent_nodes.login("a", "/nowhere/ssh"))

    def run_for(self, nodes: list[str], hosts: dict | None, link: dict) -> tuple[dict, list]:
        tried, hub = [], ("ok", dict(hosts=hosts)) if hosts is not None else ("down", None)
        with mock.patch.object(daemons, "probe_hub", return_value=hub), \
                mock.patch.object(deploy, "connect", side_effect=lambda *a, **kw: tried.append((a[4], kw["silent"])) or dict(self.LINK, logins=dict.fromkeys(a[4], "ok")) | link):
            return reconnect.reconnect(self.state, nodes), tried

    def test_only_silent_nodes_are_tried(self):
        now = time.time()
        hosts = dict(a=dict(last=now - 90, stale=True), b=dict(last=now, stale=False))
        nodes = ["a", "b", "c", "box", "removed"]                         # c has never reported, box is this machine
        self.assertEqual(self.run_for(nodes, hosts, {}), (dict(a="", c=""), [(["a", "c"], frozenset("ac"))]))
        self.assertEqual(self.run_for(nodes, None, {}), ({}, []), "x-sched down was faster")
        self.assertEqual(self.run_for(["b"], hosts, {}), ({}, []))

    def test_what_went_wrong(self):
        ok, no = (lambda h: dict(host=h, ok=True)), (lambda h, why: dict(host=h, ok=False, error=why))
        found = self.run_for(list("abcde"), {}, dict(
            nodes_pending=["b", "c"], pending_why=dict(c="the SSH tunnel is down: no route"), logins=dict.fromkeys("bcde", "ok") | dict(a="refused"),
            agents=[no("a", "Permission denied (publickey)."), ok("b"), ok("c"), no("d", "PermissionError: [Errno 13] Permission denied: '/data'"), ok("e")]))[0]
        self.assertEqual(found, dict(a="Permission denied (publickey).", b="its agent was started, but the Hub has not heard from it yet",
                                     c="the SSH tunnel is down: no route", d="PermissionError: [Errno 13] Permission denied: '/data'", e=""))
        known = silent_nodes.offline_nodes(self.state)
        self.assertEqual({h: (v["why"] + "." * (h == "a"), v["denied"], v["ssh"]) for h, v in known.items()},
                         {h: (why, int(h == "a"), f"me@{h}") for h, why in found.items() if why}, "d let us in")

    def test_refused_logins_are_counted_for_each_server(self):
        def after(login: str, *nodes: str) -> int:
            why = dict(ok="", failed="No route to host", refused="Permission denied (publickey).")[login]
            self.run_for([*nodes], {}, dict(agents=[dict(host=h, ok=not why, error=why) for h in nodes], logins=dict.fromkeys(nodes, login)))
            return silent_nodes.refused_logins(silent_nodes.offline_nodes(self.state), "me@a")
        self.assertEqual([after("refused", "a", "a2"), after("refused", "a", "a2")], [1, 2])
        self.assertEqual(after("failed", "a", "a2"), 2, "this says nothing about the login")
        self.assertEqual(after("ok", "a"), 0)
        self.assertEqual(list(silent_nodes.offline_nodes(self.state)), ["a2"], "it would be let in now, but nobody has tried")
        self.assertEqual(after("refused", "a"), 1)
        self.run_for(["a"], {}, dict(agents=[dict(host="a", ok=False, error="disk full")]))
        self.assertEqual({h: v["denied"] for h, v in silent_nodes.offline_nodes(self.state).items()}, dict(a=0, a2=0), "it let us in")
        self.assertEqual([after("refused", "a"), after("refused", "a2"), after("refused", "a")], [1, 2, 3])
        self.assertEqual(self.run_for(["a", "a2"], {}, {}), ({}, []), "until the user runs `x-sched up`")
        later = time.time() + 1
        self.assertEqual(self.run_for(["a", "a2"], dict(a=dict(last=later, stale=True)), {})[0], dict(a="", a2=""), "somebody has connected it since")
        self.assertEqual(silent_nodes.offline_nodes(self.state), {})

    def test_a_server_gets_another_name(self):
        """What was noted for nodes that are not in `cluster.json` any more says nothing about the others."""
        silent_nodes.note_offline(self.state, self.doc, dict.fromkeys("ab", "Permission denied (publickey)."), dict(a=3, b=2))
        silent_nodes.note_offline(self.state, dict(nodes=dict(b=dict(ssh="me@b"), new=dict(ssh="me@a"))), dict(new=""), {})
        self.assertEqual({h: v["denied"] for h, v in silent_nodes.offline_nodes(self.state).items()}, dict(b=2))
        silent_nodes.note_offline(self.state, {}, {}, {})
        self.assertEqual(silent_nodes.offline_nodes(self.state), {})

    def test_one_login_for_each_server(self):
        """Nobody starts a tunnel or an agent before the login works. If the Hub hears from a node and its tunnel is there, it needs no extra login:
        c, g, which works, although nobody can log in to it at the moment, h, where the agent cannot be replaced, and i, which has a new one.
        k and k2 work, too. They are on one server, which should see one login."""
        no, now = "Permission denied (publickey).", time.time()
        said, asked, begun = {"me@a": no, "me@b": "No route to host", "me@f": no, "me@k": no}, [], []
        hosts = {h: dict(stale=h == "d", last=now - 5) for h in [*"cdfghik", "k2"]}
        doc = dict(nodes=dict(self.doc["nodes"], k=dict(ssh="me@k"), k2=dict(ssh="me@k")))
        tunnels = lambda doc, action, only, **kw: begun.append((action, list(only))) or [dict(node=h, status="down" if h == "f" else "up") for h in only]
        res = dict(c=dict(ok=True, status="already_running"), g=dict(ok=False, error=no, login="refused"), h=dict(ok=False, error="disk full", login="ok"))
        boot = lambda host, **kw: dict(host=host, **res.get(host, dict(ok=True, status="started")))
        with mock.patch.object(silent_nodes, "login", side_effect=lambda ssh, ssh_bin: asked.append(ssh) or said.get(ssh, "")), \
                mock.patch.object(connections, "manage_tunnels", side_effect=tunnels), mock.patch.object(remote_agent, "bootstrap_remote_agent", side_effect=boot), \
                mock.patch.object(daemons, "probe_hub", return_value=("ok", dict(hosts=hosts))):
            link = deploy.connect(doc, [], self.state, "http://127.0.0.1:1", ["a", "a2", *"bcdefghik", "k2"], wait_s=0)
        self.assertEqual(sorted(asked), ["me@a", "me@b", "me@d", "me@e", "me@f", "me@k"])
        self.assertEqual(begun[:3], [("check", ["a", "a2", *"bcdefghik", "k2"]), ("ensure", list("cdeghi")), ("check", ["d", "e", "i"])])
        self.assertEqual([(a["host"], a.get("error")) for a in link["agents"]],
                         [("a", no), ("a2", no), ("b", said["me@b"]), ("c", None), ("d", None), ("e", None), ("f", no), ("g", no), ("h", "disk full"), ("i", None), ("k", no), ("k2", no)])
        self.assertEqual(link["logins"], {**dict.fromkeys(["a", "a2", "f", "g", "k", "k2"], "refused"), "b": "failed", **dict.fromkeys("cdehi", "ok")})
        self.assertEqual((link["nodes_online"], link["nodes_pending"]), (["c", "g", "h", "k", "k2"], ["d", "e", "i"]))


class SshTests(TempCase):
    def test_a_pid_that_belongs_to_another_ssh_now(self):
        """After a reboot, for example."""
        (self.state / "pids" / "tunnel-a.pid").unlink(missing_ok=True)
        for argv, ours in ((["ssh", "-N", "-L", "9000:127.0.0.1:9000", "server"], False),
                           (["ssh", "-N", "-o", "ServerAliveCountMax=3", "-R", "18800:127.0.0.1:18800", "server"], True)):        # as 3.4.1 started it
            p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", *argv])
            self.addCleanup(lambda p=p: (p.kill(), p.wait()))
            (self.state / "pids" / "tunnel-a.pid").write_text(f"{p.pid}\n")
            time.sleep(0.2)
            doc = dict(state_dir=str(self.state), nodes=dict(a=dict(ssh="server")))
            self.assertEqual(connections.manage_tunnels(doc, "check", ssh_bin="/nowhere/ssh")[0]["status"], "up" if ours else "down")
            connections.manage_tunnels(doc, "stop", ssh_bin="/nowhere/ssh")
            time.sleep(0.3)
            self.assertEqual(p.poll() is None, not ours, argv)

    def test_which_connection(self):
        """First one of our own. If the server turns it away, the one that the user's terminals share, if there is one."""
        calls = self.state / "calls"
        def run(own: str, is_shared: bool, code: int = 255) -> tuple[int, str, list[str]]:
            calls.write_text("")
            self.addCleanup(connections.USE_SHARED.clear)
            ssh = self.state / "ssh"
            ssh.write_text(f"""#!/bin/bash
case "$*" in
  "-G host") echo "user me"; {"echo 'controlpath /a b/c'" if is_shared else ":"};;
  "-F /dev/null -S /a b/c -O check host") echo check >> {calls};;
  *ControlPath=none*) echo own >> {calls}; echo {own!r} >&2; exit {code};;
  *) echo shared >> {calls}; cat;;
esac
""")
            ssh.chmod(0o755)
            r = connections.ssh(str(ssh), "host", "true", timeout=20, stdin="hello")
            return r.returncode, r.stdout, calls.read_text().split()
        self.assertEqual(run("No route to host", True), (255, "", ["own"]))
        self.assertEqual(run("rm: /data: Permission denied", True, code=1), (1, "", ["own"]), "it let us in")
        self.assertEqual(run("Permission denied (publickey).", False), (255, "", ["own"]))
        self.assertEqual(run("Permission denied (publickey).", True), (0, "hello", ["own", "check", "shared"]))
        self.assertEqual(run("Permission denied (publickey).", True), (0, "hello", ["shared"]), "not again")

    def test_a_forwarding_that_the_shared_connection_did_not_accept(self):
        doc = dict(state_dir=str(self.state), hub=dict(listen="127.0.0.1:1"), nodes=dict(a=dict(ssh="me@a")))
        self.addCleanup(connections.USE_SHARED.clear)
        connections.USE_SHARED.add("me@a")
        with mock.patch.object(connections, "ask_shared", side_effect=lambda ssh, what, *args: "no answer" if what == "forward" else ""):
            self.assertEqual([connections.manage_tunnels(doc, what)[0]["status"] for what in ("ensure", "check", "ensure")], ["failed", "down", "failed"])
        self.assertEqual(connections.tunnel_error(self.state, "a"), "no answer")

    def test_login_shells(self):
        """csh does not accept line breaks in quotes."""
        script = "import sys\nprint(sys.argv[1:], sys.stdin.read())\n"
        for shell in filter(None, map(shutil.which, ("sh", "bash", "zsh", "csh", "tcsh", "fish"))):
            r = subprocess.run([shell, "-c", connections.python_command(sys.executable, script, "a b", "~/x", "$HOME", "it's")], input="hello", capture_output=True, text=True, timeout=20)
            self.assertEqual(r.stdout, "['a b', '~/x', '$HOME', \"it's\"] hello\n", (shell, r.stderr))


class PortTests(TempCase):
    def test_looking_for_a_port(self):
        look = lambda mine, start: tuple(map(int, subprocess.run([sys.executable, "-c", connections._PORT_PY, str(mine), str(start)],
                                                                 capture_output=True, text=True, timeout=20).stdout.split()))
        with socket.create_server(("127.0.0.1", 0)) as s:
            port = s.getsockname()[1]
            taken, free = look(port, port)
            self.assertEqual((taken, free > port), (1, True))
            self.assertGreater(hardware.probe_host_hardware(port=port)["free_port"], port)
        self.assertEqual(look(port, port), (0, port))
        with socket.socket() as s:                                        # taken, although nobody answers there: for a connection to elsewhere
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            self.assertEqual(look(port, port)[0], 1)
            self.assertGreater(hardware.probe_host_hardware(port=port)["free_port"], port)

    def test_moving_a_tunnel(self):
        doc = dict(hub=dict(listen="127.0.0.1:18800"), nodes=dict(a=dict(ssh="me@a", tunnel_port=20000)))
        mine, copy, agent = self.state / "mine.json", self.state / "cluster.json", self.state / "agent-a.json"
        mine.write_text(json.dumps(dict(doc, comment="added since then")))
        mine.chmod(0o640)
        copy.write_text(json.dumps(doc))
        agent.write_text(json.dumps(dict(host="a", hub="http://127.0.0.1:20000")))
        start = lambda: int((self.state / "asked").read_text().split()[-1])
        move = lambda ssh, tries=0: connections.move_tunnel(doc, [mine, copy], self.state, "a", ssh, tries)

        self.assertEqual(move(self.ssh("echo 0 20001")), "free")
        self.assertEqual(move(self.ssh("echo 'ssh: no route' >&2; exit 255")), "ssh: no route")
        self.assertEqual(doc["nodes"]["a"]["tunnel_port"], 20000)
        self.assertEqual(move(self.ssh("echo 'Welcome to a'; echo 1 18803")), "moved")
        self.assertEqual(start(), 18800)
        now = json.loads(mine.read_text())
        self.assertEqual((now["nodes"]["a"]["tunnel_port"], now["comment"], mine.stat().st_mode & 0o777), (18803, "added since then", 0o640))
        self.assertEqual(json.loads(copy.read_text())["nodes"]["a"]["tunnel_port"], 18803)
        self.assertEqual(json.loads(agent.read_text()), dict(host="a", hub="http://127.0.0.1:18803"))
        self.assertEqual(move(self.ssh("echo 1 18850"), tries=1), "moved")
        self.assertTrue(18803 < start() < 18903, "others may look for a port from the same place at the same moment")
        doc["nodes"]["a"]["hub_url"] = "http://hub.example:18800"            # the user has chosen another way to the Hub
        agent.write_text(json.dumps(dict(host="a", hub="http://hub.example:18800")))
        self.assertEqual(move(self.ssh("echo 1 18860")), "moved")
        self.assertEqual(json.loads(agent.read_text())["hub"], "http://hub.example:18800")

    def test_connecting_several_nodes(self):
        """a works. The port of b is taken twice. That of c was taken a moment ago. d may not forward ports. The login to e fails later on."""
        doc = dict(nodes={h: dict(ssh=h, tunnel_port=100) for h in "abcde"})
        up, started, moves = {"a"}, [], []
        def tunnels(doc, action, only, **kw):
            if action == "ensure":
                started.append(list(only))
                up.update(h for h in only if h == "b" and doc["nodes"]["b"]["tunnel_port"] == 102 or h == "c" and len(started) > 1)
            return [dict(node=h, status="up" if h in up else "down", at=0) for h in only]
        def move(doc, files, state, h, ssh_bin, tries):
            moves.append((h, tries))
            if h == "b":
                doc["nodes"][h]["tunnel_port"] += 1
            return dict(b="moved", c="free", d="free", e="Permission denied")[h]
        with mock.patch.object(connections, "manage_tunnels", side_effect=tunnels), mock.patch.object(connections, "move_tunnel", side_effect=move), \
                mock.patch.object(silent_nodes, "login", return_value=""), \
                mock.patch.object(remote_agent, "bootstrap_remote_agent", side_effect=lambda host, **kw: dict(host=host, ok=True, status="started")), \
                mock.patch.object(connections, "tunnel_error", return_value="Error: remote port forwarding failed for listen port 1"), \
                mock.patch.object(daemons, "probe_hub", side_effect=lambda *a, **kw: ("ok", dict(hosts={h: dict(stale=False, last=time.time() + 9) for h in up}))):
            res = deploy.connect(doc, [], self.state, "http://127.0.0.1:1", list("abcde"), wait_s=5)
        self.assertEqual(res["nodes_online"], ["a", "b", "c"])
        self.assertEqual(res["pending_why"], dict(d="its SSH server does not let x-sched forward a port. Ask for AllowTcpForwarding in its sshd_config, "
                                                    "and if PermitListen is set there, for 127.0.0.1:100",
                                                  e="Permission denied"))
        self.assertEqual(res["moved"], ["b: port 100 is in use there, so its tunnel now uses port 102"])
        self.assertEqual([tries for h, tries in moves if h == "b"], [0, 1])
        self.assertEqual(started, [list("abcde"), list("bcd"), list("b")], "what works is left alone")

    def test_agents_are_restarted_if_their_settings_have_changed(self):
        """But not if only the port of the Hub has, and items of an array are running: they would start again. Such an agent finds the Hub by itself."""
        root, pids = self.state.parent / ".xkernel", []
        home = root / "agent-a"
        (home / "running").mkdir(parents=True)
        settings = dict(host="a", root=str(home), hub="http://127.0.0.1:1")
        def boot(key: str = "k", **changes) -> str:
            settings.update(changes)
            doc = dict(host="a", state_dir=str(root), work=str(self.state), key_text=key, agent_cfg_text=json.dumps(settings),
                       agent_b64=base64.b64encode(b"import time; time.sleep(60)").decode())
            r = subprocess.run([sys.executable, "-c", remote_agent._REMOTE_BOOTSTRAP_PY], input=json.dumps(doc), capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            pids.append(int((root / "pids" / "agent-a.pid").read_text()))
            return json.loads(r.stdout)["status"]
        self.addCleanup(lambda: [os.kill(p, signal.SIGKILL) for p in set(pids) if daemons.pid_alive(p)])
        def agent(array: bool = True, lock: bool = True) -> None:
            (home / "agent.lock").write_text(f"{pids[-1]}\n" if lock else "")       # an agent of an earlier version writes nothing there
            (home / "running" / "j.json").write_text(json.dumps(dict(attempt="j~1", array=array)))

        self.assertEqual(boot(), "started")
        agent()
        self.assertEqual(boot(hub="http://127.0.0.1:2"), "already_running")
        self.assertIn('"hub": "http://127.0.0.1:2"', (root / "agent-a.json").read_text())
        for before, change in ((dict(lock=False), dict(hub="http://127.0.0.1:3")), (dict(array=False), dict(hub="http://127.0.0.1:4")),
                               ({}, dict(hub="http://127.0.0.1:5", cpu=9)), ({}, dict(key="new"))):
            agent(**before)
            old = pids[-1]
            self.assertEqual((boot(**change), pids[-1] != old), ("restarted", True), (before, change))

    def test_an_agent_that_does_not_start(self):
        for name in ("a.key", "a.json"):
            (self.state / name).write_text("{}")
        for said, code, error, login in (("PermissionError: [Errno 13] Permission denied: '/data'", 1, "", "ok"), ("me@a: Permission denied (publickey).", 255, "", "refused"),
                                         ("ssh: connect to host a port 22: Connection refused", 255, "", "failed"),
                                         ("", 255, "SSH ended without a reason", "refused"), ("", 1, "exit code 1", "ok")):
            ssh = self.ssh(f"cat > /dev/null; printf '%s\\n' {shlex.join(['line 1', said] if said else [''])} >&2; exit {code}")
            res = remote_agent.bootstrap_remote_agent("a", "me@a", "~/.xkernel", "~/workspace", self.state / "a.key", self.state / "a.json", ssh_bin=ssh)
            self.assertEqual((res["ok"], res["error"], res["login"]), (False, error or said, login))


SSHD = shutil.which("sshd", path="/usr/sbin:/usr/local/sbin:/usr/bin")


@unittest.skipUnless(SSHD and shutil.which("ssh") and shutil.which("ssh-keygen") and os.getuid(), "needs OpenSSH and a normal user")
class OpenSshTests(TempCase):
    """With a server on this machine that lets in nobody but this test. The other tests only pretend to use SSH."""

    def setUp(self):
        super().setUp()
        self.addCleanup(connections.USE_SHARED.clear)
        for name in ("host", "me"):
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(self.state / name)], check=True, timeout=20)
        with socket.create_server(("127.0.0.1", 0)) as s:
            port = s.getsockname()[1]
        (self.state / "sshd_config").write_text(f"Port {port}\nListenAddress 127.0.0.1\nHostKey {self.state}/host\nAuthorizedKeysFile {self.state}/me.pub\n"
                                                "PidFile none\nStrictModes no\nUsePAM no\nPasswordAuthentication no\n")
        with open(self.state / "logs" / "sshd.log", "w") as log:
            server = subprocess.Popen([SSHD, "-D", "-e", "-f", str(self.state / "sshd_config")], stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.addCleanup(lambda: (server.kill(), server.wait()))
        self.config, self.bin, self.more = self.state / "ssh_config", self.state / "ssh", self.state / "more"
        self.config.write_text(f"Host server\nHostName 127.0.0.1\nPort {port}\nIdentityFile {self.state}/me\nIdentitiesOnly yes\nIdentityAgent none\n"
                               "StrictHostKeyChecking no\nUserKnownHostsFile /dev/null\nLogLevel QUIET\n")
        # If the file `more` is there, the server wants more than a key: only the connection that is already open can be used.
        self.bin.write_text(f"#!/bin/sh\nif [ -e {self.more} ]; then case \"$*\" in *ControlPath=none*) echo 'me@server: Permission denied (keyboard-interactive).' >&2; exit 255;; esac; fi\n"
                            f"exec {shutil.which('ssh')} -F {self.config} \"$@\"\n")
        self.bin.chmod(0o755)
        self.wait(lambda: not silent_nodes.login("server", str(self.bin)))
        self.hub, other = socket.create_server(("127.0.0.1", 0)), socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.hub.close)
        self.addCleanup(other.close)
        self.other, self.port = other, other.getsockname()[1]
        self.doc = dict(state_dir=str(self.state), hub=dict(listen=f"127.0.0.1:{self.hub.getsockname()[1]}"), nodes=dict(a=dict(ssh="server", tunnel_port=self.port)))
        self.addCleanup(self.tunnel, "stop")

    def wait(self, what, limit: float = 20.0):
        end = time.time() + limit
        while not (res := what()):
            self.assertLess(time.time(), end, (self.state / "logs" / "sshd.log").read_text()[-2000:])
            time.sleep(0.05)
        return res

    def tunnel(self, action: str, **kw) -> str:
        return connections.manage_tunnels(self.doc, action, ssh_bin=str(self.bin), **kw)[0]["status"]

    def connect(self):
        with suppress(OSError):
            return socket.create_connection(("127.0.0.1", self.port), 10)

    def wait_until_closed(self) -> None:
        """The server closes the port a moment after the tunnel has ended."""
        def refused():
            if near := self.connect():
                near.close()
            return not near
        self.wait(refused)

    def check_that_it_works(self) -> None:
        with self.wait(self.connect) as near:
            near.sendall(b"hello")
            self.hub.settimeout(20)
            heard = b""
            while not heard:                                              # earlier connections, which are closed already, come first
                with self.hub.accept()[0] as far:
                    heard = far.recv(5)
        self.assertEqual(heard, b"hello")
        self.assertEqual((self.tunnel("check"), self.tunnel("ensure")), ("up", "already_up"))

    def test_a_key_that_the_server_does_not_know(self):
        (self.state / "me.pub").rename(self.state / "gone.pub")
        why = silent_nodes.login("server", str(self.bin))
        self.assertIn("Permission denied (publickey", why)
        self.assertEqual(silent_nodes.login_result(why), "refused")

    def test_a_port_that_another_program_has(self):
        """By default OpenSSH listens on IPv4 and on IPv6 and is content if it gets one of them. The agent on the server uses IPv4."""
        self.tunnel("ensure")
        self.wait(lambda: self.tunnel("check") == "down")
        self.assertIn("forwarding failed", connections.tunnel_error(self.state, "a"))
        self.other.close()
        self.tunnel("ensure")
        self.check_that_it_works()

    def test_ports_that_the_user_forwards(self):
        """For a notebook, say. One of their terminals has the local port. The tunnel works without it, and short commands leave such ports alone."""
        taken, other = (socket.create_server(("127.0.0.1", 0)) for _ in range(2))
        self.addCleanup(taken.close)
        self.addCleanup(other.close)
        mine, theirs = taken.getsockname()[1], other.getsockname()[1]
        self.config.write_text(self.config.read_text() + f"LocalForward {mine} 127.0.0.1:1\nRemoteForward 127.0.0.1:{theirs} 127.0.0.1:1\nExitOnForwardFailure yes\nRequestTTY force\n")
        r = connections.ssh(str(self.bin), "server", "cat", timeout=20, stdin="hello")
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "hello", ""))
        self.tunnel("ensure")
        self.wait(lambda: self.tunnel("check") == "down")                 # its own port is taken as well
        self.assertIn("forwarding failed", connections.tunnel_error(self.state, "a"))
        self.other.close()
        self.tunnel("ensure")
        self.check_that_it_works()
        self.assertIn(f"listen port {theirs}", (self.state / "logs" / "tunnel-a.log").read_text())

    def test_a_node_moves_to_another_server(self):
        self.other.close()
        self.tunnel("ensure")
        self.check_that_it_works()
        pid = int((self.state / "pids" / "tunnel-a.pid").read_text())
        self.config.write_text(self.config.read_text().replace("Host server", "Host server serv"))
        self.doc["nodes"]["a"]["ssh"] = "serv"
        self.assertEqual((self.tunnel("check"), self.tunnel("ensure")), ("down", "started"))
        self.assertFalse(daemons.pid_alive(pid))
        self.check_that_it_works()

    def share(self) -> int:
        """The user has logged in to the server. All their terminals use this connection. Return its PID."""
        folder = tempfile.TemporaryDirectory(dir="/tmp")                  # the path of a socket must not be long
        self.addCleanup(folder.cleanup)
        with socket.create_server(("127.0.0.1", 0)) as s:
            self.notebook = s.getsockname()[1]
        self.config.write_text(self.config.read_text() + f"ControlMaster auto\nControlPath {folder.name}/%C\nControlPersist 60\nLocalForward {self.notebook} 127.0.0.1:1\n")
        ssh = lambda *args: subprocess.run([str(self.bin), *args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        self.addCleanup(ssh, "-O", "exit", "server")
        self.assertEqual(ssh("server", "true").returncode, 0)
        return int(ssh("-O", "check", "server").stderr.split("pid=")[1].split(")")[0])

    def test_a_connection_that_terminals_share(self):
        """x-sched does not use it: it ends with the terminals, and after a laptop has slept it does not answer."""
        pid = self.share()
        os.kill(pid, signal.SIGSTOP)
        try:
            at = time.time()
            self.assertEqual(silent_nodes.login("server", str(self.bin)), "")
            self.assertLess(time.time() - at, 7)
        finally:
            os.kill(pid, signal.SIGCONT)
        self.other.close()
        self.assertEqual(self.tunnel("ensure"), "started")
        self.check_that_it_works()
        os.kill(pid, signal.SIGKILL)
        self.check_that_it_works()

    def test_a_server_that_wants_more_than_a_key(self):
        """Here, the connection that the user has opened is the only way in."""
        self.more.touch()
        self.assertEqual(silent_nodes.login("server", str(self.bin)), "me@server: Permission denied (keyboard-interactive).")
        self.more.unlink()
        self.share()
        self.more.touch()
        self.assertEqual(silent_nodes.login("server", str(self.bin)), "")
        self.assertEqual((self.tunnel("ensure"), self.tunnel("check")), ("failed", "down"))
        self.assertIn("forwarding failed", connections.tunnel_error(self.state, "a"))
        self.other.close()
        self.assertEqual(self.tunnel("ensure"), "shared")
        self.check_that_it_works()
        connections.USE_SHARED.clear()                                       # the next `x-sched up`
        self.assertEqual((self.tunnel("check"), list(connections.USE_SHARED)), ("up", ["server"]), "no login that is going to be refused")
        self.assertEqual(self.tunnel("ensure", silent=frozenset("a")), "shared")
        self.check_that_it_works()
        self.tunnel("stop")
        self.wait_until_closed()
        self.assertEqual((self.tunnel("check"), self.tunnel("ensure")), ("down", "shared"))
        with socket.create_server(("127.0.0.1", 0)) as s:
            self.port = s.getsockname()[1]
        self.doc["nodes"]["a"]["tunnel_port"] = self.port
        self.assertEqual((self.tunnel("check"), self.tunnel("ensure")), ("down", "shared"))
        self.check_that_it_works()
        path = self.state / "cluster.json"
        path.write_text(json.dumps(dict(self.doc, hub=dict(self.doc["hub"], host="box"), nodes=dict(box={}, **self.doc["nodes"]))))
        with mock.patch.object(cluster_json, "reset_profile_cache"):
            deploy.remove_node_from_cluster("a", config_path=path, ssh_bin=str(self.bin), deploy=False)
        self.wait_until_closed()
        socket.create_connection(("127.0.0.1", self.notebook), 5).close()          # what the user forwards goes on
        self.assertEqual(self.tunnel("ensure"), "shared")
        subprocess.run([str(self.bin), "-O", "exit", "server"], capture_output=True, timeout=20)
        self.assertEqual(self.tunnel("check"), "down")


class LockTests(TempCase):
    def test_one_at_a_time(self):
        path = self.state / "cluster.json"
        path.write_text(json.dumps(dict(state_dir=str(self.state), hub=dict(listen="127.0.0.1:1"), nodes={})))
        # After a reboot, the PID of the last reconnect may belong to something else that has to do with this cluster.
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", str(self.state)])
        self.addCleanup(lambda: (other.kill(), other.wait()))
        (self.state / "pids" / "reconnect.pid").write_text(f"{other.pid}\n")
        with ThreadPoolExecutor(2) as pool, mock.patch.object(deploy, "_deploy", side_effect=lambda doc, *a: doc), \
                mock.patch.object(connections, "manage_tunnels", return_value=[]):
            with daemons.only_one(self.state):
                at = time.time()
                with self.assertRaises(TimeoutError), daemons.only_one(self.state, wait_s=0.3):
                    pass
                self.assertLess(time.time() - at, 5)
                self.assertIsNone(other.poll())
                (self.state / "pids" / "reconnect.pid").unlink()          # the Hub has begun this moment
                up, down = pool.submit(deploy.deploy_cluster, path), pool.submit(deploy.stop_cluster, path)
                time.sleep(0.5)
                self.assertFalse(up.done() or down.done())
                path.write_text(path.read_text().replace('"nodes": {}', '"nodes": {"new": {}}'))
            self.assertEqual((list(up.result(20)["nodes"]), down.result(20)["ok"]), (["new"], True))

    def test_another_one_takes_too_long(self):
        path = self.state / "cluster.json"
        path.write_text(json.dumps(dict(state_dir=str(self.state), hub=dict(listen="127.0.0.1:1"), nodes=dict(a=dict(ssh="me@a")))))
        with mock.patch.object(daemons, "only_one", side_effect=lambda *a, real=daemons.only_one: real(*a, wait_s=0.3)), daemons.only_one(self.state):
            for argv in (["up", str(path)], ["down", str(path)], ["node", "rm", "a", "--config", str(path)]):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as err:
                    self.assertEqual(cli.main(argv), 1)
                self.assertRegex(err.getvalue(), "^Waiting for another `x-sched up` to finish\n[^\n]*: another `x-sched up` is still running. Try again when it has finished\n$")
        self.assertEqual(list(json.loads(path.read_text())["nodes"]), ["a"])
        self.assertEqual(deploy.stop_cluster(dict(state_dir=str(self.state / "new"), nodes={}))["ok"], True, "it has never been started")


class WordsTests(TempCase):
    """What the commands say."""

    def test_up(self):
        res = dict(ok=False, cluster_config=str(self.state / "cluster.json"), nodes_online=["box"], nodes_pending=["a", "b"], offline=dict(a="no route. x-sched keeps trying to connect"))
        with mock.patch.object(deploy, "deploy_cluster", return_value=res), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["up", str(self.state / "cluster.json")]), 1)
        self.assertIn("  Online:    box\n  Pending:   b (started, but not heard from yet; look again with `x-sched status`)\n"
                      "  Offline:   a: no route. x-sched keeps trying to connect\n", out.getvalue())

    def test_a_file_that_has_changed_since(self):
        """Another `up` may take a while, and it may change a port."""
        path = self.state / "cluster.json"
        path.write_text(json.dumps(dict(state_dir=str(self.state), hub=dict(host="box", listen="127.0.0.1:1"), nodes=dict(box={}, a={}, b={}))))
        with ThreadPoolExecutor(1) as pool, mock.patch.object(cluster_json, "reset_profile_cache"):
            with daemons.only_one(self.state):
                removed = pool.submit(deploy.remove_node_from_cluster, "a", config_path=path)
                time.sleep(0.3)
                path.write_text(path.read_text().replace('"b": {}', '"b": {"tunnel_port": 5}'))
            self.assertTrue(removed.result(20)["ok"])
        self.assertEqual(json.loads(path.read_text())["nodes"], dict(box={}, b=dict(tunnel_port=5)))

    def test_a_removed_node_with_many_jobs(self):
        path = self.state / "cluster.json"
        path.write_text(json.dumps(dict(state_dir=str(self.state), hub=dict(host="box", listen="127.0.0.1:1"), nodes=dict(box={}, a=dict(ssh="me@a")))))
        (self.state / "xctl.json").write_text(json.dumps(dict(hub="http://127.0.0.1:1")))
        task = lambda state="pending", pins=("pool:a",), items=None, todo=0: dict(state=state, pins=pins, items=items, todo=todo)
        snap = dict(attempts={str(i): dict(task=f"job-{i % 7}", host="a", state="running") for i in range(9)},
                    tasks={"job-0": task(items=3), "job-1": task(items=3, todo=1), "job-2": task("running"), "next": task(), "other": task(pins=("pool:a", "pool:local")), "any": task(pins=None)})
        config = path.read_text()
        with mock.patch.object(daemons, "is_ours", side_effect=lambda pid, *m: m[0] == str(self.state)), mock.patch.object(daemons, "probe_hub", return_value=("ok", snap)), \
                mock.patch.object(remote_agent, "stop_remote_agent", return_value=""), mock.patch.object(deploy, "deploy_cluster", return_value=dict(ok=True)), \
                mock.patch.object(cluster_json, "reset_profile_cache"):
            notes = deploy.remove_node_from_cluster("a", config_path=path)["warnings"]
            snap["tasks"].update({"job-1": task(items=3), "elsewhere": task(items=3, todo=1, pins=None)})
            path.write_text(config)
            other = deploy.remove_node_from_cluster("a", config_path=path)["warnings"]
        running = "jobs still run there: job-0, job-1, job-2, job-3, job-4 and 2 more. They go on, but x-sched follows them "
        wait = "jobs that may only run there wait: next. Cancel them, or add the node again"
        self.assertEqual(notes, [running + "and starts the other items of an array only if you add the node again", wait])
        self.assertEqual(other, [running + "only if you add the node again", wait])


class HubTests(TempCase):
    def test_what_the_hub_runs(self):
        doc = dict(state_dir=str(self.state), hub=dict(host="box", listen="127.0.0.1:1"), nodes=dict(box={}, a=dict(ssh="me@a")))
        with mock.patch.object(cluster_json, "reset_profile_cache"):
            render.render_cluster(doc, ssh_bin="/opt/my ssh")
        cfg = json.loads((self.state / "hub.json").read_text())
        self.assertEqual(cfg["revive"], dict(a=f"{sys.executable} -m x_sched.cluster.reconnect --ssh-bin '/opt/my ssh' {self.state} {{hosts}}"))
        self.assertEqual(cfg["ssh_of"], dict(a="me@a"))

    def hub(self, **cfg):
        hub = new_hub(str(self.state), **cfg)
        self.addCleanup(hub.db.con.close)
        return hub

    def test_pauses_between_tries(self):
        hub, started = self.hub(revive=dict(a="again {hosts}"), revive_after_s=10, revive_backoff_s=[5, 20]), []
        hub.since = 1000.0
        with mock.patch.object(subprocess, "Popen", side_effect=lambda cmd, **kw: started.append(now) or mock.Mock(poll=lambda: 1)):
            for now in range(1000, 1100):
                hub.revive(float(now))
            self.assertEqual(started, [1011, 1016, 1026, 1046, 1066, 1086])
            hub.hosts["a"] = dict(last=1100.0)                            # it is back for a while, and goes silent again
            started.clear()
            for now in range(1100, 1250):
                hub.hosts["a"]["last"] = min(now, 1200.0)
                hub.revive(float(now))
            self.assertEqual(started, [1211, 1216, 1226, 1246])

    def test_what_the_user_is_told(self):
        ssh = dict(a="host-a", b="host-b", b2="host-b", c="host-c")
        hub = self.hub(revive=dict.fromkeys(ssh, "again {hosts}"), ssh_of=ssh, pools_of_host=dict.fromkeys(ssh, "pool:lab"))
        now, doc = time.time(), dict(nodes=dict(a=dict(ssh="host-a"), b=dict(ssh="host-b")))
        hub.hosts["a"] = dict(last=now - 90)
        note = lambda h: hub_http.offline_note(hub, h, now)
        silent_nodes.note_offline(self.state, doc, dict(a="No route to host", b="Permission denied (publickey)."), dict(b=2))
        self.assertEqual(note("a"), "has not reported for 90 s: No route to host. x-sched keeps trying to connect")
        self.assertEqual(note("b"), "has not reported since x-sched started: Permission denied (publickey). x-sched keeps trying to connect")
        silent_nodes.note_offline(self.state, doc, dict(b="Permission denied (publickey)."), dict(b=3))
        for h in ("b", "b2"):                                             # two nodes on one server
            self.assertEqual(note(h), "has not reported since x-sched started: Permission denied (publickey). x-sched has stopped trying. "
                                      "When `ssh host-b` works without a password, run `x-sched up`")
        self.assertEqual(note("c"), "has not reported since x-sched started. x-sched keeps trying to connect", "its pool is the same, but not its server")
        hub.policy["gpu_access"] = dict(a={"0": dict(state="lent")})
        self.assertEqual(note("a"), "has not reported for 90 s: No route to host. All its GPUs are switched off in the dashboard, so x-sched does not connect it")
        for quiet, said in ((300, "5 min"), (8000, "2 h")):
            hub.hosts["box"] = dict(last=now - quiet)
            self.assertEqual(note("box"), f"has not reported for {said}. If the machine is on, `x-sched up` connects it again")
        hub.policy["gpu_access"] = {}
        hub.hosts["a"]["last"] = now + 60                                 # the note is from an earlier break
        self.assertEqual(hub_http.offline_note(hub, "a", now + 150), "has not reported for 90 s. x-sched keeps trying to connect")

    def test_a_job_that_was_cancelled_while_its_node_was_silent(self):
        """The Hub is restarted in between, for example by `node add`. It tells the node again."""
        hub = self.hub()
        hub.op_submit([dict(name="old", script="#!/bin/bash\n# gpu_gib=0\ntrue\n")], time.time())
        a = hub.attempts["old~1"] = Attempt("old~1", "old", "a", "a/cpu", None, Req(0, 0, 1, 0), "running", 1.0, 1.0, stopping=True)
        kills = lambda: [(c["attempt"], c["reason"]) for c in hub.pending_cmds("a") if c["cmd"] == "kill"]
        for seq in (1, 2):
            hub.op_poll(dict(host="a", hb=dict(seq=seq, running={a.id: dict(pid=5)})), time.time())
            self.assertEqual(kills(), [("old~1", "stopped before the Hub was restarted")], "once is enough")

    def test_where_it_is_shown(self):
        hub = self.hub(revive=dict(a="again {hosts}", b="again {hosts}"))
        now = time.time()
        hub.op_submit([dict(name="here", script="#!/bin/bash\n# gpu_gib=0\n# pools=pool:b\ntrue\n"), dict(name="any", script="#!/bin/bash\n# gpu_gib=0\ntrue\n")], now)
        hub.since = now - 20
        hub.round(now)
        self.assertEqual(hub.view["offline"], {}, "the Hub has just been started")
        silent_nodes.note_offline(self.state, dict(nodes=dict(b=dict(ssh="host-b"))), dict(b="No route to host"), {})
        hub.round(now)
        self.assertEqual(list(hub.view["offline"]), ["b"], "`x-sched up` could not connect it")
        hub.since = now - 40
        hub.round(now)
        self.assertEqual(sorted(hub.view["offline"]), ["a", "b"])
        self.assertEqual([r["host"] for r in hub_http.why(hub, "here")["hosts"]], ["b"])
        self.assertEqual([r["host"] for r in hub_http.why(hub, "any")["hosts"]], ["a", "b"])
        attempts = [dict(host=h, state=s, notes=["old copy"]) for h, s in (("a", "running"), ("a", "done"), ("c", "running"))]
        hub_http.note_silence(attempts, hub.view["offline"])
        self.assertEqual([len(a["notes"]) for a in attempts], [2, 1, 1])
        self.assertTrue(attempts[0]["notes"][1].startswith("a has not reported since x-sched started. "))
