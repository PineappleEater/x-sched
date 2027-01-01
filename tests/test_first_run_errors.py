"""What a new user sees when something is wrong: stopped Hub, bad key, missing config, mistyped job name, no GPU."""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from test_nas_io_stall_guard import _make_hub
from test_remote_node import ClusterCase

from x_sched import cli, mcp_server
from x_sched.client import hub_api, job_report, send_code, user_errors
from x_sched.cluster import cluster_json, render
from x_sched.kernel import agent, hub_http, solver, xctl
from x_sched.kernel import hub as hub_mod
from x_sched.kernel.schema import Attempt, Req, Slot, Task


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run(argv, entry=cli.main):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = entry(argv)
    return rc, out.getvalue(), err.getvalue()


class _Cluster(unittest.TestCase):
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
        self.port = _free_port()
        _run(["init", str(self.state), "--host", "devbox", "--work", str(self.tmp), "--port", str(self.port), "--panel-port", "0"])
        if defaults:
            path = self.state / "cluster.json"
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["defaults"].update(defaults)
            path.write_text(json.dumps(doc), encoding="utf-8")
            render.render_cluster(path)

    def start_hub(self):
        hub = hub_mod.Hub(json.loads((self.state / "hub.json").read_text(encoding="utf-8")))
        loop = threading.Thread(target=hub.loop, daemon=True)
        loop.start()
        srv = ThreadingHTTPServer(("127.0.0.1", self.port), hub_http.make_handler(hub))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(loop.join, 2.0)
        self.addCleanup(hub.stop)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return hub


class StoppedHubTests(_Cluster):
    def test_every_client_command_says_the_hub_is_not_running(self):
        self.init()
        for argv in (["run", "--", "true"], ["ps"], ["cancel", "a"], ["status"], ["why", "a"], ["logs", "a"], ["ctl", "status"]):
            rc, out, err = _run(argv)
            self.assertEqual((rc, out), (1, ""), argv)
            self.assertIn(f"http://127.0.0.1:{self.port}", err, argv)
            self.assertIn("x-sched up", err, argv)
            self.assertNotIn("Traceback", err, argv)

    def test_json_flag_puts_the_error_on_stdout(self):
        self.init()
        for argv, entry in ((["ps", "--json"], cli.main), (["run", "--json", "--", "true"], cli.main),
                            (["why", "a", "--json"], cli.main), (["status", "--json"], xctl.console_main)):
            rc, out, err = _run(argv, entry)
            self.assertEqual((rc, err), (1, ""), argv)
            doc = json.loads(out)
            self.assertFalse(doc["ok"])
            self.assertIn("x-sched up", doc["error"])

    def test_json_flag_of_the_job_command_is_not_ours(self):
        self.init()
        rc, out, err = _run(["run", "python", "train.py", "--json"])
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("x-sched up", err)

    def test_library_main_and_debug_mode_still_raise(self):
        self.init()
        with self.assertRaises(urllib.error.URLError):
            xctl.main(["status"])
        os.environ["XSCHED_DEBUG"] = "1"
        with self.assertRaises(urllib.error.URLError):
            cli.main(["ps"])

    def test_the_address_is_not_a_hub(self):
        self.init()
        with socket.create_server(("127.0.0.1", self.port)) as srv:             # accepts, then closes the connection
            threading.Thread(target=lambda: [srv.accept()[0].close() for _ in range(2)], daemon=True).start()
            rc, _, err = _run(["ps"])
            self.assertEqual(rc, 1)
            self.assertIn("closed the connection without an answer", err)
            self.assertIn(str(self.state / "logs" / "hub.log"), err)
            self.assertIn("x-sched up", err)
            rc, out, err = _run(["ps", "--json"])
            self.assertEqual((rc, err), (1, ""))
            self.assertIn("closed the connection", json.loads(out)["error"])
        wrong = "is not the address of a Hub"
        for url, said in (("127.0.0.1:18800", wrong), ("localhost", wrong), ("http://127.0.0.1:port", wrong), ("http://[::1", wrong),
                          ("http://hub.invalid:1", "Could not reach the Hub at http://hub.invalid:1")):
            os.environ["XK_HUB"] = url
            rc, _, err = _run(["ps"])
            self.assertEqual(rc, 1, url)
            self.assertIn(said, err)
            self.assertIn("XK_HUB", err)
            self.assertNotIn("x-sched up", err)              # that would start another Hub on this machine
        for url, said in ((f"http://127.0.0.1:{_free_port()}", "and the XK_HUB setting"), (f"http://127.0.0.1:{self.port}/", "Start it with: x-sched up")):
            os.environ["XK_HUB"] = url                       # the second one is the own Hub
            self.assertIn(said, _run(["ps"])[2])

    def test_what_the_program_on_the_port_is(self):
        def said(exc, url="http://127.0.0.1:18800"):
            exc.hub_target = (url, "/k/admin.key")
            return user_errors.explain(exc)
        page = urllib.error.HTTPError("u", 404, "Not Found", {}, io.BytesIO(b"<html>"))
        self.assertIn("probably not the x-sched Hub", said(page))
        self.assertIn("Hub from an older x-sched, or another program", said(agent.UnverifiedHub("x")))
        self.assertIn("did not answer in time", said(TimeoutError("timed out")))
        self.assertIn("did not answer in time", said(urllib.error.URLError(TimeoutError("timed out"))))
        for exc in (agent.UnverifiedHub("x"), urllib.error.HTTPError("u", 502, "Bad Gateway", {}, io.BytesIO(b""))):
            self.assertIn("run `x-sched up` on the machine of the Hub", said(exc, "http://hub:18800"))
        self.assertIsNone(user_errors.explain(agent.UnverifiedHub("not from a client")))

    def test_bugs_are_not_swallowed_and_ctrl_c_is_quiet(self):
        for bug in (KeyError("x"), TypeError("x"), FileNotFoundError("x"), urllib.error.URLError("not the Hub")):
            with mock.patch.object(cli, "cmd_ps", side_effect=bug), self.assertRaises(type(bug)):
                _run(["ps"])
        with mock.patch.object(cli, "cmd_ps", side_effect=KeyboardInterrupt):
            self.assertEqual(_run(["ps"]), (130, "", ""))

    def test_mcp_tool_errors_use_the_same_text(self):
        self.init()
        resp = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                          "params": {"name": "list_jobs", "arguments": {}}})
        error = json.loads(resp["result"]["content"][0]["text"])["error"]
        self.assertIn("x-sched is not running", error)
        self.assertNotIn("urlopen", error)


class MissingConfigTests(_Cluster):
    def test_commands_without_cluster_json_point_to_up(self):
        for argv in (["up", "--dry-run"], ["render"], ["down"]):
            rc, _, err = _run(argv)
            self.assertEqual(rc, 1, argv)
            self.assertIn("x-sched up", err, argv)
        rc, out, _ = _run(["ps", "--json"])
        self.assertEqual(rc, 1)
        self.assertIn("x-sched up", json.loads(out)["error"])


class LiveHubTests(_Cluster):
    def test_wrong_key(self):
        self.init()
        self.start_hub()
        (self.state / "keys" / "admin.key").write_text("0" * 64 + "\n", encoding="utf-8")
        rc, _, err = _run(["ps"])
        self.assertEqual(rc, 1)
        self.assertIn("rejected the key", err)
        self.assertIn(str(self.state / "keys" / "admin.key"), err)
        self.assertIn("Run `x-sched up`", err)
        rc, _, err = _run(["cancel", "a", "b"])
        self.assertEqual(err.count("rejected the key"), 1)

    def test_mistyped_job_names(self):
        self.init()
        hub = self.start_hub()
        _run(["run", "-n", "real", "--", "true"])
        rc, _, err = _run(["logs", "nope"])
        self.assertEqual(rc, 1)
        self.assertIn("No job named nope. List jobs with: x-sched ps --all", err)
        rc, out, err = _run(["cancel", "nope", "real"])
        self.assertEqual(rc, 1)
        self.assertIn("Cancelled real", out)
        self.assertIn("Not cancelled nope: No job named nope", err)
        self.assertEqual(hub.tasks["real"].state, "cancelled")
        hub.tasks["real"].state = "done"
        self.assertEqual(_run(["cancel", "real"])[1], "real had already ended (done)\n")
        rc, out, _ = _run(["cancel", "nope", "--json"])
        doc = json.loads(out)
        self.assertEqual((rc, doc["ok"], doc["failed"][0]["name"]), (1, False, "nope"))
        self.assertIn("No job named nope", doc["failed"][0]["error"])

        for argv in (["ctl", "retry", "nope"], ["why", "nope"]):
            rc, _, err = _run(argv)
            self.assertEqual(rc, 1)
            self.assertIn("\nNo job named nope. List jobs with: x-sched ps --all\n", "\n" + err)

    def test_other_hub_errors_show_its_text(self):
        self.init()
        self.start_hub()
        _run(["run", "-n", "waits", "--", "true"])
        rc, _, err = _run(["ctl", "retry", "waits"])
        self.assertEqual(rc, 1)
        self.assertIn("The Hub refused this request: task waits is pending; retry requires", err)

    def test_mistyped_node_lists_the_nodes(self):
        self.init()
        self.start_hub()
        rc, _, err = _run(["run", "--node", "nope", "--", "true"])
        self.assertEqual(rc, 1)
        self.assertIn("no node or pool named nope; nodes: devbox; pools: pool:local", err)
        self.assertNotIn("pool:drive", _run(["run", "--node", "nonode", "--", "true"])[2], "there is no such pool in this cluster")

    def test_names_in_any_language(self):
        self.init()
        hub = self.start_hub()
        name = "\u8bad\u7ec3-\u00e9"
        self.assertEqual(_run(["run", "-n", name, "--", "true"])[0], 0)
        for _ in range(100):
            if name in hub.view.get("tasks", {}):
                break
            time.sleep(0.05)
        self.assertIn(name, _run(["why", name])[1])
        self.assertIn(f"Job {name} has no log", _run(["logs", name])[2])
        for unknown in ("a b", "\u8bad", "a#b", "x/y", name + "/y"):
            for command in ("why", "logs", "cancel"):
                self.assertIn(f"No job named {unknown}. List jobs with", _run([command, unknown])[2])

    def test_wait_says_why_a_job_does_not_start(self):
        def get(path):
            if path.startswith("/v1/why/"):
                return dict(blocked_reason=f"jobs of the family x are on hold: {3 + len(asked)} attempts failed the same way") if asked.append(path) or len(asked) > 1 else {}
            return dict(task=dict(state=next(answers)), attempts=[dict(id="x~1", rc=0)])
        for as_json in (False, True):
            asked, answers = [], iter(["pending"] * 17 + ["done"])
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(hub_api, "get", side_effect=get), mock.patch.object(cli.time, "sleep"), redirect_stdout(out), redirect_stderr(err):
                self.assertTrue(cli._wait_for_jobs(["x"], as_json)["x"]["ok"])
            self.assertEqual((err.getvalue(), len(asked)), ("[x] waits: jobs of the family x are on hold: 5 attempts failed the same way\n", 3))

    def test_wait_says_once_that_the_node_has_gone_silent(self):
        notes = [[], *([f"n1 has not reported for {since}"] for since in ("61 s", "62 s", "2 min", "2 min: no route", "3 min: no route")), [], []]
        for as_json, said in ((False, ("61 s", "2 min", "2 min: no route")), (True, ())):
            docs = iter([dict(task=dict(state="running" if i < 7 else "done"), attempts=[dict(id="x~1", rc=0, notes=n)]) for i, n in enumerate(notes)])
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(hub_api, "get", side_effect=lambda path: next(docs)), mock.patch.object(cli.time, "sleep"), redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(cli._wait_for_jobs(["x"], as_json)["x"], dict(ok=True, name="x", state="done", rc=0))
            self.assertEqual(err.getvalue(), "".join(f"[x] n1 has not reported for {since}\n" for since in said))

    def test_mcp_cancels_the_other_jobs_when_one_name_is_wrong(self):
        self.init()
        hub = self.start_hub()
        _run(["run", "-n", "real", "--", "true"])
        res = mcp_server._tool_cancel_job(dict(names=["nope", "real"]))
        self.assertEqual((res["ok"], [c["name"] for c in res["cancelled"]], res["failed"][0]["name"]), (False, ["real"], "nope"))
        self.assertIn("No job named nope", res["failed"][0]["error"])
        self.assertEqual(hub.tasks["real"].state, "cancelled")

    def test_ctrl_c_ends_a_followed_log(self):
        self.init()
        hub = self.start_hub()
        _run(["run", "-n", "real", "--", "true"])
        hub.attempts["real~1"] = Attempt("real~1", "real", "devbox", "devbox/cpu", None, Req(0, 0, 1, 0), "running", time.time(), time.time())
        log = self.tmp / "real.log"
        log.write_text("hello\n", encoding="utf-8")
        with mock.patch.object(job_report, "job_log", return_value=("", str(log))), mock.patch.object(cli.time, "sleep", side_effect=KeyboardInterrupt):
            self.assertEqual(_run(["logs", "-f", "real"]), (130, "hello\n", ""))

    def test_script_path_guard_is_read_from_hub_json(self):
        self.init(script_path_guard=True)
        self.start_hub()
        rc, _, err = _run(["run", "--", "python", "train.py", "--data", "data/test"])
        self.assertEqual(rc, 1)
        self.assertIn("script_path_guard", err)

    def test_gpu_job_on_a_cpu_only_cluster_warns_once_a_node_is_up(self):
        self.init()
        hub = self.start_hub()
        _, out, err = _run(["run", "--", "true"])
        self.assertNotIn("Warning", err)          # no node has reported yet
        hub.call(hub.op_poll, dict(host="devbox", seq=1, pool="pool:local", cards={}), __import__("time").time())
        rc, _, err = _run(["run", "--", "true"])
        self.assertEqual(rc, 0)
        self.assertIn("--cpu-only", err)
        _, _, err = _run(["run", "--cpu-only", "--", "true"])
        self.assertNotIn("Warning", err)
        (self.tmp / "a.yaml").touch()
        (self.tmp / "b.yaml").touch()
        _, _, err = _run(["run", "--sweep", str(self.tmp / "*.yaml"), "--", "true"])
        self.assertEqual(err.count("--cpu-only"), 1)
        _, out, err = _run(["run", "--json", "--", "true"])
        self.assertEqual(err, "")
        self.assertIn("--cpu-only", json.loads(out)["warnings"][0])
        res = mcp_server._tool_run_job(dict(cmd="true"))
        self.assertIn("--cpu-only", res["warnings"][0])
        with mock.patch.object(send_code, "ship_code", side_effect=lambda specs, root, say: say("not sent: big.pt")):
            (self.tmp / "job.sh").write_text("#!/bin/bash\n# code=src\n# gpu_gib=4\ntrue\n", encoding="utf-8")
            res = mcp_server._tool_run_job(dict(script_path=str(self.tmp / "job.sh")))
        self.assertEqual((res["warnings"][0], len(res["warnings"])), ("not sent: big.pt", 2))


class FailingJobTests(ClusterCase):
    def test_a_job_with_a_bug_ends_and_runs_again_after_the_fix(self):
        self.start(panel=False)
        project = self.home / "proj"
        project.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(project)
        os.environ["PWD"] = str(project)
        (project / "train.py").write_text("import nothing_here\n")
        train = ["run", "--cpu-only", "-n", "train", "--", sys.executable, "train.py"]
        ended = subprocess.run([sys.executable, "-m", "x_sched", *train[:2], "--wait", *train[2:]], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1])), timeout=60)      # used to wait forever
        self.assertEqual(ended.returncode, 1)
        self.assertIn("No module named 'nothing_here'", ended.stderr)

        _run(["run", "--cpu-only", "-n", "evaluate", "--after", "train", "--", "true"])
        self.assertEqual(self.finish("evaluate")["attempts"], [])
        said = _run(["why", "evaluate"])[1]
        self.assertIn("because train failed or was cancelled. When that is fixed, retry both: x-sched ctl retry train --cascade", said)
        self.assertIn("x-sched ctl retry evaluate", said)
        self.assertNotIn("next:", said, "to retry this job alone would not help")
        self.assertIn("because train failed", mcp_server._tool_why_job({"name": "evaluate"})["problems"][0])

        (project / "train.py").write_text("print('fixed')\n")
        self.assertEqual(_run(["ctl", "retry", "train", "--cascade"])[0] or 0, 0)
        self.assertEqual([self.finish(name)["task"]["state"] for name in ("train", "evaluate")], ["done", "done"])

    def test_jobs_on_hold_say_so(self):
        now = 1_800_000_000.0
        hub = _make_hub(str(self.root))

        def submit(name):
            return hub.op_submit([dict(name=name, script="#!/bin/bash\n# family=fold\n# max_retries=2\ntrue\n")], now)

        def fail(name, n, why="IMPORT_ERR: No module named 'x'"):
            hub.tasks[name].state = "running"
            a = Attempt(f"{name}~{n}", name, "box", "box/cpu", None, Req(), "running", now, now)
            hub.attempts[a.id] = a
            hub.end_attempt(a, 1, now + 1, why)

        for name in ("fold-s1", "fold-s2", "fold-s3"):
            submit(name)
        fail("fold-s1", 1)
        self.assertEqual(hub.tasks["fold-s1"].state, "pending")
        hub.tasks["fold-s3"].state = "running"
        fail("fold-s1", 2)
        self.assertEqual(hub.tasks["fold-s1"].state, "failed", "a third attempt would never start")
        fail("fold-s3", 1, "exit code 1: ConnectionResetError")
        self.assertEqual(hub.tasks["fold-s3"].state, "pending", "another problem: tried again when the hold ends")
        fail("fold-s3", 2)
        self.assertEqual(hub.tasks["fold-s3"].state, "failed")
        said = "\n".join(job_report.failure_notes(hub_http.show(hub, "fold-s3")))
        self.assertIn("It was not tried again, because this and similar jobs kept failing in the same way.", said)
        self.assertNotIn("not tried again", "\n".join(job_report.failure_notes(dict(hub_http.show(hub, "fold-s3"), attempts=[{}] * 3))), "it had all its tries")
        self.assertIn("No module named 'x'", said)
        hub.publish(now, 0.0, 0)
        family = hub.tasks["fold-s2"].family
        self.assertIn(f"No module named 'x'. When the cause is fixed, run: x-sched ctl family resume {family}", hub_http.why(hub, "fold-s2")["blocked_reason"])
        self.assertIn("FAMILY_HOLD_ACTIVE", submit("fold-s4")["warnings"]["fold-s4"])
        for detail, said in {"rc=1: NameError: x": "exit code 1: NameError: x", "rc=137 (SIGKILL) [log: /s/f/a~1.txt]": "exit code 137 (SIGKILL)"}.items():
            hold = dict(hub.breaker.fam_hold, **{family: dict(hub.breaker.fam_hold[family], detail=detail)})
            with mock.patch.object(hub.breaker, "fam_hold", hold):
                self.assertIn(f"the last one with {said}. When the cause", hub.breaker.explain(family))
        hub.op_retry("fold-s1", now)
        self.assertNotIn(family, hub.breaker.fam_hold)

        for name in ("fold-s1", "fold-s2", "fold-s3", "fold-s4"):
            hub.op_cancel(name, now)
        submit("fold-s5")
        fail("fold-s5", 1)
        fail("fold-s5", 2)
        self.assertNotIn("fold-s6", submit("fold-s6").get("warnings") or {}, "a new job after the last one failed is a new try")
        hub.op_family(family, "hold")                                     # by a person: only a person ends it
        hub.op_cancel("fold-s6", now)
        self.assertIn("FAMILY_HOLD_ACTIVE", submit("fold-s7")["warnings"]["fold-s7"])
        hub.op_cancel("fold-s7", now)
        hub.op_retry("fold-s7", now)
        self.assertIn(family, hub.breaker.fam_hold)


class ReasonTests(unittest.TestCase):
    def test_exit_codes(self):
        for raw, said in {"rc=1: ValueError: x": "exit code 1: ValueError: x", "rc=1 [log: /s/f/a~1.txt]": "exit code 1, without any output", "rc=127": "exit code 127",
                          "rc=137 (SIGKILL): Killed": "exit code 137 (SIGKILL): Killed", "rc=2: /s/scripts/a~1.sh: line 3: foo: command not found": "exit code 2: foo: command not found"}.items():
            self.assertEqual(job_report._humanize_reason(raw), said)


class NoGpuWarningTests(unittest.TestCase):
    def test_only_when_every_live_node_lacks_gpu_slots(self):
        job = Task("t", req=Req(4, 0, 1, 0))
        cpu = Slot("a/cpu", "a", None, "cpu")
        hosts = {"a": {"last": 100.0}, "b": {"last": 0.0}}
        warn = lambda slots, h=hosts: solver.no_gpu_warning(job, slots, h, 100.0, 60)
        self.assertTrue(warn([cpu]))
        self.assertTrue(warn([cpu, Slot("b/0", "b", "0", "24g")]))              # the GPU node is offline
        self.assertFalse(warn([cpu, Slot("a/0", "a", "0", "24g")]))
        self.assertFalse(warn([cpu, Slot("c/0", "c", "0", "24g", virtual=True)]))  # can be acquired on demand
        self.assertFalse(warn([cpu], {}))


if __name__ == "__main__":
    unittest.main()
