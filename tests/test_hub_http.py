"""What the Hub answers over HTTP, and to whom."""
import contextlib
import http.client
import io
import json
import os
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest import mock

from support.home import new_folder, setUpModule  # noqa: F401
from support.hubs import HubCase, run_att, serve, submit

from x_sched.kernel import hub
from x_sched.kernel.agent import Client


class HealthTests(HubCase):
    def setUp(self):
        super().setUp()
        run_att(self.hub, submit(self.hub, "job", self.now), "a/cpu", self.now)
        self.address = urllib.parse.urlsplit(serve(self, self.hub, rounds=False)).netloc

    def health(self, loop_age_s):
        """No key is needed for it."""
        self.hub.last_loop_ts = time.time() - loop_age_s
        connection = http.client.HTTPConnection(self.address, timeout=5)
        self.addCleanup(connection.close)
        connection.request("GET", "/v1/health")
        reply = connection.getresponse()
        return reply.status, json.load(reply)

    def test_a_hub_that_works(self):
        status, said = self.health(0)
        self.assertEqual((status, said["ok"], said["hosts"], said["running_by_host"]), (200, True, 2, {"a": 1}))

    def test_a_hub_whose_loop_hangs(self):
        status, said = self.health(300)
        self.assertEqual((status, said["ok"]), (503, False))


class AddressTests(HubCase):
    def setUp(self):
        super().setUp()
        self.hub.keys["a"] = b"key-of-a"
        submit(self.hub, "job", self.now)
        self.hub.breaker.hold("job", reason="it must not start during the test")
        url = serve(self, self.hub)
        self.admin, self.node, self.stranger = Client(url, "admin", b"test-key"), Client(url, "a", b"key-of-a"), Client(url, "a", b"another key")

    def refused(self, client, method, path, body=None):
        """The status and the error that a client gets."""
        with self.assertRaises(urllib.error.HTTPError) as caught:
            client.call(method, path, body)
        with caught.exception as error:
            return error.code, json.load(error)["error"]

    def test_what_clients_and_the_dashboard_read(self):
        for path, fields in {"snapshot": "tasks attempts hosts slots", "attempts": "attempts now", "telemetry": "hosts now", "metrics": "solver_shadow",
                             "drive/leases": "max_slots used", "task/job": "task attempts", "why/job": "task state", "eta": "job"}.items():
            with self.subTest(path):
                self.assertLessEqual(set(fields.split()), set(self.admin.call("GET", f"/v1/{path}")))
        self.assertEqual(self.admin.call("GET", "/v1/eta?family=other"), {})
        self.assertEqual(self.admin.call("GET", "/v1/policy"), {}, "nothing was changed on the dashboard")
        self.assertEqual(self.admin.call("GET", "/v1/agent", raw=True), self.hub.agent_code)

    def test_a_node_acts_for_itself_only(self):
        report = dict(host="a", hb=dict(pool="pool:a", cpu=8, ram_gib=16, cards={}))
        self.assertEqual(self.node.call("POST", "/v1/poll", report)["cmds"], [])
        self.assertEqual(self.node.call("POST", "/v1/telemetry", dict(host="a")), dict(ok=True))
        self.assertEqual(self.refused(self.node, "POST", "/v1/poll", {**report, "host": "b"}), (403, "a may not poll as b"))
        self.assertEqual(self.refused(self.node, "POST", "/v1/telemetry", dict(host="b")), (403, "a may not report telemetry as b"))

    def test_only_the_user_changes_something(self):
        no = (403, "a is not an admin principal")
        for path, body in (("submit", dict(tasks=[])), ("cancel", dict(task="job")), ("policy", {}), ("stage", {}), ("code", dict(sha="0" * 64, data=""))):
            with self.subTest(path):
                self.assertEqual(self.refused(self.node, "POST", f"/v1/{path}", body), no)
        self.assertEqual(self.hub.tasks["job"].state, "pending")
        self.assertEqual(self.admin.call("POST", "/v1/cancel", dict(task="job"))["state"], "cancelled")

    def test_requests_that_cannot_be_answered(self):
        self.assertEqual(self.refused(self.stranger, "GET", "/v1/snapshot"), (401, "authentication failed"))
        self.assertEqual(self.refused(self.admin, "GET", "/v1/task/unknown"), (404, "no such task: unknown"))
        self.assertEqual(self.refused(self.admin, "GET", "/v1/code/" + "0" * 64), (404, "no such code snapshot"))
        for method, path in (("GET", "/v1/nothing"), ("GET", "/v1/task"), ("POST", "/v1/task/job"), ("POST", "/v2/cancel")):
            self.assertEqual(self.refused(self.admin, method, path), (404, "no such endpoint"))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.refused(self.admin, "POST", "/v1/cancel", {}), (400, "KeyError: 'task'"))
            self.assertEqual(self.refused(self.admin, "POST", "/v1/cancel", ["job"]), (400, "TypeError: the body has to be a JSON object"))


class StartTests(unittest.TestCase):
    def setUp(self):
        folder = Path(new_folder(self))
        self.lock = str(folder / "hub.lock")
        self.config = folder / "hub.json"
        self.config.write_text(json.dumps(dict(keys={}, db=str(folder / "hub.db"), listen=["127.0.0.1:0", "127.0.0.1:0"])))

    def start(self, loop):
        """What the Hub prints if it does `loop` instead of its rounds."""
        with mock.patch.object(hub.Hub, "loop", loop), contextlib.redirect_stdout(io.StringIO()) as said:
            hub.main(["hub.py", str(self.config)])
        return [json.loads(line) for line in said.getvalue().splitlines()]

    def test_the_hub_answers_at_each_address_and_no_second_one_starts(self):
        inner = []
        outer = self.start(lambda _: inner.extend(self.start(self.fail)))
        self.assertEqual([row["event"] for row in outer], ["hub_listening"] * 2)
        self.assertEqual(inner, [dict(event="hub_already_running", cfg=str(self.config))])
        for row in outer:
            with urllib.request.urlopen(f"http://{row['addr']}/v1/health", timeout=5) as reply:
                self.assertEqual(json.load(reply)["agent_sha"], row["agent_sha"])

    def test_a_script_that_starts_the_hub_may_hold_the_lock(self):
        with hub.only_hub(self.lock) as held, open(self.config) as other:
            for number in ("", "x", "9999", str(other.fileno())):
                with self.subTest(number), mock.patch.dict(os.environ, XK_LOCK_FD=number), self.assertRaises(BlockingIOError):
                    hub.only_hub(self.lock)
            theirs = os.dup(held.fileno())
        with mock.patch.dict(os.environ, XK_LOCK_FD=str(theirs)), hub.only_hub(self.lock), self.assertRaises(BlockingIOError), mock.patch.dict(os.environ, XK_LOCK_FD=""):
            hub.only_hub(self.lock)
        hub.only_hub(self.lock).close()
