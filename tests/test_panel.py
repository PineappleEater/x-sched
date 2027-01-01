"""The dashboard's web server with the invented cluster of `x-sched demo`: pages, answers, scenes and writes."""
import gzip
import http.client
import json
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

from x_sched.panel import demo, server
from x_sched.panel.adapter import Adapter
from x_sched.panel.history import History
from x_sched.panel.state import State


class PanelDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = server.make_server(["--demo", "--bind", "127.0.0.1", "--port", "0"])
        cls.port = cls.srv.server_port
        cls.base = f"http://127.0.0.1:{cls.port}"
        threading.Thread(target=cls.srv.serve_forever, args=(0.02,), daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def get(self, path, want=200):
        try:
            with urllib.request.urlopen(self.base + path, timeout=10) as r:
                code, headers, body = r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            code, headers, body = e.code, e.headers, e.read()
        self.assertEqual(code, want, path)
        return json.loads(body) if headers["Content-Type"].startswith("application/json") else body.decode()

    def post(self, path, body, want=200, **headers):
        headers = {"Content-Type": "application/json", "Origin": self.base, "X-Policy-Token": self.get("/api/write-token")["token"], **headers}
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, json.dumps(body).encode(), headers), timeout=10) as r:
                code, answer = r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            code, answer = e.code, json.loads(e.read())
        self.assertEqual(code, want, answer)
        return answer

    def test_the_page_has_its_configuration_and_the_versions_of_its_files(self):
        page = self.get("/")
        config = json.loads(re.search(r'<script id="config" type="application/json">(.*?)</script>', page)[1])
        self.assertEqual((config["demo"], config["order"]), (True, ["workstation", "gpu-node-a", "gpu-node-b", "cloud-pool"]))
        modules = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page)[1])["imports"]
        self.assertIn("/static/js/main.js", modules)
        for url in (*modules.values(), *re.findall(r'(?:href|src)="(/static/[^"]+)"', page)):
            self.assertRegex(url, r"\?v=[0-9a-f]+$")
            self.assertGreater(len(self.get(url)), 20, url)
        self.assertEqual(server.in_script({"name": "</script>"}), '{"name":"<\\/script>"}')

    def test_every_address_of_the_api_answers(self):
        live = self.get("/api/live")
        self.assertEqual(list(live["machines"]), ["workstation", "gpu-node-a", "gpu-node-b", "cloud-pool"])
        self.assertLessEqual({g["own"] > 0 for g in live["machines"]["gpu-node-a"]["gpus"]}, {True, False})
        self.assertEqual({line["id"] for line in live["lines"]} - {"other"}, {"vision", "nlp", "bio", "speech", "systems"})
        snapshot = self.get("/api/snapshot?category=dependency")
        self.assertEqual([j["name"] for j in snapshot["queue"]["rows"]], ["nlp-qwen14b-eval-agg", "bio-ecg-summary"])
        self.assertEqual(self.get("/api/snapshot?category=running&machine=gpu-node-b")["queue"]["counts"]["running"], 1)
        self.assertEqual(set(self.get("/api/gpu-history")), set(live["machines"]))
        columns = self.get("/api/kpi-history")
        self.assertEqual({len(column) for column in columns.values()}, {len(columns["ts"])})
        now = time.time()
        trends = self.get(f"/api/trends?metric=mem&begin={now - 21600:.0f}&end={now:.0f}&step=300")
        self.assertEqual(({len(v) for v in trends["values"].values()}, trends["step"]), ({73 if now % 300 else 72}, 300))
        machines = self.get(f"/api/timeline?begin={now - 21600:.0f}&end={now + 3600:.0f}")["machines"]
        self.assertEqual([len(m["lanes"]) for m in machines], [2, 9, 3, 1])
        self.assertTrue(all(any(lane["jobs"] for lane in m["lanes"]) for m in machines))
        self.assertEqual(self.get("/api/policy")["machines"]["gpu-node-a"]["mode"], "balanced")

    def test_wrong_addresses_get_an_answer(self):
        for path in ("/api/snapshot?offset=x", "/api/trends?step=wide", "/api/trends?metric=mood", "/api/trends?begin=1&end=9999999999", "/api/trends?step=1",
                     "/api/timeline?begin=yesterday", "/api/timeline?begin=5&end=5"):
            self.assertIn("error", self.get(path, 400))
        for path in ("/api/nothing", "/nothing", "/static/nothing.js", "/static/../server.py", "/api/personal"):
            self.assertIn("error", self.get(path, 404))

    def test_a_gpu_is_lent_with_one_request(self):
        before = self.get("/api/policy")["revision"]
        answer = self.post("/api/policy", {"cards": {"gpu-node-a/5": {"state": "lent", "note": "for a test"}}})
        self.assertGreater(answer["revision"], before)
        gpu = self.get("/api/live")["machines"]["gpu-node-a"]["gpus"][5]
        self.assertEqual((gpu["access"], gpu["note"], gpu["idle"]), ("lent", "for a test", False))
        self.post("/api/demo", {"action": "reset"})
        self.assertEqual(self.get("/api/live")["machines"]["gpu-node-a"]["gpus"][5]["access"], "use")

    def test_writes_need_a_token_and_the_page_itself(self):
        change = {"lines": {"nlp": {"weight": 2}}}
        for want, headers in ((403, {"X-Policy-Token": "guess"}), (403, {"Origin": "http://elsewhere.example"}), (403, {"Content-Type": "text/plain"})):
            self.assertEqual(self.post("/api/policy", change, want, **headers)["token"], "")
        for path, body in (("/api/policy", {"lines": {"nlp": {"weight": -1}}}), ("/api/policy", {"cards": {"gpu-node-a/99": {"state": "off"}}}), ("/api/policy", [1]),
                           ("/api/demo", {}), ("/api/nothing", {})):
            answer = self.post(path, body, 409)
            self.assertTrue(answer["error"] and answer["token"], "the page can try again")

    def test_connections_stay_open_and_files_are_kept(self):
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(con.close)

        def get(path, **headers):
            con.request("GET", path, headers={k.replace("_", "-"): v for k, v in headers.items()})
            answer = con.getresponse()
            return answer, answer.read(), con.sock.fileno()

        first, body, connection = get("/", Accept_Encoding="gzip")
        self.assertIn(b'id="config"', gzip.decompress(body))
        again, body, same = get("/", If_None_Match=first.getheader("ETag"))
        self.assertEqual((again.status, body, same), (304, b"", connection))
        kept, _, same = get("/static/favicon.svg?v=1")
        self.assertEqual((kept.status, "immutable" in kept.getheader("Cache-Control"), same), (200, True, connection))
        self.assertEqual(get("/static/favicon.svg")[0].getheader("Cache-Control"), "no-cache")

    def test_the_body_of_a_refused_write_is_not_taken_for_the_next_request(self):
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(con.close)

        def ask(method, path, body=None, **headers):
            con.request(method, path, body, {"Content-Type": "application/json", **headers})
            answer = con.getresponse()
            return answer.status, answer.getheader("Connection"), json.loads(answer.read())

        self.assertEqual(ask("POST", "/api/policy", b"{}", Origin="http://elsewhere")[:2], (403, None))
        connection = con.sock
        self.assertIn("machines", ask("GET", "/api/live")[2])
        self.assertIs(con.sock, connection)
        self.assertEqual(ask("POST", "/api/policy", b" " * 32769, Origin=self.base)[:2], (409, "close"))

    def test_the_page_hears_of_a_new_snapshot(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"GET /api/events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            heard, until = b"", time.time() + 5
            while b"retry: 1000" not in heard:
                heard += s.recv(4096)
            self.assertNotIn(b"event: changed", heard)
            self.srv.state.version += 1
            while b"event: changed" not in heard and time.time() < until:
                heard += s.recv(4096)
        self.assertIn(b"200 OK", heard)
        self.assertIn(b"event: changed", heard)

    def test_ctrl_c_ends_the_demo_without_a_traceback(self):
        # A test run in the background ignores Ctrl-C, and its children would too.
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        with subprocess.Popen([sys.executable, "-m", "x_sched", "demo", "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
            try:
                self.assertIn("x-sched Panel: http://127.0.0.1:", proc.stdout.readline())
                proc.send_signal(signal.SIGINT)
                out, _ = proc.communicate(timeout=10)
            finally:
                proc.kill()
        self.assertEqual((proc.returncode, out), (0, ""))


class SceneTests(unittest.TestCase):
    """What the buttons of the demo do."""

    def setUp(self):
        self.hub = demo.DemoHub()
        self.st = State(self.hub, History(":memory:"), Adapter(demo.DASHBOARD, {}))
        self.st.refresh()

    def play(self, action):
        self.said = self.hub.play(action)
        self.st.refresh()
        return self.st.view()

    def test_the_storm_shows_what_the_solver_decides(self):
        view = self.play("storm")
        storm = {name for name, *_ in demo.STORM}
        placed = {j["name"]: j for row in view["machines"].values() for j in row["jobs"] if j["name"] in storm}
        waiting = {j["name"] for j in view["queue"] if j["status"] == "resource"}
        self.assertEqual((set(placed) | waiting, set(placed) & waiting), (storm, set()))
        self.assertEqual((self.said["placed"], self.said["jobs"], self.said["ms"] > 0), (len(placed), 18, True))
        self.assertGreater(len(placed), 10)
        for name, node in demo.NODES.items():
            gpus = view["machines"][name]["gpus"]
            self.assertTrue(all(g["used"] <= node["total"] for g in gpus))
            self.assertTrue(all(sum(j["gib"] for j in view["machines"][name]["jobs"] if j["gpu"] == g["i"]) <= node["limit"] for g in gpus))
        self.assertFalse([j for j in placed.values() if j["gpu"] == "7"], "GPU 7 is lent")

    def test_the_guard_holds_back_what_wastes_gpus(self):
        view = self.play("guard")
        self.assertEqual([a["level"] for a in view["alerts"]], ["crit", "warn"])
        self.assertEqual(sorted(j["name"] for j in view["queue"] if j["name"].startswith("bad-decode") and j["status"] == "resource"), [f"bad-decode-f{i}" for i in range(2, 8)])
        self.assertLess(view["machines"]["gpu-node-a"]["gpus"][4]["util"], 15)
        view = self.play("fix")
        self.assertNotIn("crit", [a["level"] for a in view["alerts"]])
        self.assertGreater(view["machines"]["gpu-node-a"]["gpus"][4]["util"], 80)

    def test_a_partner_uses_the_gpu_that_is_lent(self):
        gpu = self.play("lend")["machines"]["gpu-node-a"]["gpus"][6]
        self.assertEqual((gpu["access"], gpu["own"], [p["user"] for p in gpu["processes"]]), ("lent", 0, ["partner"]))
        self.assertEqual(self.play("reset")["machines"]["gpu-node-a"]["gpus"][6]["access"], "use")

    def test_jobs_go_on_and_start_again_when_they_are_done(self):
        def progress():
            return next(j for j in self.st.view()["machines"]["workstation"]["jobs"] if j["name"] == "nlp-eval-val-v4")

        first = progress()
        self.play("fast")
        later = progress()
        self.assertGreater(later["prog"]["pct"], first["prog"]["pct"] + 30)
        self.play("fast")
        self.assertGreater(progress()["t0"], later["t0"])


if __name__ == "__main__":
    unittest.main()
