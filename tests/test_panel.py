"""End-to-end tests for the Hub-direct Web Panel + interactive --demo mode + bilingual assets + live policy editing."""
import json
import threading
import unittest
import urllib.error
import urllib.request

from x_sched.panel import server as P
from x_sched.panel.adapter import Adapter, queue_rows


class QueueTests(unittest.TestCase):
    def test_the_queue_has_only_jobs_that_have_not_started(self):
        states = ("pending", "running", "verifying_outputs", "outputs_missing", "done", "failed", "cancelled")
        rows = queue_rows({"tasks": {state: {"state": state} for state in states}}, {}, Adapter({}, {}), 0.0)
        self.assertEqual([r["name"] for r in rows], ["pending"])


class PanelDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = P.make_server(["--demo", "--bind", "127.0.0.1", "--port", "0"])
        cls.port = cls.srv.server_port
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.t = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.t.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def _get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read()

    def _post(self, path, obj, headers=None):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(obj).encode(),
            method="POST",
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())

    def test_a_bad_number_in_the_address_gets_an_answer(self):
        for path in ("/api/snapshot?offset=x", "/api/trends?width=wide", "/api/timeline?begin=yesterday"):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self._get(path)
            self.assertEqual(e.exception.code, 400, path)
            self.assertIn("error", json.loads(e.exception.read()))

    def test_index_config_and_bilingual_demo_assets_served(self):
        st, ct, body = self._get("/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", ct)
        self.assertIn(b"dynamic-cluster-theme", body)
        self.assertIn(b"activeLineInfo", body)
        self.assertIn(b"data-legend-line", body)
        self.assertIn(b"/static/i18n-runtime.js", body)
        self.assertIn(b"/static/demo-bar.js", body)
        self.assertIn(b"/static/polish.css", body)

        for asset, want_ct in (
            ("/static/i18n-runtime.js", "javascript"),
            ("/static/demo-bar.js", "javascript"),
            ("/static/polish.css", "css"),
        ):
            st_a, ct_a, raw_a = self._get(asset)
            self.assertEqual(st_a, 200, asset)
            self.assertIn(want_ct, ct_a)
            self.assertGreater(len(raw_a), 500)

        st2, ct2, cfg_js = self._get("/api/config.js")
        self.assertEqual(st2, 200)
        self.assertIn("text/javascript", ct2)
        self.assertTrue(cfg_js.startswith(b"window.__DASH_CONFIG="))
        cfg = json.loads(cfg_js[len(b"window.__DASH_CONFIG="):-1])
        self.assertTrue(cfg["demo"])
        self.assertEqual(cfg["order"], ["workstation", "gpu-node-a", "gpu-node-b", "cloud-pool"])
        self.assertIn("zh", cfg["i18n"])

    def test_live_snapshot_trends_kpi_and_timeline_endpoints(self):
        for ep in (
            "/api/live",
            "/api/live-gpu",
            "/api/snapshot",
            "/api/policy",
            "/api/kpi-history?range=6h",
            "/api/trends?range=6h&metric=gpu",
            "/api/history?range=30m",
            "/api/timeline?range=6h",
            "/api/core",
        ):
            st, _, raw = self._get(ep)
            self.assertEqual(st, 200, ep)
            data = json.loads(raw)
            self.assertIsInstance(data, dict, ep)

        snap = json.loads(self._get("/api/snapshot")[2])
        self.assertGreaterEqual(len(snap["machines"]), 4)
        self.assertGreaterEqual(snap["queue_page"]["total"], 8)

        tl = json.loads(self._get("/api/timeline?range=6h")[2])
        self.assertGreaterEqual(len(tl["lanes"]), 10)

    def test_demo_scenarios_run_real_solver_and_mutate_state(self):
        # 1. Storm invokes real x-kernel solver
        st, res = self._post("/api/demo/action", {"action": "storm"})
        self.assertEqual(st, 200)
        self.assertTrue(res["ok"])
        self.assertEqual(res["mode"], "storm")
        self.assertGreater(res["solve_ms"], 0.0)
        self.assertIn("x-kernel solved 18 mixed jobs", res["banner"]["en"])
        self.assertIn("x-kernel", res["banner"]["zh"])
        snap_storm = json.loads(self._get("/api/snapshot")[2])
        self.assertGreaterEqual(snap_storm["queue_page"]["total"], 16)

        # 2. 4m Waste Guard pauses 6 queued siblings & raises critical alert
        _, res_g = self._post("/api/demo/action", {"action": "guard"})
        self.assertEqual(res_g["mode"], "guard")
        snap_g = json.loads(self._get("/api/snapshot")[2])
        self.assertTrue(any(a.get("key") == "guard-bad-decode" for a in snap_g["alerts"]))

        # 3. perf_kit fix clears alert & resumes
        _, res_f = self._post("/api/demo/action", {"action": "fix"})
        self.assertEqual(res_f["mode"], "fixed")
        snap_f = json.loads(self._get("/api/snapshot")[2])
        self.assertFalse(any(a.get("key") == "guard-bad-decode" for a in snap_f["alerts"]))

        # 4. Lend marks A800 GPU 6 lent
        _, res_l = self._post("/api/demo/action", {"action": "lend"})
        self.assertEqual(res_l["mode"], "lend")
        pol = json.loads(self._get("/api/policy")[2])
        self.assertEqual(pol["policy"]["gpu_access"]["gpu-node-a"]["6"]["state"], "lent")

        # 5. Reset returns clean baseline
        _, res_r = self._post("/api/demo/action", {"action": "reset"})
        self.assertEqual(res_r["mode"], "baseline")

    def test_interactive_policy_dry_run_and_apply(self):
        tok = json.loads(self._get("/api/write-token")[2])["token"]
        _, res = self._post(
            "/api/policy/apply",
            {
                "dry_run": False,
                "gpu_access_request": {
                    "changes": [{"machine": "gpu-node-a", "gpu": "6", "state": "lent", "note": "demo-test"}]
                },
            },
            headers={"Origin": self.base, "X-Policy-Token": tok},
        )
        self.assertEqual(res["dry_run"], False)
        self.assertGreater(res["revision"], 12)
        pol = json.loads(self._get("/api/policy")[2])
        self.assertEqual(pol["policy"]["gpu_access"]["gpu-node-a"]["6"]["state"], "lent")
        # Reset back to baseline for order independence
        self._post("/api/demo/action", {"action": "reset"})

    def test_http11_keepalive_etag_and_immutable_assets(self):
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
            r1 = conn.getresponse()
            body1 = r1.read()
            fd1 = conn.sock.fileno()
            etag = r1.getheader("ETag")
            self.assertEqual(r1.status, 200)
            self.assertTrue(etag)
            self.assertIn(b"window.__DASH_CONFIG=", body1 if r1.getheader("Content-Encoding") != "gzip" else __import__("gzip").decompress(body1))

            # Second GET on the exact same persistent HTTP/1.1 TCP connection returns 304 (0 bytes)
            conn.request("GET", "/", headers={"If-None-Match": etag})
            r2 = conn.getresponse()
            body2 = r2.read()
            self.assertEqual(r2.status, 304)
            self.assertEqual(body2, b"")
            self.assertEqual(conn.sock.fileno(), fd1)

            # Versioned static asset gets immutable Cache-Control + ETag 304
            conn.request("GET", "/static/polish.css?v=test123")
            r3 = conn.getresponse()
            r3.read()
            self.assertEqual(r3.status, 200)
            self.assertIn("immutable", r3.getheader("Cache-Control", ""))
            self.assertEqual(conn.sock.fileno(), fd1)
        finally:
            conn.close()

    def test_backlog_batch_machine_history_preloaded_css_and_sse_baseline(self):
        import socket as _sock
        self.assertGreaterEqual(P.FastThreadingHTTPServer.request_queue_size, 128)
        code, hdrs, body = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn(b'/api/trends?asset=trend-chart.css&v=', body)

        code, _, raw = self._get("/api/machine-history?host=all&range=1h")
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertEqual(data["host"], "all")
        self.assertIsInstance(data.get("hosts"), dict)

        with _sock.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"GET /api/dashboard-events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            s.settimeout(1.4)
            buf = b""
            try:
                while True:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
            except _sock.timeout:
                pass
        self.assertIn(b"200 OK", buf)
        self.assertIn(b"retry: 1000", buf)
        self.assertNotIn(b"event: changed", buf)

    def test_demo_clean_sigint_shutdown_no_traceback(self):
        import signal
        import socket as _sock
        import subprocess
        import sys
        import time

        with _sock.socket() as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]

        proc = subprocess.Popen(
            [sys.executable, "-m", "x_sched", "demo", "--port", str(free_port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            ready = False
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{free_port}/", timeout=1) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.15)
            self.assertTrue(ready, "x-sched demo did not become ready")
            proc.send_signal(signal.SIGINT)
            out, _ = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 0, msg=f"rc={proc.returncode}\n{out}")
            self.assertNotIn("Traceback", out)
            self.assertNotIn("KeyboardInterrupt", out)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    unittest.main()
