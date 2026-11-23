"""End-to-end tests for the Hub-direct Web Panel + synthetic --demo mode + live policy editing."""
import json
import threading
import unittest
import urllib.request

from compute_scheduler.panel import server as P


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

    def test_index_and_config_js_served_cleanly(self):
        st, ct, body = self._get("/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", ct)
        self.assertIn(b"dynamic-cluster-theme", body)

        st2, ct2, cfg_js = self._get("/api/config.js")
        self.assertEqual(st2, 200)
        self.assertIn("text/javascript", ct2)
        self.assertTrue(cfg_js.startswith(b"window.__DASH_CONFIG="))
        cfg = json.loads(cfg_js[len(b"window.__DASH_CONFIG="):-1])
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
        self.assertGreaterEqual(snap["queue_page"]["total"], 10)

        tl = json.loads(self._get("/api/timeline?range=6h")[2])
        self.assertGreaterEqual(len(tl["lanes"]), 10)

    def test_interactive_policy_dry_run_and_apply(self):
        tok = json.loads(self._get("/api/write-token")[2])["token"]
        payload = json.dumps({
            "dry_run": False,
            "gpu_access_request": {
                "changes": [{"machine": "gpu-node-a", "gpu": "6", "state": "lent", "note": "demo-test"}]
            },
        }).encode()
        req = urllib.request.Request(
            self.base + "/api/policy/apply",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Origin": self.base,
                "X-Policy-Token": tok,
            },
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            res = json.loads(r.read())
        self.assertEqual(res["dry_run"], False)
        self.assertGreater(res["revision"], 12)
        pol = json.loads(self._get("/api/policy")[2])
        self.assertEqual(pol["policy"]["gpu_access"]["gpu-node-a"]["6"]["state"], "lent")


if __name__ == "__main__":
    unittest.main()
