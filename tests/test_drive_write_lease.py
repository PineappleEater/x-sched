#!/usr/bin/env python3
"""Regression tests for cluster-wide Drive write lease, HTTP API, Relay tpslimit & 403 backoff."""
from __future__ import annotations

import hashlib
import hmac
import http.server
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "x_sched" / "kernel"
for p in (str(ROOT), str(KERNEL)):
    if p not in sys.path:
        sys.path.insert(0, p)

import hub as H  # noqa: E402
import hub_http as HH  # noqa: E402
import relay as R  # noqa: E402


def _sign(key: bytes, method: str, path: str, body: bytes, ts: str) -> str:
    msg = f"{method}\n{path}\n{ts}\n{hashlib.sha256(body).hexdigest()}".encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


class DriveWriteLeaseTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.key_admin = b"admin-secret-key"
        self.key_node = b"node-a-secret-key"
        ka = os.path.join(self.td, "admin.key")
        kn = os.path.join(self.td, "node-a.key")
        Path(ka).write_bytes(self.key_admin)
        Path(kn).write_bytes(self.key_node)
        cfg = {
            "db": os.path.join(self.td, "hub.db"),
            "keys": {"admin": ka, "node-a": kn},
            "admins": ["admin"],
            "pools_of_host": {"node-a": "pool:a"},
            "drive_write_max": 2,
            "relay": {"enabled": True, "inline": True, "hub_host": "local", "drive_tpslimit": 4, "drive_tpslimit_burst": 8},
        }
        self.hub = H.Hub(cfg, base=self.td)
        self.now = 1_700_000_000.0

    def tearDown(self):
        self._td.cleanup()

    def test_hub_drive_lease_capacity_ttl_release_and_backoff(self):
        r1 = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l1", "holder": "team-a:1", "line": "team-a", "host": "node-a", "what": "ds1", "ttl_s": 120}, self.now)
        self.assertTrue(r1["granted"])
        r2 = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l2", "holder": "team-b:2", "line": "team-b", "host": "node-b", "what": "ds2", "ttl_s": 120}, self.now + 1)
        self.assertTrue(r2["granted"])
        r3 = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l3", "holder": "team-c:3", "line": "team-c", "host": "node-c", "what": "ds3"}, self.now + 2)
        self.assertFalse(r3["granted"])
        self.assertEqual(r3["reason"], "slots_full")

        self.assertTrue(self.hub.op_drive_lease({"action": "renew", "lease_id": "l1", "ttl_s": 200}, self.now + 100)["granted"])
        r3_after = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l3", "holder": "team-c:3", "line": "team-c", "host": "node-c", "what": "ds3"}, self.now + 130)
        self.assertTrue(r3_after["granted"])
        self.assertEqual([h["id"] for h in r3_after["holders"]], ["l1", "l3"])

        self.assertTrue(self.hub.op_drive_lease({"action": "release", "lease_id": "l1"}, self.now + 135)["released"])
        self.assertTrue(self.hub.op_drive_lease({"action": "release", "lease_id": "l3"}, self.now + 135)["released"])
        self.assertEqual(self.hub.drive_lease_snapshot(self.now + 136)["used"], 0)

        bo = self.hub.op_drive_lease({"action": "backoff", "by": "team-a:node-a", "reason": "403 userRateLimitExceeded", "wait_s": 180}, self.now + 140)
        self.assertGreater(bo["backoff_remaining_s"], 170)
        blocked = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l4", "holder": "team-a:4", "line": "team-a", "host": "node-a"}, self.now + 200)
        self.assertFalse(blocked["granted"])
        self.assertEqual(blocked["reason"], "rate_limit_backoff")
        ok_after = self.hub.op_drive_lease({"action": "acquire", "lease_id": "l4", "holder": "team-a:4", "line": "team-a", "host": "node-a"}, self.now + 330)
        self.assertTrue(ok_after["granted"])

    def test_http_drive_lease_endpoints_loopback_and_node_auth(self):
        loop_t = threading.Thread(target=self.hub.loop, daemon=True)
        loop_t.start()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HH.make_handler(self.hub))
        port = srv.server_address[1]
        srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_t.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"http://127.0.0.1:{port}/v1/drive/leases", timeout=3) as resp:
                st0 = json.loads(resp.read().decode())
            self.assertEqual(st0["max_slots"], 2)
            self.assertEqual(st0["used"], 0)

            def post_as(who, key, payload):
                body = json.dumps(payload).encode()
                ts = str(int(time.time()))
                hdrs = {"Content-Type": "application/json", "X-XK-Id": who, "X-XK-Ts": ts, "X-XK-Sig": _sign(key, "POST", "/v1/drive/lease", body, ts)}
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/drive/lease", data=body, headers=hdrs, method="POST")
                with opener.open(req, timeout=3) as r:
                    return json.loads(r.read().decode())

            acq = post_as("node-a", self.key_node, {"action": "acquire", "lease_id": "node-l1", "holder": "team-a:node-a", "line": "team-a", "what": "ds1"})
            self.assertTrue(acq["granted"])
            self.assertEqual(acq["holders"][0]["host"], "node-a")
            rel = post_as("node-a", self.key_node, {"action": "release", "lease_id": "node-l1"})
            self.assertTrue(rel["released"])
            self.assertEqual(rel["used"], 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_relay_drive_push_respects_global_gate_tpslimit_and_reports_403(self):
        calls = []

        class MockRunner:
            def argv(self, host, cmd):
                return [host or "local", cmd]

            def run(self, argv, input=None, timeout=60, env=None):
                calls.append(argv)
                if " cat " in argv[1]:
                    return 1, "", "not found"
                return 1, "", "ERROR : 403 userRateLimitExceeded"

            def pipe(self, src_argv, dst_argv, bps, timeout, src_input=None, env=None):
                calls.append(dst_argv)
                return 1, 0, 0.1, "403 userRateLimitExceeded"

        rate_hits = []
        r = R.Relay(
            {"relay": {"enabled": True, "inline": True, "hub_host": "local", "drive_tpslimit": 4, "drive_tpslimit_burst": 8,
                       "pool_dirs": {"pool:local": {"work": self.td, "ssh": ""}},
                       "local_pools": ["pool:local"]}},
            runner=MockRunner(),
            clock=lambda: self.now,
        )
        r.drive_gate = lambda _now: (True, 2, 0)
        r.on_drive_rate_limit = lambda src, err, now: rate_hits.append((src, err, now))

        res = r.do_drive_push({
            "kind": "drive_push",
            "src": "pool:local",
            "src_base": self.td,
            "rels": ["a.txt"],
            "drive_dir": "phd-data/team-a/runs/2026-12-07/job1",
            "sha": "deadbeef",
        })
        self.assertFalse(res["ok"])
        rcat_cmds = [c[1] for c in calls if "rcat" in c[1]]
        self.assertTrue(rcat_cmds)
        self.assertIn("--tpslimit=4 --tpslimit-burst=8", rcat_cmds[0])
        self.assertEqual(len(rate_hits), 1)
        self.assertIn("userRateLimitExceeded", rate_hits[0][1])

        r.inline = False
        r.pending[("drive_push", "work:j1")] = {"kind": "drive_push", "src": "pool:local", "dst": "pool:drive"}
        r.drive_gate = lambda _now: (True, 2, 2)
        self.assertEqual(r.pump(), 0)
        r.drive_gate = lambda _now: (False, 2, 0)
        self.assertEqual(r.pump(), 0)


if __name__ == "__main__":
    unittest.main()
