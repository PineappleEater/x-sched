"""Kernel regression tests for quota-group fast release, drain metadata, orphan hold pruning, D-state scan, submit lints, resumable transfer & Drive fallback."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TESTS_DIR)
KERNEL_DIR = os.path.join(ROOT_DIR, "x_sched", "kernel")
for _p in (KERNEL_DIR, ROOT_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agent as A  # noqa: E402
import hub as H  # noqa: E402
import relay as R  # noqa: E402
import resumable_transfer as RT  # noqa: E402
import solver as S  # noqa: E402
from schema import HostV, Req, RunV, SlotV, Snapshot, TaskV  # noqa: E402

FAKE_RCLONE = r'''#!/bin/bash
args=(); while [ $# -gt 0 ]; do case "$1" in --config) shift 2;; -*) shift;; *) args+=("$1"); shift;; esac; done
op=${args[0]}; p=${args[1]#*:}
case "$op" in
  rcat) mkdir -p "$(dirname "$FAKE_DRIVE/$p")"; cat > "$FAKE_DRIVE/$p";;
  cat) cat "$FAKE_DRIVE/$p";;
  deletefile) rm -f "$FAKE_DRIVE/$p";;
  about) exit 0;;
esac
'''


class _LocalRunner(R.Runner):
    ssh_pace_s = 0.0

    def argv(self, alias, cmd='bash -s'):
        return ['bash', '-c', cmd]


class KernelRetroClosureTests(unittest.TestCase):
    def test_quota_group_fast_release_when_waiter_blocked(self):
        now = 10_000.0
        hosts = {
            "cluster-a": HostV("cluster-a", "pool:cluster-a", 128.0, 256.0, False, frozenset(), frozenset({"pool:cluster-a"})),
            "cluster-h200": HostV("cluster-h200", "pool:cluster-h200", 128.0, 512.0, False, frozenset(), frozenset({"pool:cluster-h200"})),
        }
        slots = [
            SlotV("cluster-a/0", "cluster-a", 0, "4090d", 48.0, "up", 1.0, 20.0, "qgrp", now - 95.0, 600.0),
            *[SlotV(f"cluster-a/{i}", "cluster-a", i, "4090d", 48.0, "up", 1.0, 20.0, "qgrp", None, 600.0) for i in range(1, 5)],
            SlotV("cluster-h200/0", "cluster-h200", 0, "h200", 141.0, "acquirable", 1.0, 30.0, "qgrp", None, 600.0),
            SlotV("cluster-h200/1", "cluster-h200", 1, "h200", 141.0, "up", 1.0, 30.0, "qgrp", None, 600.0),
        ]
        running = tuple(
            [RunV(f"r{i}", f"j{i}", f"cluster-a/{i}", "cluster-a", "alpha", 50, Req(24.0, 0.8, 4.0, 8.0), now - 300, 1800.0, False, False, False, None)
             for i in range(1, 5)]
            + [RunV("rh", "jh", "cluster-h200/1", "cluster-h200", "alpha", 50, Req(90.0, 0.9, 8.0, 16.0), now - 300, 1800.0, False, False, False, None)]
        )
        waiter = TaskV(
            "big-eval-s1", "alpha", 20,
            Req(92.0, 0.9, 8.0, 32.0), now - 600,
            pools=frozenset({"pool:cluster-h200"}), est_s=1800.0,
            family="big-eval", kind="eval",
        )
        snap_wait = Snapshot(hosts=hosts, slots=tuple(slots), running=running, tasks=(waiter,), quotas={"qgrp": 6})
        rels = [d for d in S.solve(snap_wait, now) if d.kind == "release"]
        self.assertEqual(len(rels), 1)
        self.assertEqual(rels[0].slot, "cluster-a/0")
        self.assertIn("quota qgrp waiter", rels[0].reason)

        snap_calm = Snapshot(hosts=hosts, slots=tuple(slots), running=running, tasks=(), quotas={"qgrp": 6})
        self.assertEqual([d for d in S.solve(snap_calm, now) if d.kind == "release"], [])

    def test_hub_orphan_hold_prune_policy_since_and_submit_lints(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "keys": {},
                "db": os.path.join(td, "hub.db"),
                "hold_file": os.path.join(td, "family_hold.json"),
                "policy": os.path.join(td, "policy.json"),
                "code_dir": os.path.join(td, "code"),
                "hold_orphan_ttl_s": 1800,
                "pools": {"pool:a": {"ssh": "host-a"}, "pool:b": {"ssh": "host-b"}},
            }
            hub = H.Hub(cfg, td)
            self.addCleanup(hub.db.con.close)
            hub.op_policy({
                "max_cards": {"host-a": 4},
                "max_cards_meta": {
                    "host-a": {
                        "owner": "alpha",
                        "drain": True,
                        "reason": "maintenance drain window",
                        "expires": "2099-01-01T00:00:00+08:00",
                    }
                },
            })
            md = hub.policy["machines"]["host-a"]
            self.assertEqual(md["max_cards"], 4)
            self.assertIn("max_cards_since", md)
            self.assertTrue(md["max_cards_meta"]["drain"])

            now = 5000.0
            res = hub.op_submit([
                {"name": "up-s1", "script": "echo ok", "header": {"line": "alpha", "pools": ["pool:a"], "pin_reason": "sealed_data", "outputs": ["out/a"]}},
                {"name": "down-s1", "script": "echo ok", "header": {"line": "alpha", "after": ["up-s1"]}},
            ], now)
            self.assertIn("LINT_AFTER_POOL_OR_NEEDS", (res.get("warnings") or {}).get("down-s1", ""))

            hub.fam_hold["down"] = {"since": now, "reason": "IMPORT_ERR: missing", "n": 2, "line": "alpha", "kind": "import"}
            hub.op_cancel("down-s1", now + 1)
            self.assertNotIn("down", hub.fam_hold)

    def test_d_state_scan_and_resumable_transfer_and_drive_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            hz = int(os.sysconf("SC_CLK_TCK") or 100)
            uptime_s = 10 * 86400.0
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s} 0.0\n")
            pdir = os.path.join(td, "12345")
            os.makedirs(pdir)
            ticks = int(2 * 86400 * hz)
            rest = ["D", "1", "12345", "12345"] + ["0"] * 15 + [str(ticks), "0", "0"]
            with open(os.path.join(pdir, "stat"), "w", encoding="utf-8") as fh:
                fh.write(f"12345 (python3) {' '.join(rest)}\n")
            with open(os.path.join(pdir, "wchan"), "w", encoding="utf-8") as fh:
                fh.write("rpc_wait_bit_killable\n")
            ag = A.Agent.__new__(A.Agent)
            ag.cfg = {"d_zombie_min_age_s": 86400.0}
            self.assertEqual(ag.scan_d_zombies({}, proc=td), [])
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s + 30.0} 0.0\n")
            self.assertEqual(ag.scan_d_zombies({}, proc=td), [])
            with open(os.path.join(td, "uptime"), "w", encoding="utf-8") as fh:
                fh.write(f"{uptime_s + 65.0} 0.0\n")
            zs = ag.scan_d_zombies({}, proc=td)
            self.assertEqual(len(zs), 1)
            self.assertEqual(zs[0]["pid"], 12345)

        payload = os.urandom(300 * 1024)
        with tempfile.TemporaryDirectory() as td2:
            rhome = os.path.join(td2, "home")
            os.makedirs(rhome)
            state = {"n": 0}

            def flaky(_h, script, stdin_bytes=None, timeout=60):
                env = dict(os.environ, HOME=rhome)
                if stdin_bytes is not None:
                    state["n"] += 1
                    if state["n"] == 1:
                        lines = [ln for ln in script.splitlines() if ln.startswith(("mkdir ", "cat >", "cat >>"))]
                        subprocess.run(["bash", "-c", "\n".join(lines)], input=stdin_bytes[:150 * 1024], env=env, check=True)
                        return subprocess.CompletedProcess(["ssh"], 255, b"", b"Connection closed by remote proxy")
                return subprocess.run(["bash", "-c", script], input=stdin_bytes, capture_output=True, env=env, timeout=timeout)

            up = RT.push_bytes_resumable(payload, "node-a", "~/mirror/sync.bundle", prefer_rsync=False, ssh_run=flaky)
            self.assertTrue(up["ok"], up)
            self.assertEqual(up["resumed_from"], 150 * 1024)
            with open(os.path.join(rhome, "mirror", "sync.bundle"), "rb") as _bf:
                self.assertEqual(hashlib.sha256(_bf.read()).hexdigest(), hashlib.sha256(payload).hexdigest())

        with tempfile.TemporaryDirectory() as td3:
            drive_dir = os.path.join(td3, "drive")
            os.makedirs(drive_dir)
            os.environ["FAKE_DRIVE"] = drive_dir
            dirs = {
                "pool:a": {"work": os.path.join(td3, "a", "work"), "data": os.path.join(td3, "a", "data")},
                "pool:b": {"work": os.path.join(td3, "b", "work"), "data": os.path.join(td3, "b", "data")},
            }
            for d in dirs.values():
                os.makedirs(os.path.join(d["work"], "d"), exist_ok=True)
                os.makedirs(d["data"], exist_ok=True)
            with open(os.path.join(dirs["pool:a"]["work"], "d", "x.txt"), "w", encoding="utf-8") as fh:
                fh.write("ok-fallback")
            good_rclone = os.path.join(td3, "rclone")
            with open(good_rclone, "w", encoding="utf-8") as fh:
                fh.write(FAKE_RCLONE)
            os.chmod(good_rclone, 0o755)
            bad_rclone = os.path.join(td3, "bad_rclone")
            with open(bad_rclone, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/bash\necho 'proxyconnect tcp: Connection refused' >&2\nexit 255\n")
            os.chmod(bad_rclone, 0o755)
            conf = os.path.join(td3, "tok.conf")
            exp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 3000)) + ".000000+08:00"
            with open(conf, "w", encoding="utf-8") as fh:
                fh.write("[gdrive-own]\ntype = drive\ntoken = " + json.dumps({"access_token": "AT", "expiry": exp}) + "\n")
            cfg = {
                "pools": {"pool:a": {"ssh": "ha"}, "pool:b": {"ssh": "hb"}},
                "relay": {
                    "enabled": True, "inline": True,
                    "agent_configs": os.path.join(td3, "none"),
                    "pool_dirs": dirs,
                    "rclone": good_rclone, "rclone_conf": conf, "drive_hub": True,
                    "drive_ephemeral": {
                        "pool:a": {"rclone": bad_rclone, "conf": os.path.join(td3, "ea.conf")},
                        "pool:b": {"rclone": good_rclone, "conf": os.path.join(td3, "eb.conf")},
                    },
                },
            }
            done = []
            rl = R.Relay(cfg, deliver=done.append, runner=_LocalRunner())
            sha = rl.measure("pool:a", [("0", "work", ["d"])])["0"]["sha"]
            rl.submit(dict(kind="copy", key=("copy", "w", "pool:b"), aid="w", src="pool:a", dst="pool:b", root="work", rels=["d"], sha=sha))
            rl.pump()
            self.assertEqual(len(done), 1)
            self.assertTrue(done[0]["result"]["ok"], done[0]["result"])
            with open(os.path.join(dirs["pool:b"]["work"], "d", "x.txt"), encoding="utf-8") as fh:
                self.assertEqual(fh.read(), "ok-fallback")


if __name__ == "__main__":
    unittest.main()
