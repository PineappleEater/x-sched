#!/usr/bin/env python3
"""Tests for artifact-locality inheritance, /v1/health probe, 3-tier paired_slowdown, CPU soft-calibration, and resumable Drive downloads."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
import shutil
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "x_sched" / "kernel"), str(ROOT / "x_sched" / "gates"), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hub as H
import resumable_transfer as rt
import runstats
import solver
from schema import Artifact, HostV, Req, RunV, SlotV, Snapshot, Task, TaskV
from test_portable import Base as PortableBase, FakeSSH


class ArtifactLocalityAndHealthTests(PortableBase):
    def test_after_child_inherits_declared_parent_outputs(self):
        parent = self.submit("parent-train", "#!/bin/bash\n# line=rl\n# outputs=ng/ck/m1/best.pt\ntrue\n")
        parent.state = "done"
        self.hub.done_host[parent.id] = "b"
        art = Artifact("work:" + parent.id, "deadbeef", 1024, "normal", "work", None, rels=["ng/ck/m1/best.pt"], root="work", ts=self.now)
        self.hub.artifacts[art.id] = art
        self.hub.replicas[art.id] = {"pool:b": "$XP_WORK"}

        child = self.submit("child-eval", "#!/bin/bash\n# line=rl\n# after=parent-train\necho eval\n")
        snap = self.hub.build_snapshot(self.now + 5)
        tv = next(x for x in snap.tasks if x.id == child.id)
        self.assertIn("work:parent-train", tv.artifacts_in)
        self.assertIn("pool:b", tv.prefer)

        exempt = self.submit("child-exempt", "#!/bin/bash\n# line=rl\n# after=parent-train\n# inherit_after_outputs=0\necho notify\n")
        snap2 = self.hub.build_snapshot(self.now + 6)
        tv2 = next(x for x in snap2.tasks if x.id == exempt.id)
        self.assertNotIn("work:parent-train", tv2.artifacts_in)

    def test_health_endpoint_200_and_503_when_loop_stalled(self):
        srv = H._ReusableHTTPServer(("127.0.0.1", 0), H.make_handler(self.hub))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            self.hub.last_loop_ts = H.time.time()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode())
                self.assertTrue(body["ok"])

            self.hub.last_loop_ts = H.time.time() - 300
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/health", timeout=3)
            self.assertEqual(ctx.exception.code, 503)
        finally:
            srv.shutdown()
            srv.server_close()


class CoarseSlowdownAndCpuCalibrationTests(PortableBase):
    def test_runstats_and_solver_three_tier_fallback_and_multi_peer(self):
        tasks, attempts, tiers = {}, [], {"node-a/0": "80g"}
        t0 = 1000.0
        for idx, subj in enumerate((10, 11)):
            tid = f"t-solo-{subj}"
            tasks[tid] = dict(
                id=tid, line="vision", family=f"vision-ds-subject{subj}-gpu", fkey=f"vision-ds-subject{subj}-gpu",
                fam=runstats.calib_key(f"vision-ds-subject{subj}-gpu"), kind="eval", gpu_gib=8.0,
            )
            attempts.append(dict(
                id=f"a-solo-{subj}", task=tid, host="node-a", slot="node-a/0", state="done", rc=0,
                started=t0 + idx * 500, finished=t0 + idx * 500 + 100, dur=100.0, vram=6.0, cpu=1.1, ram=4.0,
            ))
        for k, (s1, s2) in enumerate(((12, 13), (14, 15))):
            base = t0 + 2000 + k * 500
            for subj in (s1, s2):
                tid = f"t-pair-{subj}"
                tasks[tid] = dict(
                    id=tid, line="vision", family=f"vision-ds-subject{subj}-gpu", fkey=f"vision-ds-subject{subj}-gpu",
                    fam=runstats.calib_key(f"vision-ds-subject{subj}-gpu"), kind="eval", gpu_gib=8.0,
                )
                attempts.append(dict(
                    id=f"a-pair-{subj}", task=tid, host="node-a", slot="node-a/0", state="done", rc=0,
                    started=base, finished=base + 140, dur=140.0, vram=6.0, cpu=1.2, ram=4.0,
                ))

        stats = runstats.build_stats(tasks, attempts, [], tiers, {}, [], [], now=t0 + 5000)
        ps = stats["paired_slowdown_fallback"]
        ck = runstats.calib_key("vision-ds-subject99-gpu")
        self.assertAlmostEqual(ps["80g"]["_coarse"][ck][ck], 1.4, places=2)
        self.assertAlmostEqual(ps["80g"]["_kind"]["eval"]["eval"], 1.4, places=2)
        self.assertGreater(stats["coarse"][ck]["cpu_avg_p95"], 1.0)

        host = HostV("h", "pool:h", 32.0, 128.0, False, frozenset(), frozenset({"pool:h"}))
        slot = SlotV("h/0", "h", "0", "80g", 80.0, "pool:h", "up")
        r1 = RunV(id="a1", task="t1", slot="h/0", host="h", line="vision", priority=5,
                  D=Req(8.0, 0.5, 4.0, 8.0), started_ts=0.0, est_s=100.0,
                  family="vision-ds-subject21-gpu", kind="eval")
        r2 = RunV(id="a2", task="t2", slot="h/0", host="h", line="vision", priority=5,
                  D=Req(8.0, 0.5, 4.0, 8.0), started_ts=0.0, est_s=100.0,
                  family="other-new-family", kind="train-small")
        t_new = TaskV(id="t-new", line="vision", priority=5, req=Req(8.0, 0.5, 4.0, 8.0),
                      submit_ts=0.0, est_s=100.0, family="vision-ds-subject99-gpu", kind="eval")
        ps_map = {"80g": {"_coarse": {ck: {ck: 1.35}}, "_kind": {"eval": {"train-small": 1.25}}}}
        st = solver._Round(Snapshot(hosts={"h": host}, slots=(slot,), running=(r1, r2), tasks=(t_new,), paired_slowdown=ps_map), 10.0)
        self.assertAlmostEqual(st._sharing_factor(t_new, slot, 0.8), 1.60, places=3)

    def test_hub_coarse_fallback_and_cpu_soft_calibration(self):
        ck = H.calib_key("vision-ds-subject99-gpu")
        self.hub._runstats_cache = (
            self.now,
            {
                "families": {},
                "coarse": {ck: {"n_done": 5, "dur_s": {"p50": 600.0}, "vram_gib": {"p95": 4.0, "n": 5}, "cpu_avg_p95": 1.1, "cpu_n": 5}},
                "paired_slowdown": {},
            },
        )
        t = Task(id="t-ds-99", line="rl", family="vision-ds-subject99-gpu", req=Req(8.0, 0.0, 16.0, 16.0), est_s=3600.0, script="#!/bin/bash\necho ok\n", hdr=dict(kind="eval"), state="pending")
        self.hub.tasks[t.id] = t
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == "t-ds-99")
        self.assertEqual(tv.est_s, 600.0)
        self.assertEqual(tv.req.cpu, 2.0)

    def test_resume_drive_download_from_partial_offset(self):
        with tempfile.TemporaryDirectory() as td:
            payload = (b"0123456789abcdef" * 4096)
            sha = hashlib.sha256(payload).hexdigest()
            src_file = os.path.join(td, "archive.tar.zst")
            with open(src_file, "wb") as fh:
                fh.write(payload)
            part_file = os.path.join(td, "dst.part")
            with open(part_file, "wb") as fh:
                fh.write(payload[:20000])
            fake_rclone = os.path.join(td, "rclone")
            with open(fake_rclone, "w", encoding="utf-8") as fh:
                fh.write(
                    "#!/usr/bin/env python3\nimport sys\nargs = sys.argv[1:]\n"
                    "off = int(args[args.index('--offset') + 1]) if '--offset' in args else 0\n"
                    f"sys.stdout.buffer.write(open({src_file!r}, 'rb').read()[off:])\n"
                )
            os.chmod(fake_rclone, 0o755)
            fake_conf = os.path.join(td, "r.conf")
            open(fake_conf, "w").close()
            rc, sent, _, err = rt.resume_drive_download(
                FakeSSH(), local_rclone=f"{fake_rclone} --config {fake_conf}",
                remote="cloud:data/test.tar.zst", dst_alias="host-b",
                part=part_file, size=len(payload), sha=sha, bps=0, timeout=30,
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(sent, len(payload) - 20000)
            self.assertEqual(open(part_file, "rb").read(), payload)

    def test_agent_wsl_forbids_bwrap_netns_and_wraps_bwrap_path(self):
        import subprocess
        from unittest import mock
        import agent as A

        with tempfile.TemporaryDirectory() as td:
            real_bin = os.path.join(td, "realbin")
            os.makedirs(real_bin)
            fake_bwrap = os.path.join(real_bin, "bwrap")
            Path(fake_bwrap).write_text("#!/bin/sh\nfor a in \"$@\"; do printf '<%s>\\n' \"$a\"; done\n", encoding="utf-8")
            os.chmod(fake_bwrap, 0o755)

            ag = A.Agent.__new__(A.Agent)
            ag.host = "wsl-host"
            ag.work = td
            ag.gpus = {"0": {"total_gib": 24.0, "tier": "24g"}}
            ag.cfg = {"forbid_bwrap_netns": True, "drive_probe": False, "caps": [], "gpu_total_gib": 24.0}
            ag.path = lambda *parts: os.path.join(td, *parts)
            ag.cpu_grant = lambda c: 2.0
            ag.vram_grant = lambda c: 4.0

            with mock.patch("agent.shutil.which", side_effect=lambda x: f"/usr/bin/{x}" if x in ("bwrap", "unshare") else None), \
                 mock.patch("agent.subprocess.run", return_value=mock.Mock(returncode=0)):
                ag.detect_capabilities()
            # forbid_bwrap_netns hosts still advertise bwrap (probed with --share-net) but never netns
            self.assertIn("bwrap", ag.caps)
            self.assertNotIn("netns", ag.caps)

            # The guard re-execs only a real ELF bwrap, so the wrapper itself is exercised only where one exists.
            if sys.platform.startswith("linux") and shutil.which("bwrap"):
                env = ag.job_environment({"name": "j1", "task": "j1", "gpu": "0", "gpu_gib": 4.0, "cpu": 2, "line": "rl"})
                gdir = os.path.join(td, "runtime", "bin")
                run_env = dict(env, PATH=gdir + os.pathsep + real_bin + os.pathsep + os.environ.get("PATH", ""))
                # pass-through needs a real ELF bwrap (the guard refuses to re-exec scripts); only the refusal path is portable
                denied = subprocess.run(["bwrap", "--unshare-net", "--", "true"], env=run_env, capture_output=True, text=True)
                self.assertEqual(denied.returncode, 125, "new network namespaces must be refused on forbid_bwrap_netns hosts")


if __name__ == "__main__":
    unittest.main(verbosity=2)
