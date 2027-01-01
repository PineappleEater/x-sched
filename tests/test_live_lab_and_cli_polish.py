"""Live demo lab (emulated GPUs on real Hub/agents), and human-friendly CLI output."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched import cli as xcli
from x_sched.client import hub_api
from x_sched.cluster import cluster_json
from x_sched.kernel import job_env
from x_sched.lab import live, sim_job
from x_sched.panel.history import History


class LiveLabTests(unittest.TestCase):
    def setUp(self):
        cluster_json.reset_profile_cache()

    def tearDown(self):
        cluster_json.reset_profile_cache()

    def test_build_lab_renders_emulated_nodes_and_dashboard_config(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "lab"
            live.build_lab(root, port=18997, panel_port=8897, speed=2.0)
            state = root / "state"
            ag = json.loads((state / "agent-gpu-node-a.json").read_text(encoding="utf-8"))
            self.assertEqual(len(ag["gpus"]), 8)
            self.assertEqual(ag["gpus"]["7"]["tier"], "80g")
            self.assertTrue(ag["gpu_source"].startswith("statusfile:"))
            self.assertEqual(ag["env"]["XS_LAB_DIR"], str(root))
            self.assertEqual(ag["env"]["XS_LAB_SPEED"], "2.0")
            self.assertEqual(ag["cpu_phys"], 128)
            self.assertEqual(ag["host_override"]["mem_total_gb"], 1024)
            dash = json.loads((state / "dashboard.config.json").read_text(encoding="utf-8"))
            self.assertEqual(dash["order"], ["workstation", "gpu-node-a", "gpu-node-b", "gpu-node-c"])
            self.assertEqual(dash["machines"]["gpu-node-a"]["subtitle"], "8× A800 80G · 128 cores · 1024 GB RAM")
            self.assertEqual({ln["id"]: ln["name"] for ln in dash["lines"]}["nlp"], "NLP")
            self.assertTrue((root / "work" / "train.py").is_file())
            shim = root / "bin" / "x-sched"
            job_env.remember(state / "agent-env.json", {})
            shown = subprocess.run([shim, "run", "--dry-run", "-n", "j", "--", "env"], cwd=td, env={"PATH": os.environ["PATH"], "HOME": td, "XK_STATE_DIR": str(state)},
                                   capture_output=True, text=True, timeout=60)
            self.assertIn("Dry run: 1 task", shown.stdout)
            self.assertNotIn("does not get", shown.stdout + shown.stderr)

    def test_gpu_emulator_aggregates_jobs_and_colleagues(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sim = root / "gpu-sim" / "gpu-node-a"
            sim.mkdir(parents=True)
            (sim / "1.json").write_text(json.dumps({"ts": 9e12, "pid": os.getpid(), "gpus": {"2": {"mem_mib": 40960, "util": 90}}}))
            (sim / "2.json").write_text(json.dumps({"ts": 9e12, "pid": 2 ** 22 + 12345, "gpus": {"3": {"mem_mib": 1000, "util": 50}}}))
            emu = live.GpuEmulator(root)
            emu.tick()
            st = json.loads((root / "gpu" / "gpu-node-a.json").read_text(encoding="utf-8"))
            self.assertTrue(st["ok"])
            self.assertAlmostEqual(st["gpus"]["2"]["mem_used_mib"], 40960 + 420, delta=1)
            self.assertLessEqual(st["gpus"]["2"]["util_pct"], 100)
            self.assertAlmostEqual(st["gpus"]["0"]["external_mib"], 61.4 * 1024, delta=61.4 * 1024 * 0.02)
            self.assertEqual(st["gpus"]["3"]["mem_used_mib"], 12.0)        # dead process report was dropped (idle driver baseline)
            self.assertFalse((sim / "2.json").exists())

    def test_sim_job_writes_progress_logs_and_clears_gpu_report(self):
        with tempfile.TemporaryDirectory() as td:
            prog = Path(td) / "progress.json"
            env = {"XP_JOB": "unit-train", "XP_MACHINE": "gpu-node-b", "CUDA_VISIBLE_DEVICES": "1", "XP_GPU_GIB": "10",
                   "JOB_PROGRESS": str(prog), "XS_LAB_DIR": td, "XS_LAB_SPEED": "1"}
            buf = io.StringIO()
            with mock.patch.dict(os.environ, env), redirect_stdout(buf):
                rc = sim_job.main("train", ["--minutes", "0.04", "--epochs", "1"])
            self.assertEqual(rc, 0)
            p = json.loads(prog.read_text(encoding="utf-8"))
            self.assertEqual(p["done"], p["total"])
            self.assertEqual(p["stage"], "train")
            self.assertIn("saved checkpoint", buf.getvalue())
            self.assertEqual(list((Path(td) / "gpu-sim" / "gpu-node-b").glob("*.json")), [])

    def test_catalog_translates_to_cli_arguments(self):
        cat = {j["name"]: j for j in live.catalog()}
        a = live.run_args(cat["qwen2.5-7b-sft"])
        self.assertEqual(a[:5], ["run", "-n", "qwen2.5-7b-sft", "--line", "nlp"])
        self.assertIn("--gpus", a)
        self.assertEqual(a[a.index("--") + 1:], ["python", "train.py", "--model", "qwen2.5-7b", "--epochs", "2"])
        self.assertIn("--cpu-only", live.run_args(cat["tokenize-c4-shard07"]))
        dag = live.run_args(cat["eval-llama3-after-s0"], "-v2")
        self.assertIn("--after", dag)
        self.assertEqual(dag[dag.index("--after") + 1], "llama3-8b-lora-s0-v2")

    def test_the_lab_starts_with_an_invented_past(self):
        with tempfile.TemporaryDirectory() as td:
            root, now = Path(td) / "lab", time.time()
            n_jobs = live.seed_history(root, hours=6)
            hist = History(str(root / "state" / "panel-history.sqlite"))
            self.addCleanup(hist.db.close)
            recent = hist.frames(now - 1800, now)
            self.assertEqual(set(recent), set(live.NODES))
            self.assertGreater(len(recent["gpu-node-a"]), 150)
            jobs = hist.jobs(now - 6 * 3600, now)
            self.assertEqual(len(jobs), n_jobs)
            self.assertGreater(n_jobs, 30)
            self.assertTrue(any(gpu is None for _, gpu, *_ in jobs), "jobs without a GPU have a lane too")
            day = hist.frames(now - 5 * 3600, now)["gpu-node-a"]
            self.assertTrue(any(row["cpu_own"] > 0 for row in day))
            for gpu in day[len(day) // 2]["gpus"]:
                self.assertLessEqual(gpu["own"] + gpu["other"], gpu["total"])


class CliHumanOutputTests(unittest.TestCase):
    SNAP = {
        "tasks": {"big-run": {"state": "pending", "gpu_gib": 40.0, "cpu": 4, "line": "nlp"},
                  "ddp-run": {"state": "running", "gpu_gib": 70.0, "cpu": 8, "line": "nlp", "submit_ts": 1.0}},
        "attempts": {"ddp-run~1": {"task": "ddp-run", "host": "gpu-node-b", "slot": "gpu-node-b/0", "state": "running",
                                   "dispatched_ts": 2.0, "started_ts": 2.0, "slots": ["gpu-node-b/0", "gpu-node-b/1"]}},
    }
    WHY = {"task": "big-run", "state": "pending", "ready": True, "hosts": [
        {"host": "gpu-node-a", "reason": "", "slots": ["gpu-node-a/0: state down", "gpu-node-a/2: card has 1 heavy job(s)"], "queue_s": 1500.0},
        {"host": "workstation", "reason": "card limit 30.0 GiB < request 40.0 GiB"},
    ]}

    def _get(self, path, *a, **k):
        if path.startswith("/v1/why/ddp-run"):
            return {"task": "ddp-run", "state": "running", "hosts": []}
        if path.startswith("/v1/why/"):
            return dict(self.WHY)
        if path == "/v1/snapshot":
            return json.loads(json.dumps(self.SNAP))
        if path.startswith("/v1/task/"):
            name = path.rsplit("/", 1)[1]
            return {"task": dict(self.SNAP["tasks"][name], id=name), "attempts": [dict(a, id=i) for i, a in self.SNAP["attempts"].items() if a["task"] == name]}
        if path == "/v1/telemetry":
            return {"hosts": {"gpu-node-b": {"progress": {"ddp-run": {"done": 500, "total": 1000, "ts": 200.0, "t0": 100.0, "stage": "train"}}}}}
        raise AssertionError(path)

    def test_why_pending_explains_each_host_in_plain_text(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "1"}), redirect_stdout(buf):
            rc = xcli.main(["why", "big-run"])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("big-run  pending  40 GiB VRAM · 4 CPU · line nlp", out)
        self.assertIn("gpu-node-a   card has 1 heavy job(s) (1 more GPU is not free either); a GPU frees in ~25m", out)
        self.assertIn("✗ workstation  GPUs too small (30 GiB usable < 40 GiB requested)", out)
        self.assertIn("earliest start ~25m", out)
        self.assertNotIn("\033[", out)

    def test_why_running_shows_slot_and_progress(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "1"}), redirect_stdout(buf):
            xcli.main(["why", "ddp-run"])
        self.assertIn("placed on gpu-node-b/0", buf.getvalue())
        self.assertIn("50%", buf.getvalue())
        self.assertIn("ETA 2m", buf.getvalue())

    def test_ps_shows_gang_slots_and_colors_only_when_forced(self):
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "", "FORCE_COLOR": ""}), redirect_stdout(buf):
            xcli.main(["ps"])
        self.assertIn("gpu-node-b/0,1", buf.getvalue())
        self.assertNotIn("\033[", buf.getvalue())
        buf = io.StringIO()
        with mock.patch.object(hub_api, "get", side_effect=self._get), mock.patch.dict(os.environ, {"NO_COLOR": "", "FORCE_COLOR": "1"}), redirect_stdout(buf):
            xcli.main(["ps"])
        self.assertIn("\033[32m", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
