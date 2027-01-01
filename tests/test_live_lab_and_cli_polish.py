"""Live demo lab (emulated GPUs on real Hub/agents), panel real-mode fixes, and human-friendly CLI output."""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched import cli as xcli
from x_sched.client import hub_api
from x_sched.cluster import cluster_json
from x_sched.lab import live, sim_job
from x_sched.panel.adapter import Adapter
from x_sched.panel.history import History
from x_sched.panel.policy_write import Writes
from x_sched.panel.state import State

REPO = Path(__file__).resolve().parent.parent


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
            self.assertEqual(dash["machines"]["gpu-node-a"]["allowed_gpus"], [str(i) for i in range(8)])
            self.assertEqual({ln["id"]: ln["name"] for ln in dash["lines"]}["nlp"], "NLP")
            self.assertTrue((root / "work" / "train.py").is_file())
            shim = root / "bin" / "x-sched"
            self.assertTrue(os.access(shim, os.X_OK))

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

    def test_seed_history_populates_24h_timeline_and_hydrates_panel_ring(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "lab"
            n_jobs = live.seed_history(root, hours=6)
            self.assertGreater(n_jobs, 30)
            hist = History(str(root / "state" / "panel-history.sqlite"))
            try:
                now = __import__("time").time()
                short = hist.frames(1800, now)
                self.assertEqual(set(short), set(live.NODES))
                self.assertGreater(len(short["gpu-node-a"]), 150)
                jobs = hist.jobs(now - 6 * 3600, now)
                self.assertGreater(len(jobs), 30)
                self.assertTrue(any(g is None for _h, g, _s, _e, _d in jobs))    # CPU lane jobs present
            finally:
                hist.db.close()


class _FakeHub:
    url = "http://127.0.0.1:1"


class PanelRealModeTests(unittest.TestCase):
    def _state(self):
        dash = {"version": 2, "order": ["gpu-node-a"], "machines": {"gpu-node-a": {"label": "A800", "gpu_count": 2, "cpu_total": 128,
                                                                                    "subtitle": "2× A800 80G", "own_whole": False}}}
        st = State(_FakeHub(), History(":memory:"), Adapter(dash, {}), {"policy": {}})
        st.snap = {"slots": {"gpu-node-a/0": {"host": "gpu-node-a", "index": "0", "vram": 78.0},
                             "gpu-node-a/1": {"host": "gpu-node-a", "index": "1", "vram": 78.0}}}
        st.policy = {"revision": 3, "gpu_access": {}, "line_weights": {"nlp": 1.0}}
        return st

    def test_policy_payload_builds_rules_model_without_demo_template(self):
        v = self._state().policy_payload()
        self.assertEqual(v["parameters"]["gpu-node-a"]["gpu_cap_gib"], 78.0)
        self.assertEqual(v["parameters"]["gpu-node-a"]["cpu_cap"], 128)
        self.assertEqual(sorted(v["policy"]["machines"]["gpu-node-a"]["gpu_priority"]), ["0", "1"])
        self.assertEqual(sorted(v["gpu_access_view"]["gpu-node-a"]), ["0", "1"])

    def test_cosmetic_machine_draft_is_not_reported_as_unsupported(self):
        st = self._state()
        draft = json.loads(json.dumps(st.policy_payload()["policy"]))
        draft["machines"]["gpu-node-a"]["mode"] = "\u6b63\u5e38"         # zh label for "balanced" sent back by the Rules page
        _cards, _lines, bad = Writes(st).plan({"policy": draft})
        self.assertEqual(bad, [])
        draft["machines"]["gpu-node-a"]["mode"] = "greedy"
        self.assertEqual(Writes(st).plan({"policy": draft})[2], ["machines"])

    def test_panel_html_has_no_glued_i18n_calls(self):
        # Regression: an i18n extraction turned `return "..."` into `return_I(...)`, crashing the real-mode overview.
        src = (REPO / "x_sched" / "panel" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"[A-Za-z0-9$]_I\(", src))

    def test_panel_html_styles_dynamic_memory_bar_lines(self):
        # Regression: custom cluster lines (e.g. nlp, speech) were transparent in `.r4-memory-bar` because only
        # legacy hardcoded class names had CSS backgrounds, leaving an empty dark gap before the grey "Others" bar.
        src = (REPO / "x_sched" / "panel" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn(".r4-memory-bar .line-${id}{background:var(--line-${id})}", src)
        self.assertNotIn(".r4-memory-bar .line-sm{", src)
        self.assertNotIn(".r4-memory-bar .line-vision{", src)

    def test_gang_job_attributes_all_occupied_gpus_to_ours(self):
        # Regression: a 2-GPU gang attempt (`slots: ["gpu-node-b/0", "gpu-node-b/1"]`) only attributed GPU 0 to
        # `Ours`, leaking GPU 1's VRAM into `Others` and leaving GPU 1 absent on the Timeline.
        ad = Adapter({"machines": {"gpu-node-b": {"label": "H200 node"}}}, {})
        now = time.time()
        snap = {
            "tasks": {"qwen-sft": {"state": "running", "gpu_gib": 80.0, "cpu": 8, "line": "nlp"}},
            "attempts": {"qwen-sft~1": {
                "task": "qwen-sft", "host": "gpu-node-b", "slot": "gpu-node-b/0",
                "slots": ["gpu-node-b/0", "gpu-node-b/1"], "state": "running",
                "started_ts": now - 60, "booked": {"vram": 80.0, "cpu": 8},
            }},
            "hosts": {"gpu-node-b": {"last": now, "stale": False, "tele": {
                "gpus": [
                    {"i": "0", "name": "H200", "used": 70 * 1024, "total": 141 * 1024, "util": 92.0},
                    {"i": "1", "name": "H200", "used": 70 * 1024, "total": 141 * 1024, "util": 91.0},
                ],
            }}},
            "slots": {
                "gpu-node-b/0": {"host": "gpu-node-b", "index": 0, "vram": 141.0, "state": "up"},
                "gpu-node-b/1": {"host": "gpu-node-b", "index": 1, "vram": 141.0, "state": "up"},
            },
        }
        live, frames = ad.machines(snap, {}, {}, now)
        row, fr = live["gpu-node-b"], frames["gpu-node-b"]
        self.assertEqual(row["jobs"][0]["gpu"], "0,1")
        for g in fr["gpus"]:
            self.assertAlmostEqual(g["own"], 70.0, places=1)
            self.assertAlmostEqual(g["other"], 0.0, places=1)
            self.assertAlmostEqual(g["own_by_line"]["nlp"], 70.0, places=1)
        # History.observe must also record both GPU lanes for Timeline rendering.
        with tempfile.TemporaryDirectory() as td:
            h = History(str(Path(td) / "hist.sqlite"))
            h.observe(frames, {"own_gib": 140.0}, live, now)
            rows = h.jobs(now - 120, now + 10)
            self.assertEqual(sorted(g for _host, g, *_ in rows), ["0", "1"])

    def test_hydrate_ring_defers_immediate_cold_sample(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            live.build_lab(root, port=18995, panel_port=8805)
            live.seed_history(root, hours=2)
            db = live.lab_paths(root)["state"] / "panel-history.sqlite"
            h = History(str(db))
            self.assertGreater(h.last10, time.time() - 5.0)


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
