"""Tests for agent-native session attribution, 3-skill bundle parity, panel badges, and fast_eval_primitives."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from x_sched import cli as xcli
from x_sched.panel import demo as demo_mod
from x_sched.panel import server as panel_srv
from x_sched.perf_kit import fast_eval_primitives as fep

ROOT = Path(__file__).resolve().parent.parent


class AgentSessionAndSkillsTests(unittest.TestCase):
    def test_bundled_skills_three_pack_and_mirror_parity(self):
        for name in ("x-sched", "x-sched-perf", "x-sched-deploy"):
            top = ROOT / "skills" / name / "SKILL.md"
            pkg = ROOT / "x_sched" / "agent" / "skills" / name / "SKILL.md"
            self.assertTrue(top.is_file(), f"missing {top}")
            self.assertTrue(pkg.is_file(), f"missing {pkg}")
            self.assertEqual(top.read_text(encoding="utf-8"), pkg.read_text(encoding="utf-8"), f"drift in {name}")

        core = (ROOT / "skills" / "x-sched" / "SKILL.md").read_text(encoding="utf-8")
        for kw in ("Antigravity", "Codex", "Claude Code", "OpenCode", "x-sched-perf", "--agent", "--session"):
            self.assertIn(kw, core)

        perf = (ROOT / "skills" / "x-sched-perf" / "SKILL.md").read_text(encoding="utf-8")
        for kw in ("kv_greedy_decode", "merge_eval_shards", "FrozenFeatureCache", "project_perf_gate", "set_sync_debug_mode"):
            self.assertIn(kw, perf)

    def test_cli_run_dry_run_attaches_agent_session(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = xcli.main([
                "run", "--dry-run", "--json",
                "--agent", "opencode", "--session", "ses_9f8e7d6c",
                "--gpu", "12G", "--", "python", "train.py",
            ])
        self.assertEqual(rc, 0, buf.getvalue())
        doc = json.loads(buf.getvalue())
        hdr = doc["tasks"][0]["header"]
        self.assertEqual(hdr["issuer_session"], "opencode:ses_9f8e7d6c")
        self.assertEqual(hdr["submitted_via"], "direct")
        self.assertIn("OpenCode", hdr["issuer_label"])

    def test_install_agent_supports_opencode_antigravity_and_installs_perf_skill(self):
        with tempfile.TemporaryDirectory() as td:
            fake_home = Path(td)
            with mock.patch.dict(os.environ, {"HOME": str(fake_home)}):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = xcli.main(["install-agent", "--opencode", "--antigravity", "--json"])
                self.assertEqual(rc, 0, buf.getvalue())
                info = json.loads(buf.getvalue())
                self.assertTrue(info["ok"])
                self.assertTrue((fake_home / ".config" / "opencode" / "skills" / "x-sched-perf" / "SKILL.md").is_file())
                self.assertTrue((fake_home / ".agents" / "skills" / "x-sched-perf" / "SKILL.md").is_file())
                oc_cfg = json.loads((fake_home / ".config" / "opencode" / "opencode.json").read_text(encoding="utf-8"))
                self.assertEqual(oc_cfg["mcp"]["x-sched"]["environment"]["XSCHED_AGENT"], "opencode")

    def test_panel_demo_and_html_expose_agent_badges_and_session_hover(self):
        dh = demo_mod.DemoHub()
        snap = dh.get("/v1/snapshot")
        tele = dh.get("/v1/telemetry")["hosts"]
        cfg = demo_mod.demo_dash_config({})
        ad = panel_srv.Adapter(cfg, {})
        live, _ = ad.machines(snap, tele, dh.policy, snap["ts"])
        rows = panel_srv.queue_rows(snap, live, ad, snap["ts"])
        sessions = {r.get("issuer_session") for r in rows if r.get("issuer_session")}
        self.assertTrue(any(s.startswith("antigravity:") for s in sessions), sessions)
        self.assertTrue(any(s.startswith("claude:") for s in sessions), sessions)
        self.assertTrue(any(s.startswith("codex:") for s in sessions), sessions)
        self.assertTrue(any(s.startswith("opencode:") for s in sessions), sessions)

        html = (ROOT / "x_sched" / "panel" / "static" / "index.html").read_text(encoding="utf-8")
        for tok in ("issuerMeta", "issuerBadge", "Antigravity", "Claude Code", "OpenCode", "Codex", "Session: "):
            self.assertIn(tok, html)

    def test_fast_eval_primitives_stdlib_helpers(self):
        self.assertEqual(fep.parallel_cpu_map(lambda x: x * 2, [1, 2, 3, 4], max_workers=2), [2, 4, 6, 8])

        with tempfile.TemporaryDirectory() as td:
            p1, p2, out = Path(td) / "s1.json", Path(td) / "s2.json", Path(td) / "merged.json"
            p1.write_text(json.dumps({"eval": {"bench_a": 0.9, "_counters": {"all": [9, 10]}}, "vram_peak_gib": 14.0, "elapsed_s": 120.0}), encoding="utf-8")
            p2.write_text(json.dumps({"eval": {"bench_b": 0.7, "_counters": {"all": [7, 10]}}, "vram_peak_gib": 16.5, "elapsed_s": 150.0}), encoding="utf-8")
            merged = fep.merge_eval_shards([p1, p2], out)
            self.assertEqual(merged["n_shards"], 2)
            self.assertEqual(merged["vram_peak_gib"], 16.5)
            self.assertEqual(merged["eval"]["counter_summary"]["all"], 80.0)
            self.assertTrue(out.is_file())

        bad = fep.project_perf_gate(batch_gpu_s=1.0, batch_cpu_preproc_s=0.5, batch_n=10, total_n=10000, max_eval_min=15.0)
        self.assertFalse(bad["ok"])
        self.assertEqual(len(bad["errors"]), 2)
        ok = fep.project_perf_gate(batch_gpu_s=1.0, batch_cpu_preproc_s=0.1, batch_n=10, total_n=200, max_eval_min=15.0)
        self.assertTrue(ok["ok"])


if __name__ == "__main__":
    unittest.main()
