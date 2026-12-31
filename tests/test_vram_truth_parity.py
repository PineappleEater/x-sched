"""Parity tests for shared vram_truth helpers, hub dispatch clamping, and agent preflight."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent


def _load_modules():
    try:
        from x_sched.kernel import agent, hub, vram_truth
        return vram_truth, hub, agent
    except ImportError:
        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))
        import agent  # type: ignore
        import hub  # type: ignore
        import vram_truth  # type: ignore
        return vram_truth, hub, agent


VT, HUB, AGENT = _load_modules()


class TestVramTruthParity(unittest.TestCase):
    def test_effective_vram_gib_cases(self):
        self.assertEqual(VT.effective_vram_gib(26.0, 21.5, 22.0), 21.5)
        self.assertEqual(VT.effective_vram_gib(26.0, 21.5, 22.64), 21.64)
        self.assertEqual(VT.effective_vram_gib(26.0, 21.5, 44.0), 26.0)
        self.assertEqual(VT.effective_vram_gib(26.0, 16.0, 44.0), 20.0)
        self.assertEqual(VT.effective_vram_gib(26.0, 21.5, 24.0), 23.0)
        self.assertEqual(VT.effective_vram_gib(26.0, None, 22.64), 26.0)
        self.assertEqual(VT.effective_vram_gib(0.0, 0.0, None), 0.0)

    def test_preflight_vram_fits_parity(self):
        fits, need, why = VT.preflight_vram_fits(21.5, 26.0, 22.64)
        self.assertTrue(fits, why)
        self.assertEqual(need, 21.5)

        fits_tight, need_tight, why_tight = VT.preflight_vram_fits(21.5, 26.0, 22.0)
        self.assertTrue(fits_tight, why_tight)
        self.assertEqual(need_tight, 21.5)
        self.assertIn("tight_margin", why_tight)

        fits_stale, need_stale, why_stale = VT.preflight_vram_fits(None, 26.0, 22.64)
        self.assertFalse(fits_stale)
        self.assertEqual(need_stale, 26.0)
        self.assertIn("insufficient_vram", why_stale)

        self.assertEqual(VT.preflight_vram_fits(0.0, 0.0, 0.0)[:2], (True, 0.0))
        self.assertEqual(VT.preflight_vram_fits(21.5, 26.0, None)[0], True)
        # Documented wire convention: dispatch_vram_gib=0.0 means uncalibrated/unset -> falls back to declared.
        fits_unset, need_unset, _ = VT.preflight_vram_fits(0.0, 26.0, 22.64)
        self.assertFalse(fits_unset)
        self.assertEqual(need_unset, 26.0)

    def test_hub_delegation_and_no_attempt_req(self):
        for args in ((26.0, 21.5, 22.0), (26.0, 21.5, 22.64), (26.0, 21.5, 44.0), (26.0, 16.0, 44.0)):
            self.assertEqual(HUB._effective_push_vram(*args), VT.effective_vram_gib(*args))
        src = Path(HUB.__file__).read_text(encoding="utf-8")
        self.assertNotIn("a0.req.", src)
        self.assertNotIn("a.req.", src)
        self.assertNotIn("Attempt.req", src)
        self.assertIn("declared_gpu_gib", src)

    def test_agent_preflight_uses_clamped_dispatch_vram(self):
        ag = AGENT.Agent.__new__(AGENT.Agent)
        ag.cfg = {}
        ag.gpus = {"3": {"total_gib": 24.0, "limit_gib": 24.0}}
        ag.gs = {"3": {"used": 1.36}}

        fits_ok, need_ok, _ = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 21.5, "declared_gpu_gib": 26.0})
        self.assertTrue(fits_ok)
        self.assertEqual(need_ok, 21.5)

        fits_bad, need_bad, why_bad = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 0.0, "declared_gpu_gib": 26.0})
        self.assertFalse(fits_bad)
        self.assertEqual(need_bad, 26.0)
        self.assertIn("insufficient_vram", why_bad)

        # Lower limit_gib=22.0 with used=1.36 leaves free=20.64G, which must reject 21.5G.
        ag.gpus = {"3": {"total_gib": 24.0, "limit_gib": 22.0}}
        fits_lim, need_lim, why_lim = ag._preflight_vram_check({"gpu": "3", "gpu_gib": 21.5, "declared_gpu_gib": 26.0})
        self.assertFalse(fits_lim)
        self.assertEqual(need_lim, 21.5)
        self.assertIn("insufficient_vram", why_lim)

        # Missing live telemetry fails open instead of spuriously rejecting mock agents.
        ag.gs = {}
        self.assertTrue(ag._preflight_vram_check({"gpu": "3", "gpu_gib": 26.0})[0])

    def test_audit_data_bundle_manifest_and_dir(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            clean_manifest = d / "clean.json"
            clean_manifest.write_text(
                json.dumps({"files": [{"path": "shard_0.tar", "size_bytes": 1024 * 1024}]}),
                encoding="utf-8",
            )
            res_clean = VT.audit_data_bundle(str(clean_manifest))
            self.assertTrue(res_clean["ok"], res_clean)
            self.assertEqual(res_clean["bloat_findings"], [])

            bloat_manifest = d / "bloat.json"
            gib = 1024 ** 3
            bloat_manifest.write_text(
                json.dumps({
                    "files": [
                        {"path": "raw/clip_s36_u8.npy", "size_bytes": 12 * gib},
                        {"path": "logs/train.log", "size_bytes": 1024},
                        {"path": "ckpt/model.pt.bak", "size_bytes": 2 * gib},
                    ]
                }),
                encoding="utf-8",
            )
            res_bloat = VT.audit_data_bundle(str(bloat_manifest))
            self.assertFalse(res_bloat["ok"])
            self.assertGreater(res_bloat["total_gib"], 10.0)
            kinds = {f["kind"] for f in res_bloat["bloat_findings"]}
            self.assertEqual(kinds, {"monolith_bundle", "suspicious_file"})
            self.assertTrue(res_bloat["split_advice"])
            self.assertEqual(len(res_bloat["largest_files"]), 3)

            sub = d / "bundle"
            sub.mkdir()
            (sub / "run.log").write_bytes(b"abc")
            res_dir = VT.audit_data_bundle(str(sub), max_hot_gib=1.0)
            self.assertFalse(res_dir["ok"])
            self.assertEqual(res_dir["bloat_findings"][0]["path"], "run.log")

            res_missing = VT.audit_data_bundle(str(d / "nope.json"))
            self.assertFalse(res_missing["ok"])
            self.assertEqual(res_missing["bloat_findings"][0]["kind"], "bundle_missing")


if __name__ == "__main__":
    unittest.main()
