"""Regression tests for perf_gate VRAM tier planning, weights_gib handling, and read-only preview."""
import os
import tempfile
import unittest
from unittest import mock

from x_sched.gates import perf_gate as pg


class TestPerfGateVramPlan(unittest.TestCase):
    def test_recommend_vram_plan_clamps_within_tier_without_weights_conflict(self):
        plan = pg.recommend_vram_plan(20.0, weights_gib=8.0)
        self.assertTrue(plan["tier_clamped"])
        self.assertEqual(plan["recommended_gib"], 22.0)
        self.assertEqual(plan["admitted_tier_label"], "22G")
        self.assertEqual(pg.recommend_vram_gib(20.0, weights_gib=8.0), 22.0)
        advice = pg.format_vram_tier_advice(plan)
        self.assertIn("22G", advice)
        self.assertIn("20 GiB", advice)

    def test_recommend_vram_plan_respects_weights_gib_floor(self):
        # When weights_gib >= card tier cap (22G), clamping to 22G is disallowed
        # and recommended_gib must stay above weights_gib.
        plan = pg.recommend_vram_plan(20.0, weights_gib=22.0)
        self.assertFalse(plan["tier_clamped"])
        self.assertGreater(plan["recommended_gib"], 22.0)
        self.assertEqual(plan["admitted_tier_label"], "40G")
        self.assertEqual(pg.recommend_vram_gib(20.0, weights_gib=22.0), plan["recommended_gib"])

    def test_recommend_vram_plan_llm_serve_small_weights(self):
        # Typical 4B llm-serve receipt: weights_gib=8.2, vram_peak=14.5 -> ceil(14.5*1.15)=17G in 22G tier.
        plan = pg.recommend_vram_plan(14.5, weights_gib=8.2)
        self.assertFalse(plan["tier_clamped"])
        self.assertEqual(plan["recommended_gib"], 17.0)
        self.assertEqual(plan["admitted_tier_label"], "22G")
        advice = pg.format_vram_tier_advice(plan)
        self.assertIn("17", advice)

    def test_receipt_effective_busy_and_readonly_preview(self):
        with tempfile.TemporaryDirectory() as td:
            rec_path = os.path.join(td, "smoke.perf.txt")
            with open(rec_path, "w", encoding="utf-8") as f:
                f.write(
                    "n1_step_s: 12.0 @ node0/gpu0, bf16=on, compile=on, vram=14.5/24GB\n"
                    "step_s: 12.0\n"
                    "vram_peak: 14.5 GiB\n"
                    "weights_gib: 8.2 GiB\n"
                    "gpu_busy: 0.78\n"
                    "cpu_util: 13.1/16\n"
                    "amp: on\n"
                    "tf32: on\n"
                    "num_workers: on\n"
                    "pin_memory: on\n"
                    "prefetch: on\n"
                    "batch_fill: on\n"
                    "compile: off -- vllm stock serving\n"
                    "no_thread_pin: yes\n"
                    "preprocess_parallel: on\n"
                    "request_concurrency: on\n"
                    "concurrency: 16\n"
                    "prefix_cache: on\n"
                    "tp_instances: 1\n"
                    "top_ops: gemm 80%; cpu_gap 5%\n"
                    "fusion: no -- cuBLAS bound\n"
                    "equiv_test: n/a -- stock serving runtime\n"
                )
            self.assertAlmostEqual(pg.receipt_effective_busy("smoke.perf.txt", td), 0.78, places=2)
            peak, weights, _, mismatch = pg.receipt_vram_profile_for("smoke.perf.txt", td, name="serve-4b")
            self.assertAlmostEqual(peak, 14.5, places=2)
            self.assertAlmostEqual(weights, 8.2, places=2)
            self.assertEqual(mismatch, "")
            with mock.patch.dict(os.environ, {"XSCHED_ALLOW_LEGACY_RECEIPT": "1"}):
                res = pg.check_perf_receipt_readonly(
                    [{"name": "serve-4b", "script": "#!/bin/bash\n# kind=llm-serve\n# concurrency=16\n# gpu_gib=17\n# est_h=1\n# perf_receipt=smoke.perf.txt\n"}],
                    lambda s: {"kind": "llm-serve", "gpu_gib": 17, "est_h": 1, "perf_receipt": "smoke.perf.txt"},
                    td,
                )
            self.assertTrue(res["ok"])
            self.assertIn("pin_soften_diagnostics", res)


if __name__ == "__main__":
    unittest.main()
