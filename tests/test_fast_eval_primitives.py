"""perf_kit.fast_eval_primitives: what evaluations do over and over."""
import json
import tempfile
import unittest
from pathlib import Path

from support.home import new_folder

from x_sched.perf_kit import fast_eval_primitives


class HelperTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def test_fast_eval_primitives_stdlib_helpers(self):
        self.assertEqual(fast_eval_primitives.parallel_cpu_map(lambda x: x * 2, [1, 2, 3, 4], max_workers=2), [2, 4, 6, 8])

        with tempfile.TemporaryDirectory() as td:
            p1, p2, out = Path(td) / "s1.json", Path(td) / "s2.json", Path(td) / "merged.json"
            p1.write_text(json.dumps({"eval": {"bench_a": 0.9, "_counters": {"all": [9, 10]}}, "vram_peak_gib": 14.0, "elapsed_s": 120.0}), encoding="utf-8")
            p2.write_text(json.dumps({"eval": {"bench_b": 0.7, "_counters": {"all": [7, 10]}}, "vram_peak_gib": 16.5, "elapsed_s": 150.0}), encoding="utf-8")
            merged = fast_eval_primitives.merge_eval_shards([p1, p2], out)
            self.assertEqual(merged["n_shards"], 2)
            self.assertEqual(merged["vram_peak_gib"], 16.5)
            self.assertEqual(merged["eval"]["counter_summary"]["all"], 80.0)
            self.assertTrue(out.is_file())

        bad = fast_eval_primitives.project_perf_gate(batch_gpu_s=1.0, batch_cpu_preproc_s=0.5, batch_n=10, total_n=10000, max_eval_min=15.0)
        self.assertFalse(bad["ok"])
        self.assertEqual(len(bad["errors"]), 2)
        ok = fast_eval_primitives.project_perf_gate(batch_gpu_s=1.0, batch_cpu_preproc_s=0.1, batch_n=10, total_n=200, max_eval_min=15.0)
        self.assertTrue(ok["ok"])
