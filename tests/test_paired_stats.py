"""perf_kit.paired_stats: whether one model is better than another on the same people."""
import time
import unittest

from support.home import new_folder
from support.optional import np

from x_sched.perf_kit import (
    align_paired_records,
    batched_clustered_partial_spearman_ci,
    clustered_auroc_ci,
    format_paired_summary,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)
from x_sched.perf_kit.paired_stats import _midranks_2d_np


class PairTests(unittest.TestCase):
    def test_align_guards_against_unmatched_and_nan(self):
        with self.assertRaises(ValueError):
            align_paired_records({"a": 1.0, "b": 2.0}, {"a": 1.5})
        with self.assertRaises(ValueError):
            align_paired_records({"a": 1.0, "b": float("nan")}, {"a": 1.5, "b": 2.0})
        ks, bv, cv = align_paired_records(
            {"a": 1.0, "b": float("nan"), "c": 3.0},
            {"a": 1.5, "b": 2.0},
            allow_missing=True,
            drop_nan=True,
        )
        self.assertEqual(ks, ["a"])
        self.assertEqual(bv, [1.0])
        self.assertEqual(cv, [1.5])

    def test_bootstrap_ci_clustered_direction_and_sign_flip(self):
        # Lower-is-better metric (e.g. MAE): 10 subjects x 4 windows each, consistent -0.8 improvement
        base, cand, subj = [], [], []
        for s in range(10):
            for w in range(4):
                b_val = 5.0 + 0.1 * s + 0.05 * w
                base.append(b_val)
                cand.append(b_val - 0.8 - 0.02 * (s % 3))
                subj.append(f"S{s:02d}")
        r1 = paired_bootstrap_ci(base, cand, clusters=subj, n_boot=2000, seed=42, higher_is_better=False)
        r2 = paired_bootstrap_ci(base, cand, clusters=subj, n_boot=2000, seed=42, higher_is_better=False)
        self.assertEqual(r1, r2, "same seed must be fully reproducible")
        self.assertEqual(r1["n"], 40)
        self.assertEqual(r1["n_clusters"], 10)
        self.assertTrue(r1["significant"])
        self.assertEqual(r1["direction"], "better")
        self.assertLess(r1["ci_high"], 0.0)
        self.assertEqual(r1["win_rate"], 1.0)
        summary = format_paired_summary(r1, metric_name="MAE", digits=3)
        self.assertIn("MAE:", summary)
        self.assertIn("10 clusters", summary)

        # Exact sign-flip p-value for 10 all-negative clusters = 2 / 2^10 = 0.001953125
        p_exact = paired_sign_flip_pvalue(base, cand, clusters=subj)
        self.assertAlmostEqual(p_exact, 2.0 / 1024.0, places=9)

        # Custom callable stat + tie case
        tie = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], [1.2, 1.8, 3.2, 3.8], n_boot=500, seed=7)
        self.assertFalse(tie["significant"])
        self.assertEqual(tie["direction"], "tie")
        custom = paired_bootstrap_ci(
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            stat=lambda b, c: (sum(c) - sum(b)) / len(b),
            n_boot=500,
            seed=1,
        )
        self.assertAlmostEqual(custom["delta"], 1.0, places=6)
        self.assertTrue(custom["significant"])


class IntervalTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    @unittest.skipUnless(np, "needs numpy")
    def test_batched_clustered_partial_spearman_ci_exact_and_fast(self):
        rng = np.random.default_rng(123)
        n = 600
        g_cnt = 30
        clusters = [f"S{i % g_cnt:02d}" for i in range(n)]
        cov = rng.normal(size=(n, 2))
        latent = rng.normal(size=n)
        ref0 = 1.5 * cov[:, 0] - 0.8 * cov[:, 1] + latent + 0.2 * rng.normal(size=n)
        ref1 = -0.5 * cov[:, 0] + 0.9 * latent + 0.3 * rng.normal(size=n)
        # arm 0: noise only; arm 1: tracks latent strongly after controlling cov
        arm0 = 1.4 * cov[:, 0] + rng.normal(size=n)
        arm1 = 1.4 * cov[:, 0] + 0.95 * latent + 0.2 * rng.normal(size=n)
        cands = np.stack([arm0, arm1], axis=0)
        refs = np.stack([ref0, ref1], axis=0)

        t0 = time.perf_counter()
        reps = batched_clustered_partial_spearman_ci(
            cands, refs, cov, clusters, baseline_idx=0, n_boot=1000, seed=7, device="cpu"
        )
        el = time.perf_counter() - t0
        self.assertEqual(len(reps), 4)
        self.assertLess(el, 1.0, f"vectorized clustered partial Spearman took too long: {el:.3f}s")
        # arm1 vs ref0 controlling cov must be strongly positive and beat baseline arm0 significantly
        r_a0 = next(r for r in reps if r["arm_idx"] == 0 and r["ref_idx"] == 0)
        r_a1 = next(r for r in reps if r["arm_idx"] == 1 and r["ref_idx"] == 0)
        self.assertLess(abs(r_a0["rho"]), 0.2)
        self.assertGreater(r_a1["rho"], 0.7)
        self.assertTrue(r_a1["significant"])
        self.assertTrue(r_a1["delta_significant"])
        self.assertEqual(r_a1["direction"], "better")

        # Exact numerical check on point estimate against row-wise OLS rank residualization
        z = np.column_stack([np.ones(n), _midranks_2d_np(cov.T).T])
        u1 = _midranks_2d_np(arm1[None, :])[0]
        v0 = _midranks_2d_np(ref0[None, :])[0]
        ru = u1 - z @ np.linalg.lstsq(z, u1, rcond=None)[0]
        rv = v0 - z @ np.linalg.lstsq(z, v0, rcond=None)[0]
        exact_rho = float((ru @ rv) / np.sqrt((ru @ ru) * (rv @ rv)))
        self.assertAlmostEqual(r_a1["rho"], exact_rho, places=7)

    @unittest.skipUnless(np, "needs numpy")
    def test_clustered_auroc_ci(self):
        rng = np.random.default_rng(7)
        y = (rng.random(300) > 0.5).astype(np.float64)
        subj = [f'S{i // 10}' for i in range(300)]
        sg = np.round(y * 0.8 + rng.normal(0, 0.35, 300), 1)
        sb = np.round(rng.normal(0, 1.0, 300), 1)
        out = clustered_auroc_ci({'g': sg, 'b': sb}, y, subj, pair_against={'g': 'b'}, n_boot=150, seed=42)
        self.assertTrue(out['g']['delta_auroc_sig'])
