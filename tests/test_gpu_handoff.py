"""perf_kit.gpu_handoff: the GPU computes, and processes without one do the rest."""
import json
import os
import unittest

from support.home import new_folder
from support.optional import np, torch

from x_sched.gates import perf_gate
from x_sched.kernel import schema
from x_sched.perf_kit import (
    ShardHandoffStore,
    build_three_stage_plan,
    build_two_stage_eval_plan,
    codec_worker_env,
    load_handoff_payload,
    run_cpu_codec_handoff,
    run_cpu_npz_stage2,
    run_cpu_postprocess_handoff,
    run_gpu_forward_handoff,
    run_gpu_npz_stage1,
    safe_shard_stem,
    x264_single_thread_flags,
)

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _handoff_post_worker(key: str, shard_path: str) -> dict:
    payload = load_handoff_payload(shard_path)
    if isinstance(payload, dict) and "vals" in payload:
        total = float(sum(payload["vals"]))
    else:
        total = float(payload["x"])
    return {
        "key": key,
        "total": total,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
    }


class HandoffTests(unittest.TestCase):
    def test_gpu_forward_resume_and_decoupled_cpu_postprocess(self):
        d = new_folder(self)
        self.assertNotIn("..", safe_shard_stem("../../etc/passwd"))
        self.assertNotIn("/", safe_shard_stem("fold0/subj_01"))

        calls = []

        def fake_gpu_batch(batch: list[int]) -> list[dict]:
            calls.append(list(batch))
            return [{"x": v * 10} for v in batch]

        items = [1, 2, 3, 4, 5]
        st1 = run_gpu_forward_handoff(
            items[:3],
            fake_gpu_batch,
            d,
            key_fn=lambda _i, v: f"fold0/subj_{v}",
            batch_size=2,
            io_workers=2,
        )
        self.assertEqual(st1["computed"], 3)
        self.assertEqual(st1["skipped"], 0)
        self.assertFalse(any(".tmp." in fn for fn in os.listdir(d)))

        # Resume on all 5 items: first 3 MUST be skipped without touching GPU
        st2 = run_gpu_forward_handoff(
            items,
            fake_gpu_batch,
            d,
            key_fn=lambda _i, v: f"fold0/subj_{v}",
            batch_size=2,
            skip_existing=True,
        )
        self.assertEqual(st2["skipped"], 3)
        self.assertEqual(st2["computed"], 2)
        self.assertEqual(calls[-1], [4, 5])

        ordered_keys = [f"fold0/subj_{v}" for v in items]
        outs, cpu_st = run_cpu_postprocess_handoff(
            d,
            _handoff_post_worker,
            ordered_keys=ordered_keys,
            workers=2,
            mp_start_method="spawn",
        )
        self.assertEqual([o["total"] for o in outs], [10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(cpu_st["items"], 5)
        for o in outs:
            self.assertEqual(o["cuda_vis"], "")
            self.assertEqual(o["omp"], "1")

    @unittest.skipUnless(np, "needs numpy")
    def test_handoff_numpy_npz_roundtrip(self):
        d = new_folder(self)
        store = ShardHandoffStore(d)
        rec = store.save("rec_01", {"vals": np.array([1.5, 2.5, 3.0], dtype=np.float32)})
        self.assertTrue(rec["rel"].endswith(".npz"))
        self.assertTrue(store.has("rec_01"))
        loaded = load_handoff_payload(os.path.join(d, rec["rel"]))
        self.assertAlmostEqual(float(loaded["vals"].sum()), 7.0, places=5)


# Top-level worker functions (picklable under spawn)
def _top_level_codec_double(key: str, val: int) -> dict:
    return {"key": key, "val": val * 2}


def _top_level_npz_ring_post(key: str, arrays: dict) -> dict:
    w = arrays["wave"]
    fps = float(arrays["fps"])
    return {
        "key": key,
        "mean": round(float(w.mean()), 6),
        "fps": fps,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
    }


class StageTests(unittest.TestCase):
    def test_three_stage_codec_handoff_and_plan(self):
        env = codec_worker_env()
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["X264_THREADS"], "1")
        self.assertIn("threads=1:lookahead_threads=1", x264_single_thread_flags())

        td = new_folder(self)
        res1 = run_cpu_codec_handoff(
            [10, 20, 30],
            _top_level_codec_double,
            td,
            key_fn=lambda _i, v: f"clip_{v}",
            workers=0,
        )
        self.assertEqual(res1["computed"], 3)
        self.assertEqual(load_handoff_payload(os.path.join(td, "clip_20.json"))["val"], 40)
        # Resume rerun skips already generated shards automatically
        res2 = run_cpu_codec_handoff([10, 20, 30], _top_level_codec_double, td, key_fn=lambda _i, v: f"clip_{v}", workers=0)
        self.assertEqual(res2["computed"], 0)
        self.assertEqual(res2["skipped"], 3)

        plan = build_three_stage_plan(
            "vision-deg",
            line="vision",
            stage1_cmd="python3 s1.py",
            stage2_cmd="python3 s2.py",
            stage3_cmd="python3 s3.py",
            handoff1_rel="runs/deg/crops",
            handoff2_rel="runs/deg/preds",
            final_outputs=["runs/deg/metrics.json"],
            perf_receipt="experiments/receipts/vision.txt",
        )
        self.assertEqual([p["name"] for p in plan], ["vision-deg-s1-codec", "vision-deg-s2-gpu", "vision-deg-s3-post"])
        self.assertIn("# kind=cpu", plan[0]["script"])
        self.assertIn("# after=vision-deg-s1-codec", plan[1]["script"])
        self.assertIn("# after=vision-deg-s2-gpu", plan[2]["script"])

    @unittest.skipUnless(np, "needs numpy")
    def test_two_stage_npz_gpu_cpu_decoupled_eval_and_plan(self):
        td = new_folder(self)
        npz_dir = os.path.join(td, "raw_npz")
        summary_p = os.path.join(td, "summary.json")

        # Build variable-length shards to verify LPT descending scheduling preserves original input order
        items = [("clip_short", 16, 1.5), ("clip_long", 512, 3.5), ("clip_mid", 128, 2.5)]

        def _fake_gpu_fwd(batch):
            outs = []
            for _name, length, val in batch:
                if torch:
                    wave = torch.full((length,), val, dtype=torch.bfloat16)
                else:
                    wave = np.full((length,), val, dtype=np.float32)
                outs.append({"wave": wave, "fps": 30.0})
            return outs

        s1 = run_gpu_npz_stage1(items, _fake_gpu_fwd, npz_dir, key_fn=lambda _i, it: it[0], batch_size=2)
        self.assertEqual(s1["computed"], 3)
        self.assertTrue(os.path.isfile(os.path.join(npz_dir, "clip_long.npz")))

        old_xp_cpu = os.environ.get("XP_CPU")
        os.environ["XP_CPU"] = "2"
        try:
            rows, s2 = run_cpu_npz_stage2(
                npz_dir,
                _top_level_npz_ring_post,
                summary_json_path=summary_p,
                ordered_keys=[it[0] for it in items],
                reduce_fn=lambda rs: {"n": len(rs), "keys": [r["key"] for r in rs], "means": [r["mean"] for r in rs]},
            )
        finally:
            if old_xp_cpu is None:
                os.environ.pop("XP_CPU", None)
            else:
                os.environ["XP_CPU"] = old_xp_cpu

        self.assertEqual(s2["workers"], 2)
        self.assertEqual([r["key"] for r in rows], ["clip_short", "clip_long", "clip_mid"])
        self.assertEqual([r["mean"] for r in rows], [1.5, 3.5, 2.5])
        for r in rows:
            self.assertEqual(r["cuda_vis"], "", "Stage-2 CPU-only worker must mask GPU")
            self.assertEqual(r["omp"], "1", "Stage-2 CPU-only worker must pin OMP_NUM_THREADS=1")
        summary_doc = json.loads(open(summary_p, encoding="utf-8").read())
        self.assertEqual(summary_doc["keys"], ["clip_short", "clip_long", "clip_mid"])

        # Verify DAG scripts from build_two_stage_eval_plan pass perf_gate checks directly
        plan2 = build_two_stage_eval_plan(
            "vision-fpv2p2-ds-sealed",
            line="vision",
            stage1_gpu_cmd='python3 eval.py --stage gpu --out "$XP_WORK/runs/fpv2/npz"',
            stage2_cpu_cmd='python3 eval.py --stage cpu --in "$XP_WORK/runs/fpv2/npz" --out "$XP_WORK/runs/fpv2/metrics.json"',
            handoff_rel="runs/fpv2/npz",
            final_outputs=["runs/fpv2/metrics.json"],
            gpu_gib=12.0,
            cpu_workers=16,
            privacy="restricted",
            perf_probe=True,
        )
        self.assertEqual([p["name"] for p in plan2], ["vision-fpv2p2-ds-sealed-s1-gpu", "vision-fpv2p2-ds-sealed-s2-cpu"])
        self.assertIn("# kind=eval", plan2[0]["script"])
        self.assertIn("# privacy=restricted", plan2[0]["script"])
        self.assertIn("# kind=cpu", plan2[1]["script"])
        self.assertIn("# gpu_gib=0", plan2[1]["script"])
        self.assertIn("# workers=$XP_CPU", plan2[1]["script"])
        self.assertIn("# after=vision-fpv2p2-ds-sealed-s1-gpu", plan2[1]["script"])
        self.assertIn("OMP_NUM_THREADS=1", plan2[1]["script"])

        gate_res = perf_gate.check(plan2, schema.header, WS)
        self.assertEqual(gate_res["problems"], [], gate_res)
