"""Full unit test suite for x_sched.perf_kit (runs on both stdlib-only and numpy/torch hosts)."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

from x_sched.perf_kit import (  # noqa: E402
    BoundedSandboxPool,
    PackedShardReader,
    PackedShardWriter,
    ShardHandoffStore,
    align_paired_records,
    assert_complete,
    build_manifest,
    build_nvdec_roi_cmd,
    build_vllm_cmd,
    clamp_even_bbox,
    default_cpu_workers,
    enable_fast_torch,
    ffmpeg_roi_filter,
    format_paired_summary,
    iter_nvdec_roi_frames,
    load_handoff_payload,
    order_longest_first,
    paired_bootstrap_ci,
    paired_sign_flip_pvalue,
    run_cpu_gpu_pipeline,
    run_cpu_postprocess_handoff,
    run_dynamic_pool,
    run_gpu_forward_handoff,
    safe_shard_stem,
    stack_folds_vmap,
    verify_expected_grid,
    verify_manifest,
    verify_numerical_equiv,
    write_manifest,
    yuv420_roi_to_rgb8,
)
from x_sched.perf_kit.torch_fast import batched_fft_bandpass, batched_welch_psd  # noqa: E402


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


def _worker_check_env(x: int) -> dict:
    return {
        "x": x * 2,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "mkl": os.environ.get("MKL_NUM_THREADS"),
        "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
        "pid": os.getpid(),
    }


def _video_pool_worker(item: tuple[str, int]) -> dict:
    name, weight = item
    return {
        "name": name,
        "weight": weight,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "av_thr": os.environ.get("AV_CODEC_THREAD_TYPE"),
        "no_pyc": os.environ.get("PYTHONDONTWRITEBYTECODE"),
    }


def _gpu_batch_add1(batch: list[dict]) -> list[dict]:
    return [dict(item, y=item["x"] + 1) for item in batch]


class PackedDatasetTests(unittest.TestCase):
    def test_bytes_sharding_alignment_and_verify(self):
        d = tempfile.mkdtemp()
        with PackedShardWriter(d, shard_max_bytes=256) as w:
            for i in range(12):
                payload = bytes([i % 251]) * (37 + i * 5)
                idx = w.add_bytes(f"rec-{i}", payload, shape=[len(payload)], dtype="uint8", meta={"fold": i % 5})
                self.assertEqual(idx, i)
        r = PackedShardReader(d)
        self.assertEqual(len(r), 12)
        self.assertGreater(len(r.shards), 1, "should roll multiple shards under shard_max_bytes")
        for i in range(12):
            rec = r.meta(f"rec-{i}")
            self.assertEqual(rec["offset"] % 64, 0, "every record must be 64-byte aligned")
            self.assertEqual(r.get_bytes(i), bytes([i % 251]) * (37 + i * 5))
            self.assertEqual(rec["meta"]["fold"], i % 5)
        v = r.verify()
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["checked"], 12)
        st = r.stats(seq_bw_gbs=2.0)
        self.assertEqual(st["n_items"], 12)
        r.close()

    def test_numpy_and_torch_roundtrip_if_available(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        d = tempfile.mkdtemp()
        arrs = [np.arange(24, dtype=np.float32).reshape(2, 3, 4) + i for i in range(4)]
        with PackedShardWriter(d, shard_max_bytes=4096) as w:
            for i, a in enumerate(arrs):
                w.add_array(f"a-{i}", a)
        r = PackedShardReader(d)
        for i, a in enumerate(arrs):
            got = r.get_array(i)
            self.assertEqual(got.shape, a.shape)
            self.assertTrue(np.allclose(got, a))
        try:
            import torch  # type: ignore

            t_got = r.get_tensor(0, copy=True)
            self.assertEqual(list(t_got.shape), [2, 3, 4])
            self.assertTrue(torch.allclose(t_got, torch.from_numpy(arrs[0])))
        except ImportError:
            pass
        r.close()


class CpuGpuPipelineTests(unittest.TestCase):
    def test_spawn_workers_isolate_cuda_and_blas_ordered_and_unordered(self):
        items = list(range(10))
        res, st = run_cpu_gpu_pipeline(
            items,
            _worker_check_env,
            _gpu_batch_add1,
            workers=2,
            batch_size=3,
            prefetch_batches=2,
            ordered=True,
            mp_start_method="spawn",
        )
        self.assertEqual([r["y"] for r in res], [x * 2 + 1 for x in items])
        self.assertEqual(st["items"], 10)
        self.assertEqual(st["workers"], 2)
        for r in res:
            self.assertEqual(r["cuda_vis"], "", "CPU worker must isolate CUDA_VISIBLE_DEVICES")
            self.assertEqual(r["omp"], "1")
            self.assertEqual(r["mkl"], "1")
            self.assertEqual(r["openblas"], "1")

        # workers=0 synchronous path and unordered path
        res0, _ = run_cpu_gpu_pipeline(items[:4], _worker_check_env, _gpu_batch_add1, workers=0, batch_size=2)
        self.assertEqual([r["y"] for r in res0], [1, 3, 5, 7])
        res_u, _ = run_cpu_gpu_pipeline(items, _worker_check_env, _gpu_batch_add1, workers=2, batch_size=4, ordered=False)
        self.assertEqual(sorted(r["y"] for r in res_u), [x * 2 + 1 for x in items])

    def test_default_cpu_workers_reads_xp_cpu(self):
        old = os.environ.get("XP_CPU")
        try:
            os.environ["XP_CPU"] = "16"
            self.assertEqual(default_cpu_workers(), 15, "reserve 1 core for main GPU process when >=4 cores")
            self.assertEqual(default_cpu_workers(max_cap=8), 8)
            os.environ["XP_CPU"] = "2"
            self.assertEqual(default_cpu_workers(), 2)
        finally:
            if old is None:
                os.environ.pop("XP_CPU", None)
            else:
                os.environ["XP_CPU"] = old


class SharedVllmAndSandboxTests(unittest.TestCase):
    def test_build_vllm_cmd_uses_explicit_kv_bytes_and_blocks_greedy_util(self):
        cmd = build_vllm_cmd("Qwen/Qwen3-8B", port=8012, kv_cache_gib=12.0, max_num_seqs=32)
        self.assertIn("--kv-cache-memory-bytes", cmd)
        self.assertIn(str(12 * 1024**3), cmd)
        self.assertIn("--enable-prefix-caching", cmd)
        with self.assertRaises(ValueError):
            build_vllm_cmd("Qwen/Qwen3-8B", extra=["--gpu-memory-utilization", "0.9"])

    def test_bounded_sandbox_pool_caps_concurrency_and_isolates_env(self):
        pool = BoundedSandboxPool(max_cpu_workers=2, timeout_s=5.0)
        py_code = "import os, time; time.sleep(0.08); print(os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('OMP_NUM_THREADS'))"

        async def _go():
            tasks = [pool.run_async([sys.executable, "-c", py_code]) for _ in range(6)]
            return await asyncio.gather(*tasks)

        outs = asyncio.run(_go())
        self.assertEqual(len(outs), 6)
        for o in outs:
            self.assertEqual(o["rc"], 0, o)
            self.assertEqual(o["stdout"].strip(), "1", "CUDA_VISIBLE_DEVICES='' and OMP_NUM_THREADS='1'")
        st = pool.stats()
        self.assertEqual(st["runs"], 6)
        self.assertLessEqual(st["max_active"], 2, f"active sandboxes exceeded cap: {st}")

        # Synchronous timeout guard
        t_out = pool.run_sync([sys.executable, "-c", "import time; time.sleep(2)"], timeout_s=0.1)
        self.assertTrue(t_out["timed_out"])
        self.assertEqual(t_out["rc"], -9)


class TorchFastAndEquivTests(unittest.TestCase):
    def test_verify_numerical_equiv_pass_and_fail(self):
        ok = verify_numerical_equiv(lambda x: [x, x * 2.0], lambda x: [x + 1e-6, x * 2.0 - 1e-6], [1.0, 2.5, -3.0], atol=1e-4)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["cases"], 3)
        bad = verify_numerical_equiv(lambda x: x, lambda x: x + 0.1, [1.0, 2.0], atol=1e-4)
        self.assertFalse(bad["ok"])
        self.assertIn("case 0", bad["failed_case"])
        st = enable_fast_torch()
        self.assertIn("torch", st)

    def test_batched_signal_ops_if_numpy_or_torch_available(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        fs = 30.0
        t = np.arange(300, dtype=np.float32) / fs
        # 1.5 Hz target signal + 8 Hz high-frequency noise
        sig = np.sin(2 * np.pi * 1.5 * t) + 0.8 * np.sin(2 * np.pi * 8.0 * t)
        batch = np.stack([sig, sig * 2.0], axis=0)
        filt = batched_fft_bandpass(batch, fs, 0.7, 3.0)
        freqs, psd = batched_welch_psd(filt, fs, win_len=150, hop_len=30)
        pk_hz = float(freqs[int(np.argmax(psd[0]))])
        self.assertAlmostEqual(pk_hz, 1.5, delta=0.25)
        try:
            import torch  # type: ignore

            tb = torch.from_numpy(batch)
            t_filt = batched_fft_bandpass(tb, fs, 0.7, 3.0)
            t_freqs, t_psd = batched_welch_psd(t_filt, fs, win_len=150, hop_len=30)
            eq = verify_numerical_equiv(lambda: psd, lambda: t_psd, [((), {})], rtol=1e-2, atol=1e-4)
            self.assertTrue(eq["ok"], eq)
        except ImportError:
            pass


class VideoRoiTests(unittest.TestCase):
    def test_order_longest_first_and_even_bbox_and_ffmpeg_filter(self):
        items = [("short", 10), ("huge", 500), ("mid", 120)]
        ordered = order_longest_first(items, weight_fn=lambda x: x[1])
        self.assertEqual([idx for idx, _ in ordered], [1, 2, 0])
        self.assertEqual(clamp_even_bbox((3, 5, 19, 25), 20, 24), (2, 4, 20, 24))
        self.assertEqual(clamp_even_bbox((-5, -3, 1, 1), 16, 16), (0, 0, 2, 2))
        vf = ffmpeg_roi_filter((10, 20, 110, 220), transpose=1, out_size=(72, 72))
        self.assertEqual(vf, "crop=100:200:10:20,transpose=1,scale=72:72")

    def test_run_dynamic_pool_preserves_order_and_isolates_worker_env(self):
        items = [("a", 10), ("b", 90), ("c", 50), ("d", 30)]
        old_nb = os.environ.get("PYTHONDONTWRITEBYTECODE")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            res, st = run_dynamic_pool(
                items,
                _video_pool_worker,
                weight_fn=lambda x: x[1],
                workers=2,
                mp_start_method="spawn",
            )
        finally:
            if old_nb is None:
                os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
            else:
                os.environ["PYTHONDONTWRITEBYTECODE"] = old_nb
        self.assertEqual([r["name"] for r in res], ["a", "b", "c", "d"])
        self.assertEqual(st["items"], 4)
        self.assertEqual(st["workers"], 2)
        for r in res:
            self.assertEqual(r["cuda_vis"], "")
            self.assertEqual(r["omp"], "1")
            self.assertEqual(r["av_thr"], "NONE")
            self.assertIsNone(r["no_pyc"])

        # workers=0 synchronous fallback + empty input
        res0, _ = run_dynamic_pool(items[:2], _video_pool_worker, weight_fn=lambda x: x[1], workers=0)
        self.assertEqual([r["name"] for r in res0], ["a", "b"])
        empty_res, empty_st = run_dynamic_pool([], _video_pool_worker)
        self.assertEqual(empty_res, [])
        self.assertEqual(empty_st["items"], 0)

    def test_yuv420_roi_to_rgb8_if_numpy_available(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        # Neutral gray in 10-bit YUV420: Y=512 (>>2 -> 128), U=V=512 (>>2 -> 128)
        y = np.full((64, 80), 512, dtype=np.uint16)
        u = np.full((32, 40), 512, dtype=np.uint16)
        v = np.full((32, 40), 512, dtype=np.uint16)
        roi = yuv420_roi_to_rgb8(y, u, v, (11, 7, 31, 47), bit_depth=10, rot90_k=1)
        # clamped bbox: (10, 6, 32, 48) -> H=42, W=22 -> rot90_k=1 -> (22, 42, 3)
        self.assertEqual(roi.shape, (22, 42, 3))
        self.assertEqual(roi.dtype, np.uint8)
        self.assertTrue(np.all(roi == 128))


class GpuHandoffTests(unittest.TestCase):
    def test_gpu_forward_resume_and_decoupled_cpu_postprocess(self):
        d = tempfile.mkdtemp()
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

    def test_handoff_numpy_npz_roundtrip_if_available(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        d = tempfile.mkdtemp()
        store = ShardHandoffStore(d)
        rec = store.save("rec_01", {"vals": np.array([1.5, 2.5, 3.0], dtype=np.float32)})
        self.assertTrue(rec["rel"].endswith(".npz"))
        self.assertTrue(store.has("rec_01"))
        loaded = load_handoff_payload(os.path.join(d, rec["rel"]))
        self.assertAlmostEqual(float(loaded["vals"].sum()), 7.0, places=5)


class ManifestVerifyTests(unittest.TestCase):
    def test_write_verify_manifest_and_expected_grid(self):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "fold_0"), exist_ok=True)
        os.makedirs(os.path.join(d, "fold_1"), exist_ok=True)
        p0 = os.path.join(d, "fold_0", "s1.bin")
        p1 = os.path.join(d, "fold_1", "s1.bin")
        with open(p0, "wb") as fh:
            fh.write(b"fold0-payload-ok")
        with open(p1, "wb") as fh:
            fh.write(b"fold1-payload-ok")

        mp = os.path.join(d, "manifest.json")
        doc = write_manifest(d, mp)
        self.assertEqual(doc["total_files"], 2)
        ok_rep = verify_manifest(d, mp, check_sha=True, check_extra=True)
        self.assertTrue(ok_rep["ok"], ok_rep)
        assert_complete(ok_rep)

        # Corrupt 1 byte without changing file size -> sha_mismatch caught
        with open(p1, "wb") as fh:
            fh.write(b"fold1-payload-NO")
        bad_sha = verify_manifest(d, mp, check_sha=True)
        self.assertFalse(bad_sha["ok"])
        self.assertEqual(len(bad_sha["sha_mismatch"]), 1)

        # Expected grid catches missing + empty files and assert_complete raises RuntimeError
        p_empty = os.path.join(d, "fold_0", "empty.bin")
        open(p_empty, "wb").close()
        grid = verify_expected_grid(d, ["fold_0/s1.bin", "fold_0/empty.bin", "fold_2/missing.bin"], min_bytes=1)
        self.assertFalse(grid["ok"])
        self.assertEqual(grid["missing"], ["fold_2/missing.bin"])
        self.assertEqual(grid["empty_or_small"], ["fold_0/empty.bin"])
        with self.assertRaises(RuntimeError):
            assert_complete(grid, context="test-grid")


class PairedStatsTests(unittest.TestCase):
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


class NvdecAndStackFoldsTests(unittest.TestCase):
    def test_build_nvdec_roi_cmd_and_safe_early_break_stream(self):
        cmd_hw, shape_hw = build_nvdec_roi_cmd("clip.mp4", (11, 21, 111, 221), out_size=(72, 72), hwaccel="cuda", cuda_device=1, max_frames=50)
        self.assertEqual(shape_hw, (72, 72))
        self.assertIn("-hwaccel", cmd_hw)
        self.assertIn("cuda", cmd_hw)
        self.assertIn("-hwaccel_device", cmd_hw)
        self.assertIn("1", cmd_hw)
        self.assertIn("-frames:v", cmd_hw)
        cmd_sw, shape_sw = build_nvdec_roi_cmd("clip.mp4", (0, 0, 64, 48), out_size=(32, 32), hwaccel=None)
        self.assertEqual(shape_sw, (32, 32))
        self.assertNotIn("-hwaccel", cmd_sw)

        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")

        # Fake ffmpeg binary emitting 10 frames of 4x4x3 uint8 RGB24, then sleeping; consumer breaks at frame 2 without deadlock
        fake_ff = os.path.join(tempfile.mkdtemp(), "fake_ffmpeg.py")
        with open(fake_ff, "w", encoding="utf-8") as fh:
            fh.write(
                f"#!{sys.executable}\n"
                "import sys, time\n"
                "for i in range(10):\n"
                "    sys.stdout.buffer.write(bytes([i + 1]) * (4 * 4 * 3))\n"
                "    sys.stdout.buffer.flush()\n"
                "time.sleep(5)\n"
            )
        os.chmod(fake_ff, 0o755)
        fake_vid = os.path.join(os.path.dirname(fake_ff), "dummy.mp4")
        open(fake_vid, "wb").write(b"00")

        t0 = time.monotonic()
        got = []
        for idx, frm in enumerate(iter_nvdec_roi_frames(fake_vid, (0, 0, 8, 8), out_size=(4, 4), hwaccel=None, ffmpeg_bin=fake_ff)):
            got.append((idx, int(frm[0, 0, 0]), frm.shape))
            if idx == 1:
                break
        elapsed = time.monotonic() - t0
        self.assertEqual(got, [(0, 1, (4, 4, 3)), (1, 2, (4, 4, 3))])
        self.assertLess(elapsed, 2.0, "early break must terminate child immediately without waiting for 5s sleep")

    def test_stack_folds_vmap_numerical_equivalence(self):
        with self.assertRaises(ValueError):
            stack_folds_vmap([])
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except ImportError:
            self.skipTest("torch not installed in this python")

        torch.manual_seed(0)
        folds = [nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3)) for _ in range(5)]
        x = torch.randn(6, 8)
        ens = stack_folds_vmap(folds)
        y_vmap = ens(x)
        with torch.no_grad():
            y_serial = torch.stack([m.eval()(x) for m in folds], dim=0)
        self.assertEqual(tuple(y_vmap.shape), (5, 6, 3))
        self.assertTrue(torch.allclose(y_vmap, y_serial, atol=1e-5))

    def test_packed_dataset_temporal_delta_stream_exact_roundtrip(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        import hashlib, io
        from x_sched.perf_kit.packed_dataset import (
            PackedShardReader,
            PackedShardWriter,
            dump_delta_stream,
            load_delta_stream,
        )

        src = tempfile.mkdtemp()
        dst = tempfile.mkdtemp()
        rng = np.random.default_rng(7)
        base_frame = rng.integers(40, 180, size=(32, 32, 1), dtype=np.int16)
        cube_u8 = np.clip(base_frame + np.cumsum(rng.integers(-1, 2, size=(32, 32, 120)), axis=2), 0, 255).astype(np.uint8)
        cube_f16 = (cube_u8.astype(np.float16) / np.float16(255.0))
        with PackedShardWriter(src, shard_max_bytes=512 * 1024) as w:
            w.add_array("clip-0", cube_u8, meta={"subject": 0})
            w.add_array("clip-1", cube_f16, meta={"subject": 1})
        with open(os.path.join(src, "folds.json"), "w", encoding="utf-8") as fh:
            fh.write('{"folds": 5}\n')

        buf = io.BytesIO()
        meta = dump_delta_stream(src, buf, compress=True)
        self.assertGreater(meta["ratio"], 1.3)
        buf.seek(0)
        res = load_delta_stream(buf, dst, verify=True)
        self.assertTrue(res["verified"])
        for fn in sorted(os.listdir(src)):
            h_src = hashlib.sha256(open(os.path.join(src, fn), "rb").read()).hexdigest()
            h_dst = hashlib.sha256(open(os.path.join(dst, fn), "rb").read()).hexdigest()
            self.assertEqual(h_src, h_dst, f"file {fn} must be bit-identical after delta stream mirror")
        r = PackedShardReader(dst)
        self.assertTrue(np.array_equal(r.get_array("clip-0"), cube_u8))
        self.assertTrue(np.array_equal(r.get_array("clip-1"), cube_f16))
        r.close()

    def test_batched_causal_recurrence_multi_arm_and_folds(self):
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except ImportError:
            self.skipTest("torch not installed in this python")
        from x_sched.perf_kit import batched_causal_recurrence

        class _TinySSM(nn.Module):
            def __init__(self, d_in: int = 4, d_state: int = 6):
                super().__init__()
                self.in_proj = nn.Linear(d_in, d_state)
                self.decay = nn.Parameter(torch.full((d_state,), 0.85))
                self.out_proj = nn.Linear(d_state, 2)

            def forward(self, x_chunk, state):
                # x_chunk: (B_arms, C, d_in), state: (B_arms, d_state)
                ys = []
                s = state
                for t in range(x_chunk.shape[1]):
                    s = s * torch.sigmoid(self.decay) + torch.tanh(self.in_proj(x_chunk[:, t]))
                    ys.append(self.out_proj(s))
                return torch.stack(ys, dim=1), s

        torch.manual_seed(42)
        k_folds, b_arms, total_t = 3, 5, 11
        folds = [_TinySSM() for _ in range(k_folds)]
        x_arms = torch.randn(b_arms, total_t, 4)
        s0 = torch.zeros(k_folds, b_arms, 6)
        valid_lens = [11, 9, 7, 11, 5]

        ys_fast, sf_fast = batched_causal_recurrence(
            x_arms,
            folds,
            init_state=s0,
            chunk_steps=3,
            valid_lengths=valid_lens,
        )
        self.assertEqual(tuple(ys_fast.shape), (k_folds, b_arms, total_t, 2))

        # Compare against per-fold, per-policy, per-frame serial reference for exact numeric parity
        with torch.no_grad():
            for ki, m in enumerate(folds):
                m.eval()
                for bi in range(b_arms):
                    vlen = valid_lens[bi]
                    st = torch.zeros(1, 6)
                    serial_steps = []
                    for ti in range(total_t):
                        if ti < vlen:
                            yt, st = m(x_arms[bi : bi + 1, ti : ti + 1], st)
                            serial_steps.append(yt[0, 0])
                        else:
                            serial_steps.append(torch.zeros(2))
                    ref = torch.stack(serial_steps, dim=0)
                    self.assertTrue(torch.allclose(ys_fast[ki, bi], ref, atol=1e-5))

    def test_three_stage_codec_handoff_and_plan(self):
        from x_sched.perf_kit import (
            build_three_stage_plan,
            codec_worker_env,
            load_handoff_payload,
            run_cpu_codec_handoff,
            x264_single_thread_flags,
        )

        env = codec_worker_env()
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(env["OMP_NUM_THREADS"], "1")
        self.assertEqual(env["X264_THREADS"], "1")
        self.assertIn("threads=1:lookahead_threads=1", x264_single_thread_flags())

        td = tempfile.mkdtemp()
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

    def test_two_stage_npz_gpu_cpu_decoupled_eval_and_plan(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        from x_sched.perf_kit import (
            build_two_stage_eval_plan,
            run_cpu_npz_stage2,
            run_gpu_npz_stage1,
        )

        has_torch = False
        try:
            import torch  # type: ignore

            has_torch = True
        except ImportError:
            pass

        td = tempfile.mkdtemp()
        npz_dir = os.path.join(td, "raw_npz")
        summary_p = os.path.join(td, "summary.json")

        # Build variable-length shards to verify LPT descending scheduling preserves original input order
        items = [("clip_short", 16, 1.5), ("clip_long", 512, 3.5), ("clip_mid", 128, 2.5)]

        def _fake_gpu_fwd(batch):
            outs = []
            for _name, length, val in batch:
                if has_torch:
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

        from x_sched.gates import perf_gate
        from x_sched.kernel import schema

        gate_res = perf_gate.check(plan2, schema.header, WS)
        self.assertEqual(gate_res["problems"], [], gate_res)

    def test_batched_clustered_partial_spearman_ci_exact_and_fast(self):
        try:
            import numpy as np  # type: ignore
        except ImportError:
            self.skipTest("numpy not installed in this python")
        from x_sched.perf_kit import batched_clustered_partial_spearman_ci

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
        from x_sched.perf_kit.paired_stats import _midranks_2d_np
        z = np.column_stack([np.ones(n), _midranks_2d_np(cov.T).T])
        u1 = _midranks_2d_np(arm1[None, :])[0]
        v0 = _midranks_2d_np(ref0[None, :])[0]
        ru = u1 - z @ np.linalg.lstsq(z, u1, rcond=None)[0]
        rv = v0 - z @ np.linalg.lstsq(z, v0, rcond=None)[0]
        exact_rho = float((ru @ rv) / np.sqrt((ru @ ru) * (rv @ rv)))
        self.assertAlmostEqual(r_a1["rho"], exact_rho, places=7)

    def test_api_eval_runner_locked_ledger_tapering_and_complete_subject_commit(self):
        from x_sched.perf_kit import (
            LockedBudgetLedger,
            compute_api_eta,
            run_subject_window_eval,
            tapered_concurrency_limit,
        )

        self.assertEqual(tapered_concurrency_limit(20.0, 1.0, 4, safety_factor=1.25), 4)
        self.assertEqual(tapered_concurrency_limit(2.6, 1.0, 4, safety_factor=1.25), 2)
        self.assertEqual(tapered_concurrency_limit(1.1, 1.0, 4, safety_factor=1.25), 1)
        self.assertEqual(tapered_concurrency_limit(0.8, 1.0, 4, safety_factor=1.25), 0)

        eta = compute_api_eta(
            completed_units=10,
            elapsed_s=100.0,
            remaining_units=0,
            inflight_latencies_s=[30.0, 380.0],
            historical_call_s=[40.0, 60.0],
            settled_usd=8.0,
            reserved_usd=1.5,
            cap_usd=10.0,
            current_window=0,
            max_window=4,
        )
        self.assertEqual(eta["mode"], "draining")
        self.assertEqual(eta["draining_inflight"], 2)
        self.assertGreaterEqual(eta["eta_s"], 380.0, "drain-phase ETA must be bounded below by in-flight P95 tail, not 0s")

        td = tempfile.mkdtemp()
        ledger = LockedBudgetLedger(os.path.join(td, "ledger.json"), cap_usd=2.50)
        out_jsonl = os.path.join(td, "preds.jsonl")
        # 4 subjects x 3 items at $0.30 each ($0.90/subject): $2.50 cap completes at most 2 subjects ($1.80) with zero partial contamination
        subjects = [(f"S{i}", ["q0", "q1", "q2"]) for i in range(4)]

        def _fake_api(sid: str, idx: int, prompt: str):
            time.sleep(0.01)
            return {"prompt": prompt, "ans": f"{sid}-{idx}"}, 0.28

        rep = run_subject_window_eval(
            subjects,
            _fake_api,
            out_jsonl,
            ledger=ledger,
            est_item_usd=0.30,
            max_subject_window=3,
            max_item_concurrency=6,
        )
        self.assertEqual(rep["committed_subjects"], 2)
        self.assertTrue(rep["budget_stopped"])
        self.assertEqual(rep["ledger"]["active_reservations"], 0)
        self.assertLessEqual(rep["ledger"]["settled_usd"], 2.50)

        rows = [json.loads(ln) for ln in open(out_jsonl, encoding="utf-8") if ln.strip()]
        self.assertEqual(len(rows), 6, "only the 2 complete 3-item subjects should persist, with 0 partial rows")
        by_subj: dict[str, list[int]] = {}
        for r in rows:
            by_subj.setdefault(r["subject_id"], []).append(r["item_index"])
        for idxs in by_subj.values():
            self.assertEqual(idxs, [0, 1, 2])

    def test_bwrap_mounts_resolves_multihop_envpack_symlinks(self):
        from x_sched.perf_kit.shared_vllm import bwrap_mounts, bwrap_ro_bind_args

        td = tempfile.mkdtemp()
        # Simulate shared NAS .envpack two-hop symlink chain:
        # venv/bin/python -> ../../nas/.envpack/python/cpython-3.10-shim/bin/python3.10 -> ../../cpython-3.10.12-real/bin/python3.10
        real_dir = os.path.join(td, "nas", ".envpack", "python", "cpython-3.10.12-real", "bin")
        shim_dir = os.path.join(td, "nas", ".envpack", "python", "cpython-3.10-shim", "bin")
        base_home = os.path.join(td, "nas", ".envpack", "base-stdlib", "bin")
        venv_dir = os.path.join(td, "envs", "sm-vllm", "bin")
        for d in (real_dir, shim_dir, base_home, venv_dir):
            os.makedirs(d, exist_ok=True)
        real_py = os.path.join(real_dir, "python3.10")
        with open(real_py, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(real_py, 0o755)
        shim_py = os.path.join(shim_dir, "python3.10")
        os.symlink("../../cpython-3.10.12-real/bin/python3.10", shim_py)
        venv_py = os.path.join(venv_dir, "python")
        os.symlink(shim_py, venv_py)
        with open(os.path.join(td, "envs", "sm-vllm", "pyvenv.cfg"), "w", encoding="utf-8") as fh:
            fh.write(f"home = {base_home}\ninclude-system-site-packages = false\n")

        mounts = bwrap_mounts(venv_py, include_system=False)
        expected_venv = os.path.normpath(os.path.join(td, "envs", "sm-vllm"))
        expected_shim = os.path.normpath(os.path.join(td, "nas", ".envpack", "python", "cpython-3.10-shim"))
        expected_real = os.path.normpath(os.path.join(td, "nas", ".envpack", "python", "cpython-3.10.12-real"))
        expected_base = os.path.normpath(os.path.join(td, "nas", ".envpack", "base-stdlib"))
        for exp in (expected_venv, expected_shim, expected_real, expected_base):
            self.assertTrue(
                any(exp == m or exp.startswith(m.rstrip("/") + "/") for m in mounts),
                f"missing hop root {exp} in {mounts}",
            )
        bind_args = bwrap_ro_bind_args(venv_py, include_system=False)
        self.assertEqual(bind_args[:2], ["--ro-bind", mounts[0]])
        self.assertEqual(len(bind_args), 3 * len(mounts))

    def test_pack_and_stage_bundle_to_local_tmp_idempotent(self):
        from x_sched.perf_kit.shared_vllm import pack_dir_tar_zst, stage_bundle_to_local_tmp

        td = tempfile.mkdtemp()
        src_tb = os.path.join(td, "nas", "toolbox")
        os.makedirs(os.path.join(src_tb, "pkg"), exist_ok=True)
        os.makedirs(os.path.join(src_tb, "mne"), exist_ok=True)
        for i in range(12):
            with open(os.path.join(src_tb, "pkg", f"mod_{i}.py"), "w", encoding="utf-8") as fh:
                fh.write(f"VAL = {i}\n")
        stub_src = os.path.join(src_tb, "mne", "__init__.pyi")
        with open(stub_src, "w", encoding="utf-8") as fh:
            fh.write("def read_raw() -> None: ...\n")
        # Backdate stub mtime to 30 days ago to simulate old Nov 20 file inside archive
        old_ts = time.time() - 30 * 86400
        os.utime(stub_src, (old_ts, old_ts))

        arc = pack_dir_tar_zst(src_tb)
        self.assertTrue(os.path.isfile(arc))
        cache_dir = os.path.join(td, "local_tmp")
        now_before = time.time()
        # Passing directory automatically discovers sibling .tar.zst/.tar.gz archive
        staged1 = stage_bundle_to_local_tmp(src_tb, cache_root=cache_dir)
        staged2 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged1, staged2)
        staged_stub = os.path.join(staged1, "mne", "__init__.pyi")
        self.assertTrue(os.path.isfile(staged_stub))
        # tar -m / _touch_tree must refresh extracted file mtime to current time so tmpwatch (>10d) never deletes it
        self.assertGreaterEqual(os.path.getmtime(staged_stub), now_before - 5.0)

        # Simulate tmpwatch deleting mne/__init__.pyi while leaving .xk_ready intact -> next stage self-heals!
        os.remove(staged_stub)
        self.assertFalse(os.path.exists(staged_stub))
        staged3 = stage_bundle_to_local_tmp(arc, cache_root=cache_dir)
        self.assertEqual(staged3, staged1)
        self.assertTrue(os.path.isfile(staged_stub))


if __name__ == "__main__":
    unittest.main()
