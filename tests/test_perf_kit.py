"""tools/perf_kit 全套单测（兼容纯 stdlib 环境与含 numpy/torch 的算力节点）。"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import unittest

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if WS not in sys.path:
    sys.path.insert(0, WS)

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
        self.assertGreater(len(r.shards), 1, "应按 shard_max_bytes 滚出多个分片")
        for i in range(12):
            rec = r.meta(f"rec-{i}")
            self.assertEqual(rec["offset"] % 64, 0, "每条样本须 64 字节对齐")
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
            self.assertEqual(r["cuda_vis"], "", "CPU worker 必须强制隔离 CUDA_VISIBLE_DEVICES")
            self.assertEqual(r["omp"], "1")
            self.assertEqual(r["mkl"], "1")
            self.assertEqual(r["openblas"], "1")

        # workers=0 同步路径与 unordered 路径
        res0, _ = run_cpu_gpu_pipeline(items[:4], _worker_check_env, _gpu_batch_add1, workers=0, batch_size=2)
        self.assertEqual([r["y"] for r in res0], [1, 3, 5, 7])
        res_u, _ = run_cpu_gpu_pipeline(items, _worker_check_env, _gpu_batch_add1, workers=2, batch_size=4, ordered=False)
        self.assertEqual(sorted(r["y"] for r in res_u), [x * 2 + 1 for x in items])

    def test_default_cpu_workers_reads_xp_cpu(self):
        old = os.environ.get("XP_CPU")
        try:
            os.environ["XP_CPU"] = "16"
            self.assertEqual(default_cpu_workers(), 15, "≥4 核时给主进程 GPU 留 1 核")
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
        cmd = build_vllm_cmd("Qwen/Qwen3-8B", port=8012, kv_cache_gib=12.0, max_num_seqs=32, gpu_memory_utilization=0.45)
        self.assertIn("--kv-cache-memory-bytes", cmd)
        self.assertIn(str(12 * 1024**3), cmd)
        self.assertIn("--gpu-memory-utilization", cmd)
        self.assertIn("0.4500", cmd)
        self.assertIn("--enable-prefix-caching", cmd)
        with self.assertRaises(ValueError):
            build_vllm_cmd("Qwen/Qwen3-8B", gpu_memory_utilization=0.95)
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
            self.assertEqual(o["stdout"].strip(), "1", "CUDA_VISIBLE_DEVICES='' 与 OMP_NUM_THREADS='1'")
        st = pool.stats()
        self.assertEqual(st["runs"], 6)
        self.assertLessEqual(st["max_active"], 2, f"活跃沙箱数超上限: {st}")

        # 同步超时保护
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
        # 1.5 Hz 目标信号 + 8 Hz 高频噪声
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
        y = np.full((64, 80), 512, dtype=np.uint16)
        u = np.full((32, 40), 512, dtype=np.uint16)
        v = np.full((32, 40), 512, dtype=np.uint16)
        roi = yuv420_roi_to_rgb8(y, u, v, (11, 7, 31, 47), bit_depth=10, rot90_k=1)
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

        with open(p1, "wb") as fh:
            fh.write(b"fold1-payload-NO")
        bad_sha = verify_manifest(d, mp, check_sha=True)
        self.assertFalse(bad_sha["ok"])
        self.assertEqual(len(bad_sha["sha_mismatch"]), 1)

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
        base, cand, subj = [], [], []
        for s in range(10):
            for w in range(4):
                b_val = 5.0 + 0.1 * s + 0.05 * w
                base.append(b_val)
                cand.append(b_val - 0.8 - 0.02 * (s % 3))
                subj.append(f"S{s:02d}")
        r1 = paired_bootstrap_ci(base, cand, clusters=subj, n_boot=2000, seed=42, higher_is_better=False)
        r2 = paired_bootstrap_ci(base, cand, clusters=subj, n_boot=2000, seed=42, higher_is_better=False)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["n"], 40)
        self.assertEqual(r1["n_clusters"], 10)
        self.assertTrue(r1["significant"])
        self.assertEqual(r1["direction"], "better")
        self.assertLess(r1["ci_high"], 0.0)
        self.assertEqual(r1["win_rate"], 1.0)
        summary = format_paired_summary(r1, metric_name="MAE", digits=3)
        self.assertIn("MAE:", summary)
        self.assertIn("10 clusters", summary)

        p_exact = paired_sign_flip_pvalue(base, cand, clusters=subj)
        self.assertAlmostEqual(p_exact, 2.0 / 1024.0, places=9)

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
        with open(fake_vid, "wb") as fh:
            fh.write(b"00")

        t0 = time.monotonic()
        got = []
        for idx, frm in enumerate(iter_nvdec_roi_frames(fake_vid, (0, 0, 8, 8), out_size=(4, 4), hwaccel=None, ffmpeg_bin=fake_ff)):
            got.append((idx, int(frm[0, 0, 0]), frm.shape))
            if idx == 1:
                break
        elapsed = time.monotonic() - t0
        self.assertEqual(got, [(0, 1, (4, 4, 3)), (1, 2, (4, 4, 3))])
        self.assertLess(elapsed, 2.0)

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


if __name__ == "__main__":
    unittest.main()
