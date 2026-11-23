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

from compute_scheduler.perf_kit import (  # noqa: E402
    BoundedSandboxPool,
    PackedShardReader,
    PackedShardWriter,
    build_vllm_cmd,
    default_cpu_workers,
    enable_fast_torch,
    run_cpu_gpu_pipeline,
    verify_numerical_equiv,
)
from compute_scheduler.perf_kit.torch_fast import batched_fft_bandpass, batched_welch_psd  # noqa: E402


# Top-level worker functions (picklable under spawn)
def _worker_check_env(x: int) -> dict:
    return {
        "x": x * 2,
        "cuda_vis": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "mkl": os.environ.get("MKL_NUM_THREADS"),
        "openblas": os.environ.get("OPENBLAS_NUM_THREADS"),
        "pid": os.getpid(),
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


if __name__ == "__main__":
    unittest.main()
