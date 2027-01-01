"""perf_kit.cpu_gpu_pipeline: processes that prepare what the GPU needs next."""
import os
import unittest

from x_sched.perf_kit import default_cpu_workers, run_cpu_gpu_pipeline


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


class PipelineTests(unittest.TestCase):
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
