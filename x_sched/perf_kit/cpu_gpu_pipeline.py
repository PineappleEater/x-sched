"""防 CUDA 上下文泄漏与 BLAS 线程自旋的 CPU→GPU 生产消费管线。

根治两类高频生产事故：
1. vision rawpng-f0..f4（2026-11-21）：ProcessPoolExecutor worker 直接跑 device='cuda'，导致 16 个 worker 各建
   一个 CUDA 上下文（单作业白占 ~15 GiB，3 作业叠卡拉起 48 个 CUDA 进程）。
2. exp-batch-cmp-d1f（2026-11-21）：子进程在 import torch/numpy 之后才设 OMP_NUM_THREADS=1，触发 libgomp 自旋吃爆 21 核。

用法：
    results, stats = run_cpu_gpu_pipeline(
        items=records,
        cpu_fn=decode_and_crop_cpu,       # 保证在 CUDA_VISIBLE_DEVICES="" + OMP=1 的纯 CPU worker 中运行
        gpu_batch_fn=forward_batch_gpu,   # 仅在主进程（唯一 1 个 CUDA 上下文）中按批调用
        batch_size=32,
        prefetch_batches=3,
    )
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import multiprocessing as mp
import os
import time
from typing import Any, Callable, Iterable, Sequence

_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def default_cpu_workers(max_cap: int | None = None, reserve_main: int = 1) -> int:
    """返回推荐 CPU worker 数：优先读 `$XP_CPU`，否则读 sched_getaffinity / cpu_count；≥4 核时给主进程 GPU 消费留 1 核。"""
    n = None
    raw = os.environ.get("XP_CPU")
    if raw:
        try:
            n = int(float(raw))
        except ValueError:
            n = None
    if not n:
        try:
            n = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
        except (AttributeError, OSError):
            n = os.cpu_count() or 1
    if n >= 4 and reserve_main > 0:
        n = max(1, n - reserve_main)
    if max_cap is not None:
        n = min(n, int(max_cap))
    return max(1, int(n))


def _safe_cpu_worker_init() -> None:
    """Worker 初始化铁律：屏蔽所有 GPU、锁死单线程 BLAS/OMP、关闭 tokenizer 多线程。"""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for k in _THREAD_ENV_KEYS:
        os.environ[k] = "1"
    # 如果父进程（fork 场景）已经导入 torch，显式限制其 CPU 线程数为 1
    import sys

    if "torch" in sys.modules:
        try:
            sys.modules["torch"].set_num_threads(1)
        except Exception:
            pass


def run_cpu_gpu_pipeline(
    items: Sequence[Any] | Iterable[Any],
    cpu_fn: Callable[[Any], Any],
    gpu_batch_fn: Callable[[list[Any]], Sequence[Any]],
    *,
    workers: int | None = None,
    batch_size: int = 32,
    prefetch_batches: int = 3,
    ordered: bool = True,
    mp_start_method: str = "spawn",
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """有界预取 CPU 预处理 → 单主进程 GPU 批量推理。

    - `workers=0` 时在当前进程内串行执行（方便调试或极小输入）。
    - 默认 `mp_start_method='spawn'`：彻底杜绝父进程已初始化 CUDA 后 fork 子进程继承 CUDA 上下文或死锁。
    - `max_in_flight = batch_size * prefetch_batches` 严格限制内存驻留，不会把 40 GB 数据一次性全解进内存。
    - 返回 `(results, stats)`，stats 自带 `wall_s`、`cpu_wait_s`、`gpu_s`、`gpu_fraction`、`items_per_s`。
    """
    item_list = list(items)
    total = len(item_list)
    if total == 0:
        return [], {"items": 0, "wall_s": 0.0, "cpu_wait_s": 0.0, "gpu_s": 0.0, "gpu_fraction": 0.0, "items_per_s": 0.0, "workers": 0}
    bs = max(1, int(batch_size))
    n_workers = default_cpu_workers() if workers is None else max(0, int(workers))
    n_workers = min(n_workers, total)
    max_in_flight = max(bs, bs * max(1, int(prefetch_batches)))

    t_start = time.perf_counter()
    cpu_wait_s = 0.0
    gpu_s = 0.0
    results: list[Any] = [None] * total if ordered else []
    done_cnt = 0

    def _flush(buf_indices: list[int], buf_vals: list[Any]) -> None:
        nonlocal gpu_s, done_cnt
        t_g = time.perf_counter()
        outs = list(gpu_batch_fn(buf_vals))
        gpu_s += time.perf_counter() - t_g
        if len(outs) != len(buf_vals):
            raise ValueError(f"gpu_batch_fn returned {len(outs)} outputs for batch of {len(buf_vals)}")
        if ordered:
            for idx, val in zip(buf_indices, outs):
                results[idx] = val
        else:
            results.extend(outs)
        done_cnt += len(outs)
        if on_progress is not None:
            on_progress(done_cnt, total)

    if n_workers == 0:
        buf_i: list[int] = []
        buf_v: list[Any] = []
        for idx, it in enumerate(item_list):
            t_c = time.perf_counter()
            v = cpu_fn(it)
            cpu_wait_s += time.perf_counter() - t_c
            buf_i.append(idx)
            buf_v.append(v)
            if len(buf_v) >= bs:
                _flush(buf_i, buf_v)
                buf_i, buf_v = [], []
        if buf_v:
            _flush(buf_i, buf_v)
    else:
        ctx = mp.get_context(mp_start_method)
        with cf.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_safe_cpu_worker_init) as ex:
            next_submit = 0
            in_flight: collections.deque[tuple[int, cf.Future]] = collections.deque()
            pending_set: dict[cf.Future, int] = {}

            def _refill() -> None:
                nonlocal next_submit
                while next_submit < total and len(pending_set) < max_in_flight:
                    fut = ex.submit(cpu_fn, item_list[next_submit])
                    in_flight.append((next_submit, fut))
                    pending_set[fut] = next_submit
                    next_submit += 1

            _refill()
            buf_i = []
            buf_v = []
            while pending_set:
                t_c = time.perf_counter()
                if ordered:
                    idx, fut = in_flight.popleft()
                    v = fut.result()
                    pending_set.pop(fut, None)
                    ready = [(idx, v)]
                else:
                    done_futs, _ = cf.wait(pending_set.keys(), return_when=cf.FIRST_COMPLETED)
                    ready = []
                    for fut in done_futs:
                        idx = pending_set.pop(fut)
                        ready.append((idx, fut.result()))
                cpu_wait_s += time.perf_counter() - t_c
                _refill()
                for idx, v in ready:
                    buf_i.append(idx)
                    buf_v.append(v)
                    if len(buf_v) >= bs:
                        _flush(buf_i, buf_v)
                        buf_i, buf_v = [], []
            if buf_v:
                _flush(buf_i, buf_v)

    wall_s = max(1e-9, time.perf_counter() - t_start)
    stats = {
        "items": total,
        "workers": n_workers,
        "batch_size": bs,
        "wall_s": round(wall_s, 4),
        "cpu_wait_s": round(cpu_wait_s, 4),
        "gpu_s": round(gpu_s, 4),
        "gpu_fraction": round(min(1.0, gpu_s / wall_s), 3),
        "items_per_s": round(total / wall_s, 3),
    }
    return results, stats
