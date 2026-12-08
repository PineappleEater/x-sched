"""CPU-to-GPU producer-consumer pipeline preventing CUDA context leaks and BLAS thread spinning.

Prevents two common production failure modes:
1. ProcessPoolExecutor workers touching `device='cuda'`, creating one CUDA context per worker.
2. Child processes setting `OMP_NUM_THREADS=1` after importing torch/numpy, causing libgomp thread oversubscription.

Usage:
    results, stats = run_cpu_gpu_pipeline(
        items=records,
        cpu_fn=decode_and_crop_cpu,       # runs in pure-CPU workers with CUDA_VISIBLE_DEVICES="" + OMP=1
        gpu_batch_fn=forward_batch_gpu,   # invoked in batches on the main process (single CUDA context)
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
    """Return recommended CPU worker count: prefers `$XP_CPU`, else sched_getaffinity/cpu_count; reserves 1 core for GPU main process when >= 4 cores."""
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
    """Worker initializer: hide all GPUs, pin single-threaded BLAS/OMP, disable tokenizer parallelism."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for k in _THREAD_ENV_KEYS:
        os.environ[k] = "1"
    # If the parent process (fork mode) already imported torch, explicitly limit CPU threads to 1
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
    """Bounded-prefetch CPU preprocessing feeding single-process batched GPU inference.

    - `workers=0` runs serially in the current process (for debugging or tiny inputs).
    - Defaults to `mp_start_method='spawn'` so child processes never inherit a parent CUDA context or deadlock.
    - `max_in_flight = batch_size * prefetch_batches` caps resident memory.
    - Returns `(results, stats)` with `wall_s`, `cpu_wait_s`, `gpu_s`, `gpu_fraction`, and `items_per_s`.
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
