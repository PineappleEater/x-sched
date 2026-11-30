"""GPU-forward / CPU-postprocess decoupling with atomic resumable shard handoff.

Eliminates the classic bottleneck where a GPU script runs 5 seconds of batched
model forward pass and then spends minutes in single-threaded CPU decoding /
filtering / scoring while holding an entire GPU at 0% utilization.

Workflow:
1. GPU stage (`run_gpu_forward_handoff`): executes ONLY batched GPU forward passes
   and writes raw per-item outputs atomically via a bounded background I/O pool
   (with zero-waste skip-existing resume on preemption/retry).
2. CPU stage (`run_cpu_postprocess_handoff`): reads the handed-off raw shards on
   an LPT-ordered, CUDA-isolated, single-thread-BLAS CPU worker pool.
"""
from __future__ import annotations

import concurrent.futures
import functools
import hashlib
import json
import os
import re
import threading
import time
from typing import Any, Callable, Iterable, Sequence, TypeVar

from .video_roi import run_dynamic_pool

T = TypeVar("T")
R = TypeVar("R")

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
_INDEX_FILE = "handoff_index.json"


def safe_shard_stem(key: str) -> str:
    """Map an arbitrary string key to a collision-free, path-traversal-safe filename stem."""
    s = str(key).strip()
    if _SAFE_KEY_RE.match(s) and ".." not in s:
        return s
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("._") or "item"
    digest = hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:80]}__{digest}"


def _atomic_write_bytes(path: str, data: bytes) -> int:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    return len(data)


def _is_ndarray(obj: Any) -> bool:
    return type(obj).__module__ == "numpy" and type(obj).__name__ == "ndarray"


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.split(".")[0] == "torch" and hasattr(obj, "detach") and hasattr(obj, "cpu")


def _to_numpy_array(obj: Any) -> Any:
    import numpy as np  # type: ignore

    if _is_ndarray(obj):
        return obj
    if _is_torch_tensor(obj):
        t = obj.detach().cpu()
        if str(getattr(t, "dtype", "")).endswith("bfloat16"):
            t = t.float()
        return t.numpy()
    return np.asarray(obj)


def to_npz_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        if not payload:
            raise ValueError("npz payload dict must be non-empty")
        return {str(k): _to_numpy_array(v) for k, v in payload.items()}
    return {"pred": _to_numpy_array(payload)}


def save_npz_handoff(
    out_dir: str,
    key: str,
    payload: Any,
    *,
    compressed: bool = False,
) -> tuple[str, int]:
    import numpy as np  # type: ignore

    arrays = to_npz_payload(payload)
    stem = safe_shard_stem(key)
    rel = f"{stem}.npz"
    dst = os.path.join(out_dir, rel)
    tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.npz"
    saver = np.savez_compressed if compressed else np.savez
    try:
        with open(tmp, "wb") as fh:
            saver(fh, **arrays)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    return rel, os.path.getsize(dst)


def _is_ndarray_dict(obj: Any) -> bool:
    return (
        isinstance(obj, dict)
        and bool(obj)
        and all(isinstance(k, str) for k in obj)
        and any(_is_ndarray(v) or _is_torch_tensor(v) for v in obj.values())
    )


def _default_save(out_dir: str, key: str, payload: Any) -> tuple[str, int]:
    """Atomically persist payload (bytes / Tensor / ndarray / dict[str, Tensor|ndarray|...] / JSON) and return (rel_path, size_bytes)."""
    stem = safe_shard_stem(key)
    if isinstance(payload, (bytes, bytearray, memoryview)):
        rel = f"{stem}.bin"
        n = _atomic_write_bytes(os.path.join(out_dir, rel), bytes(payload))
        return rel, n
    if _is_ndarray(payload) or _is_torch_tensor(payload):
        import numpy as np  # type: ignore

        arr = _to_numpy_array(payload)
        rel = f"{stem}.npy"
        dst = os.path.join(out_dir, rel)
        tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.npy"
        try:
            with open(tmp, "wb") as fh:
                np.save(fh, arr)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise
        return rel, os.path.getsize(dst)
    if _is_ndarray_dict(payload):
        return save_npz_handoff(out_dir, key, payload, compressed=False)
    rel = f"{stem}.json"
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    n = _atomic_write_bytes(os.path.join(out_dir, rel), raw)
    return rel, n


def load_handoff_payload(path: str) -> Any:
    """Load a shard written by `_default_save` based on its file extension."""
    low = path.lower()
    if low.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    if low.endswith(".bin"):
        with open(path, "rb") as fh:
            return fh.read()
    if low.endswith(".npy"):
        import numpy as np  # type: ignore

        return np.load(path, allow_pickle=False)
    if low.endswith(".npz"):
        import numpy as np  # type: ignore

        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    with open(path, "rb") as fh:
        return fh.read()


class ShardHandoffStore:
    """Atomic, resumable per-item handoff directory between GPU forward and CPU post-processing."""

    def __init__(self, root_dir: str, *, save_fn: Callable[[str, str, Any], tuple[str, int]] | None = None):
        self.root_dir = os.path.abspath(root_dir)
        os.makedirs(self.root_dir, exist_ok=True)
        self._save_fn = save_fn or _default_save
        self._lock = threading.Lock()
        self._index: dict[str, dict[str, Any]] = {}
        self._load_existing_index()

    def _index_path(self) -> str:
        return os.path.join(self.root_dir, _INDEX_FILE)

    def _load_existing_index(self) -> None:
        idx_p = self._index_path()
        if os.path.isfile(idx_p):
            try:
                with open(idx_p, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                if isinstance(data, dict) and isinstance(data.get("entries"), dict):
                    self._index = dict(data["entries"])
            except (OSError, json.JSONDecodeError):
                self._index = {}

    def existing_rel(self, key: str) -> str | None:
        """Return existing non-empty relative path for `key` if already persisted, else None."""
        entry = self._index.get(key)
        if entry:
            rel = str(entry.get("rel") or "")
            p = os.path.join(self.root_dir, rel)
            if rel and os.path.isfile(p) and os.path.getsize(p) > 0:
                return rel
        stem = safe_shard_stem(key)
        for ext in (".npz", ".npy", ".json", ".bin"):
            rel = f"{stem}{ext}"
            p = os.path.join(self.root_dir, rel)
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                return rel
        return None

    def has(self, key: str) -> bool:
        return self.existing_rel(key) is not None

    def save(self, key: str, payload: Any) -> dict[str, Any]:
        rel, size_bytes = self._save_fn(self.root_dir, key, payload)
        rec = {"key": key, "rel": rel, "bytes": int(size_bytes)}
        with self._lock:
            self._index[key] = rec
        return rec

    def flush_index(self) -> str:
        with self._lock:
            doc = {
                "version": 1,
                "count": len(self._index),
                "entries": dict(self._index),
            }
        raw = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        p = self._index_path()
        _atomic_write_bytes(p, raw)
        return p

    def list_entries(self, ordered_keys: Sequence[str] | None = None) -> list[tuple[str, str]]:
        """Return [(key, abs_path), ...] for all valid persisted shards."""
        if ordered_keys is not None:
            out: list[tuple[str, str]] = []
            for k in ordered_keys:
                rel = self.existing_rel(k)
                if rel is None:
                    raise FileNotFoundError(f"Handoff shard missing for key={k!r} under {self.root_dir}")
                out.append((k, os.path.join(self.root_dir, rel)))
            return out
        if self._index:
            return [
                (k, os.path.join(self.root_dir, str(v["rel"])))
                for k, v in self._index.items()
                if os.path.isfile(os.path.join(self.root_dir, str(v["rel"])))
            ]
        found: list[tuple[str, str]] = []
        for fn in sorted(os.listdir(self.root_dir)):
            if fn == _INDEX_FILE or ".tmp." in fn:
                continue
            p = os.path.join(self.root_dir, fn)
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                found.append((os.path.splitext(fn)[0], p))
        return found


def _save_batch(store: ShardHandoffStore, pairs: list[tuple[str, Any]]) -> int:
    total = 0
    for k, payload in pairs:
        rec = store.save(k, payload)
        total += rec["bytes"]
    return total


def run_gpu_forward_handoff(
    items: Iterable[T],
    forward_batch_fn: Callable[[list[T]], Sequence[Any]],
    out_dir: str,
    *,
    key_fn: Callable[[int, T], str] | None = None,
    batch_size: int = 32,
    skip_existing: bool = True,
    io_workers: int = 2,
    max_inflight_writes: int = 4,
    save_fn: Callable[[str, str, Any], tuple[str, int]] | None = None,
) -> dict[str, Any]:
    """Run GPU forward-only batches and asynchronously persist raw shards to `out_dir`.

    Keeps the GPU fed by overlapping disk serialization on a bounded background thread pool,
    and skips already-persisted non-empty shards on resume (`skip_existing=True`).
    """
    seq = list(items)
    n = len(seq)
    bs = max(1, int(batch_size))
    store = ShardHandoffStore(out_dir, save_fn=save_fn)
    make_key = key_fn or (lambda idx, _item: f"item_{idx:06d}")

    t0 = time.perf_counter()
    todo: list[tuple[str, T]] = []
    skipped = 0
    for idx, item in enumerate(seq):
        k = str(make_key(idx, item))
        if skip_existing:
            rel = store.existing_rel(k)
            if rel is not None:
                p = os.path.join(store.root_dir, rel)
                store._index[k] = {"key": k, "rel": rel, "bytes": os.path.getsize(p)}
                skipped += 1
                continue
        todo.append((k, item))

    gpu_s = 0.0
    io_wait_s = 0.0
    bytes_written = 0
    batches = 0

    if todo:
        iw = max(1, int(io_workers))
        cap = max(1, int(max_inflight_writes))
        pending: list[concurrent.futures.Future[int]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=iw) as io_pool:
            for start in range(0, len(todo), bs):
                chunk = todo[start : start + bs]
                keys = [k for k, _ in chunk]
                batch_items = [it for _, it in chunk]

                tg = time.perf_counter()
                preds = list(forward_batch_fn(batch_items))
                gpu_s += time.perf_counter() - tg
                batches += 1
                if len(preds) != len(batch_items):
                    raise ValueError(
                        f"forward_batch_fn returned {len(preds)} outputs for batch of {len(batch_items)} items"
                    )

                while len(pending) >= cap:
                    tw = time.perf_counter()
                    done_f = pending.pop(0)
                    bytes_written += done_f.result()
                    io_wait_s += time.perf_counter() - tw

                pending.append(io_pool.submit(_save_batch, store, list(zip(keys, preds))))

            for fut in pending:
                tw = time.perf_counter()
                bytes_written += fut.result()
                io_wait_s += time.perf_counter() - tw

    index_path = store.flush_index()
    wall_s = max(1e-9, time.perf_counter() - t0)
    return {
        "total": n,
        "computed": len(todo),
        "skipped": skipped,
        "batches": batches,
        "bytes_written": bytes_written,
        "gpu_s": round(gpu_s, 4),
        "io_wait_s": round(io_wait_s, 4),
        "wall_s": round(wall_s, 4),
        "gpu_fraction": round(gpu_s / wall_s, 4) if todo else 0.0,
        "out_dir": store.root_dir,
        "index_path": index_path,
    }


def _invoke_post_fn(post_fn: Callable[[str, str], R], pair: tuple[str, str]) -> R:
    return post_fn(pair[0], pair[1])


def _entry_filesize(pair: tuple[str, str]) -> float:
    try:
        return float(os.path.getsize(pair[1]))
    except OSError:
        return 0.0


def run_cpu_postprocess_handoff(
    out_dir: str,
    post_fn: Callable[[str, str], R],
    *,
    ordered_keys: Sequence[str] | None = None,
    workers: int | None = None,
    weight_fn: Callable[[tuple[str, str]], float] | None = None,
    mp_start_method: str = "spawn",
    extra_env: dict[str, str] | None = None,
) -> tuple[list[R], dict[str, Any]]:
    """Run CPU-only post-processing over handed-off shards using an LPT, CUDA-free worker pool.

    `post_fn(key, shard_path)` must be a top-level picklable function when `workers != 0`.
    """
    store = ShardHandoffStore(out_dir)
    entries = store.list_entries(ordered_keys=ordered_keys)
    runner = functools.partial(_invoke_post_fn, post_fn)
    return run_dynamic_pool(
        entries,
        runner,
        weight_fn=weight_fn or _entry_filesize,
        workers=workers,
        mp_start_method=mp_start_method,
        extra_env=extra_env,
    )


def codec_worker_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Single-thread codec worker environment with CUDA isolated and BLAS/FFmpeg/x264 pinned to 1 thread."""
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "FFMPEG_THREADS": "1",
        "X264_THREADS": "1",
    }
    if extra_env:
        env.update(extra_env)
    return env


def x264_single_thread_flags() -> list[str]:
    return ["-threads", "1", "-x264-params", "threads=1:lookahead_threads=1"]


def _codec_one_worker(
    codec_fn: Callable[[str, Any], Any],
    root_dir: str,
    save_fn: Callable[[str, str, Any], tuple[str, int]] | None,
    pair: tuple[str, Any],
) -> dict[str, Any]:
    key, item = pair
    payload = codec_fn(key, item)
    store = ShardHandoffStore(root_dir, save_fn=save_fn)
    return store.save(key, payload)


def run_cpu_codec_handoff(
    items: Iterable[T],
    codec_fn: Callable[[str, T], Any],
    out_dir: str,
    *,
    key_fn: Callable[[int, T], str] | None = None,
    workers: int | None = None,
    skip_existing: bool = True,
    weight_fn: Callable[[tuple[str, T]], float] | None = None,
    mp_start_method: str = "spawn",
    save_fn: Callable[[str, str, Any], tuple[str, int]] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Stage 1 CPU-only multi-process codec/crop handoff into a ShardHandoffStore."""
    seq = list(items)
    store = ShardHandoffStore(out_dir, save_fn=save_fn)
    make_key = key_fn or (lambda idx, _item: f"item_{idx:06d}")
    todo: list[tuple[str, T]] = []
    skipped = 0
    for idx, item in enumerate(seq):
        k = str(make_key(idx, item))
        if skip_existing:
            rel = store.existing_rel(k)
            if rel is not None:
                p = os.path.join(store.root_dir, rel)
                store._index[k] = {"key": k, "rel": rel, "bytes": os.path.getsize(p)}
                skipped += 1
                continue
        todo.append((k, item))

    pool_stats: dict[str, Any] = {"workers": 0, "wall_s": 0.0}
    bytes_written = 0
    if todo:
        runner = functools.partial(_codec_one_worker, codec_fn, store.root_dir, save_fn)
        recs, pool_stats = run_dynamic_pool(
            todo,
            runner,
            weight_fn=weight_fn,
            workers=workers,
            mp_start_method=mp_start_method,
            extra_env=codec_worker_env(extra_env),
        )
        for rec in recs:
            store._index[rec["key"]] = rec
            bytes_written += int(rec["bytes"])
    index_path = store.flush_index()
    return {
        "total": len(seq),
        "computed": len(todo),
        "skipped": skipped,
        "bytes_written": bytes_written,
        "out_dir": store.root_dir,
        "index_path": index_path,
        "pool": pool_stats,
    }


def build_three_stage_plan(
    prefix: str,
    *,
    line: str,
    stage1_cmd: str,
    stage2_cmd: str,
    stage3_cmd: str,
    handoff1_rel: str,
    handoff2_rel: str,
    final_outputs: Sequence[str],
    cpu_workers: int = 16,
    gpu_gib: float = 16.0,
    gpu_cpu: int = 8,
    est_s: tuple[int, int, int] = (600, 900, 300),
    card: str = "",
    env_tag: str = "",
    perf_receipt: str = "",
) -> list[dict[str, Any]]:
    """Build a 3-stage decoupled DAG plan (CPU codec -> batched GPU forward -> CPU postprocess)."""
    s1_name = f"{prefix}-s1-codec"
    s2_name = f"{prefix}-s2-gpu"
    s3_name = f"{prefix}-s3-post"
    common_hdr = [f"# line={line}"]
    if card:
        common_hdr.append(f"# card={card}")
    if env_tag:
        common_hdr.append(f"# env={env_tag}")

    h1 = handoff1_rel.strip().lstrip("./")
    h2 = handoff2_rel.strip().lstrip("./")
    outs_s3 = ",".join(x.strip().lstrip("./") for x in final_outputs if x.strip())

    s1_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *common_hdr,
        "# kind=cpu",
        f"# cpu={int(cpu_workers)}",
        f"# workers={int(cpu_workers)}",
        f"# est_s={int(est_s[0])}",
        f"# outputs={h1}",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FFMPEG_THREADS=1 X264_THREADS=1",
        stage1_cmd.strip(),
    ]
    s2_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *common_hdr,
        "# kind=eval",
        "# ckpts=1",
        f"# gpu_gib={float(gpu_gib):g}",
        f"# cpu={int(gpu_cpu)}",
        f"# est_s={int(est_s[1])}",
        f"# after={s1_name}",
        f"# outputs={h2}",
    ]
    if perf_receipt:
        s2_lines.append(f"# perf_receipt={perf_receipt}")
    s2_lines.append(stage2_cmd.strip())

    s3_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *common_hdr,
        "# kind=cpu",
        f"# cpu={int(cpu_workers)}",
        f"# workers={int(cpu_workers)}",
        f"# est_s={int(est_s[2])}",
        f"# after={s2_name}",
        f"# outputs={outs_s3}",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        stage3_cmd.strip(),
    ]
    return [
        {"name": s1_name, "script": "\n".join(s1_lines) + "\n"},
        {"name": s2_name, "script": "\n".join(s2_lines) + "\n"},
        {"name": s3_name, "script": "\n".join(s3_lines) + "\n"},
    ]


def _init_pure_cpu_worker(extra_env: dict[str, str] | None = None) -> None:
    os.environ.update(codec_worker_env(extra_env))


def _npz_stage2_worker(
    post_fn: Callable[[str, dict[str, Any]], R],
    pair: tuple[str, str],
) -> R:
    key, shard_path = pair
    payload = load_handoff_payload(shard_path)
    if not isinstance(payload, dict):
        payload = {"pred": payload}
    return post_fn(key, payload)


def run_gpu_npz_stage1(
    items: Iterable[T],
    forward_batch_fn: Callable[[list[T]], Sequence[Any]],
    out_dir: str,
    *,
    key_fn: Callable[[int, T], str] | None = None,
    batch_size: int = 32,
    compressed: bool = False,
    skip_existing: bool = True,
    io_workers: int = 2,
    max_inflight_writes: int = 4,
) -> dict[str, Any]:
    """Two-stage decoupled eval Stage-1: batched GPU forward only, persisting `.npz` shards and releasing GPU immediately."""
    saver = functools.partial(save_npz_handoff, compressed=compressed)
    return run_gpu_forward_handoff(
        items,
        forward_batch_fn,
        out_dir,
        key_fn=key_fn,
        batch_size=batch_size,
        skip_existing=skip_existing,
        io_workers=io_workers,
        max_inflight_writes=max_inflight_writes,
        save_fn=saver,
    )


def resolve_xp_cpu(default: int = 8) -> int:
    raw = os.environ.get("XP_CPU", "").strip()
    if raw:
        try:
            return max(1, int(float(raw)))
        except ValueError:
            pass
    return max(1, int(os.cpu_count() or default))


def run_cpu_npz_stage2(
    handoff_dir: str,
    post_fn: Callable[[str, dict[str, Any]], R],
    *,
    summary_json_path: str | None = None,
    reduce_fn: Callable[[list[R]], Any] | None = None,
    ordered_keys: Sequence[str] | None = None,
    workers: int | None = None,
    mp_start_method: str = "spawn",
    extra_env: dict[str, str] | None = None,
) -> tuple[list[R], dict[str, Any]]:
    """Two-stage decoupled eval Stage-2: pure-CPU (`--gpu-gib 0`) `ProcessPoolExecutor(max_workers=XP_CPU)` with `OMP_NUM_THREADS=1`."""
    import multiprocessing as mp

    store = ShardHandoffStore(handoff_dir)
    entries = store.list_entries(ordered_keys=ordered_keys)
    n = len(entries)
    eff_workers = resolve_xp_cpu() if workers is None else max(0, int(workers))
    env_cfg = codec_worker_env(extra_env)
    t0 = time.perf_counter()

    if n == 0:
        results: list[R] = []
    elif eff_workers == 0:
        old_env = {k: os.environ.get(k) for k in env_cfg}
        os.environ.update(env_cfg)
        try:
            results = [_npz_stage2_worker(post_fn, pair) for pair in entries]
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    else:
        indexed = list(enumerate(entries))
        indexed.sort(key=lambda iv: -_entry_filesize(iv[1]))
        ctx = mp.get_context(mp_start_method)
        max_w = min(eff_workers, n)
        out_slots: list[Any] = [None] * n
        worker_fn = functools.partial(_npz_stage2_worker, post_fn)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_w,
            mp_context=ctx,
            initializer=_init_pure_cpu_worker,
            initargs=(extra_env,),
        ) as pool:
            fut_map = {pool.submit(worker_fn, pair): orig_idx for orig_idx, pair in indexed}
            for fut in concurrent.futures.as_completed(fut_map):
                out_slots[fut_map[fut]] = fut.result()
        results = out_slots  # type: ignore[assignment]

    wall_s = round(max(1e-9, time.perf_counter() - t0), 4)
    if summary_json_path:
        summary_payload = reduce_fn(results) if reduce_fn is not None else {"count": n, "items": results}
        os.makedirs(os.path.dirname(os.path.abspath(summary_json_path)) or ".", exist_ok=True)
        raw = (json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        _atomic_write_bytes(os.path.abspath(summary_json_path), raw)

    stats = {
        "count": n,
        "workers": eff_workers if n > 0 else 0,
        "wall_s": wall_s,
        "handoff_dir": store.root_dir,
        "summary_json_path": os.path.abspath(summary_json_path) if summary_json_path else None,
    }
    return results, stats


def build_two_stage_eval_plan(
    prefix: str,
    *,
    line: str,
    stage1_gpu_cmd: str,
    stage2_cpu_cmd: str,
    handoff_rel: str,
    final_outputs: Sequence[str],
    gpu_gib: float = 12.0,
    gpu_cpu: int = 8,
    cpu_workers: int = 16,
    ckpts: int = 1,
    est_s: tuple[int, int] = (300, 1800),
    card: str = "",
    env_tag: str = "",
    needs: Sequence[str] = (),
    privacy: str = "normal",
    perf_receipt: str = "",
    perf_probe: bool = False,
) -> list[dict[str, Any]]:
    """Build a 2-stage decoupled eval DAG plan (Stage-1 GPU `.npz` forward -> Stage-2 `--gpu-gib 0` pure-CPU pool)."""
    s1_name = f"{prefix}-s1-gpu"
    s2_name = f"{prefix}-s2-cpu"
    common_hdr = [f"# line={line}"]
    if card:
        common_hdr.append(f"# card={card}")
    if env_tag:
        common_hdr.append(f"# env={env_tag}")
    if privacy and privacy != "normal":
        common_hdr.append(f"# privacy={privacy}")
    needs_csv = ",".join(x.strip() for x in needs if x and x.strip())

    h_rel = handoff_rel.strip().lstrip("./")
    outs_s2 = ",".join(x.strip().lstrip("./") for x in final_outputs if x and x.strip())
    if not outs_s2:
        raise ValueError("final_outputs must contain at least one relative output path")

    s1_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *common_hdr,
        "# kind=eval",
        f"# ckpts={max(1, int(ckpts))}",
        f"# gpu_gib={float(gpu_gib):g}",
        f"# cpu={max(1, int(gpu_cpu))}",
        f"# est_s={max(1, int(est_s[0]))}",
        f"# outputs={h_rel}",
    ]
    if needs_csv:
        s1_lines.append(f"# needs={needs_csv}")
    if perf_probe:
        s1_lines.append("# perf_probe=1")
    elif perf_receipt:
        s1_lines.append(f"# perf_receipt={perf_receipt}")
    s1_lines.append(stage1_gpu_cmd.strip())

    s2_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        *common_hdr,
        "# kind=cpu",
        "# gpu_gib=0",
        f"# cpu={max(1, int(cpu_workers))}",
        "# workers=$XP_CPU",
        f"# est_s={max(1, int(est_s[1]))}",
        f"# after={s1_name}",
        f"# outputs={outs_s2}",
    ]
    if needs_csv:
        s2_lines.append(f"# needs={needs_csv}")
    s2_lines.extend([
        'export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES=""',
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1",
        stage2_cpu_cmd.strip(),
    ])
    return [
        {"name": s1_name, "script": "\n".join(s1_lines) + "\n"},
        {"name": s2_name, "script": "\n".join(s2_lines) + "\n"},
    ]
