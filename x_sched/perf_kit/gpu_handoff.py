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


def _is_ndarray_dict(obj: Any) -> bool:
    return isinstance(obj, dict) and bool(obj) and all(isinstance(k, str) and _is_ndarray(v) for k, v in obj.items())


def _default_save(out_dir: str, key: str, payload: Any) -> tuple[str, int]:
    """Atomically persist payload (bytes / ndarray / dict[str, ndarray] / JSON) and return (rel_path, size_bytes)."""
    stem = safe_shard_stem(key)
    if isinstance(payload, (bytes, bytearray, memoryview)):
        rel = f"{stem}.bin"
        n = _atomic_write_bytes(os.path.join(out_dir, rel), bytes(payload))
        return rel, n
    if _is_ndarray(payload):
        import numpy as np  # type: ignore

        rel = f"{stem}.npy"
        dst = os.path.join(out_dir, rel)
        tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.npy"
        try:
            with open(tmp, "wb") as fh:
                np.save(fh, payload)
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
        import numpy as np  # type: ignore

        rel = f"{stem}.npz"
        dst = os.path.join(out_dir, rel)
        tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.npz"
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, **payload)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise
        return rel, os.path.getsize(dst)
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
