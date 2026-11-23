"""零解码顺序二进制分片读写器（memmap + manifest）。

适用场景：vision 原始 PNG/AVI、multimodal 深度图/mmWave/IMU、sm 多通道生理波形。
设计原则：
1. 纯 CPU 作业一次性解码/预处理，写入 64 字节对齐的连续 `.bin` 分片 + `index.json`（含 sha256）。
2. 训练与评测按 `mmap` 只读打开（fork 后惰性重开，DataLoader 多 worker 零拷贝、安全无锁）。
3. 零外部硬依赖：无 numpy/torch 时可读写 bytes/memoryview；有 numpy/torch 时自动提供零拷贝数组与张量视图。
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
from typing import Any, Iterator

ALIGN = 64
SCHEMA_VERSION = 1
_DTYPE_ITEMSIZE = {
    "uint8": 1, "int8": 1, "bool": 1,
    "uint16": 2, "int16": 2, "float16": 2, "bfloat16": 2,
    "uint32": 4, "int32": 4, "float32": 4,
    "uint64": 8, "int64": 8, "float64": 8,
}


def _pad_len(offset: int, align: int = ALIGN) -> int:
    rem = offset % align
    return 0 if rem == 0 else align - rem


class PackedShardWriter:
    """将样本顺序写入定长上限的二进制分片，关闭时原子落盘 `index.json`。"""

    def __init__(self, out_dir: str, shard_max_bytes: int = 2 * 1024**3, compute_sha256: bool = True):
        if shard_max_bytes < ALIGN:
            raise ValueError(f"shard_max_bytes must be >= {ALIGN}")
        self.out_dir = os.path.abspath(out_dir)
        self.shard_max_bytes = int(shard_max_bytes)
        self.compute_sha256 = bool(compute_sha256)
        os.makedirs(self.out_dir, exist_ok=True)
        self._shard_idx = -1
        self._fh = None
        self._offset = 0
        self._shards: list[dict[str, Any]] = []
        self._items: list[dict[str, Any]] = []
        self._closed = False

    def __enter__(self) -> "PackedShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self._close_fh()

    def _close_fh(self) -> None:
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None

    def _roll_shard(self) -> None:
        self._close_fh()
        self._shard_idx += 1
        fname = f"shard-{self._shard_idx:05d}.bin"
        fpath = os.path.join(self.out_dir, fname)
        self._fh = open(fpath, "wb")
        self._offset = 0
        self._shards.append({"file": fname, "bytes": 0, "items": 0})

    def add_bytes(
        self,
        key: str,
        payload: bytes | bytearray | memoryview,
        *,
        shape: list[int] | tuple[int, ...] | None = None,
        dtype: str = "bytes",
        meta: dict[str, Any] | None = None,
    ) -> int:
        """写入一条样本（64 字节对齐），返回样本整数下标。"""
        if self._closed:
            raise RuntimeError("PackedShardWriter is already closed")
        mv = memoryview(payload)
        nbytes = mv.nbytes
        if self._fh is None or (self._offset > 0 and self._offset + _pad_len(self._offset) + nbytes > self.shard_max_bytes):
            self._roll_shard()
        pad = _pad_len(self._offset)
        if pad:
            self._fh.write(b"\x00" * pad)
            self._offset += pad
        start = self._offset
        self._fh.write(mv)
        self._offset += nbytes
        self._shards[self._shard_idx]["bytes"] = self._offset
        self._shards[self._shard_idx]["items"] += 1
        rec: dict[str, Any] = {
            "key": str(key),
            "shard": self._shard_idx,
            "offset": start,
            "nbytes": nbytes,
            "dtype": str(dtype),
        }
        if shape is not None:
            rec["shape"] = [int(x) for x in shape]
        if meta:
            rec["meta"] = meta
        if self.compute_sha256:
            rec["sha256"] = hashlib.sha256(mv).hexdigest()[:16]
        idx = len(self._items)
        self._items.append(rec)
        return idx

    def add_array(self, key: str, arr: Any, *, meta: dict[str, Any] | None = None) -> int:
        """写入 numpy.ndarray 或 torch.Tensor（自动连续化、保留 shape 与 dtype）。"""
        mod = type(arr).__module__.split(".")[0]
        if mod == "torch":
            arr = arr.detach().cpu().contiguous()
            dtype = str(arr.dtype).replace("torch.", "")
            shape = list(arr.shape)
            try:
                raw = arr.numpy().tobytes()
            except Exception:
                # bfloat16 无法直接 .numpy()，按 uint16 视图无损存原始字节
                raw = arr.view(arr.new_empty((), dtype=getattr(__import__("torch"), "uint16")).dtype).numpy().tobytes()
            return self.add_bytes(key, raw, shape=shape, dtype=dtype, meta=meta)
        # numpy array or buffer-like with shape/dtype
        if hasattr(arr, "shape") and hasattr(arr, "dtype") and hasattr(arr, "tobytes"):
            import numpy as np  # type: ignore

            c_arr = np.ascontiguousarray(arr)
            return self.add_bytes(key, c_arr.tobytes(), shape=list(c_arr.shape), dtype=str(c_arr.dtype), meta=meta)
        raise TypeError(f"Unsupported array type: {type(arr)!r}")

    def close(self) -> dict[str, Any]:
        """落盘并原子写入 `index.json`，返回摘要字典。"""
        if self._closed:
            return self._summary()
        self._close_fh()
        self._closed = True
        doc = {
            "schema_version": SCHEMA_VERSION,
            "align": ALIGN,
            "n_items": len(self._items),
            "total_bytes": sum(s["bytes"] for s in self._shards),
            "shards": self._shards,
            "items": self._items,
        }
        idx_path = os.path.join(self.out_dir, "index.json")
        tmp = idx_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)
        os.replace(tmp, idx_path)
        return self._summary()

    def _summary(self) -> dict[str, Any]:
        tot = sum(s["bytes"] for s in self._shards)
        return {
            "out_dir": self.out_dir,
            "n_items": len(self._items),
            "n_shards": len(self._shards),
            "total_gib": round(tot / (1024**3), 4),
        }


class PackedShardReader:
    """只读零拷贝 mmap 分片读取器（跨 fork 安全：进程 PID 变化时自动重开 mmap）。"""

    def __init__(self, data_dir: str):
        self.data_dir = os.path.abspath(data_dir)
        idx_path = os.path.join(self.data_dir, "index.json")
        with open(idx_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        self.schema_version = int(doc.get("schema_version", 1))
        self.shards: list[dict[str, Any]] = doc["shards"]
        self.items: list[dict[str, Any]] = doc["items"]
        self.total_bytes: int = int(doc.get("total_bytes") or sum(s["bytes"] for s in self.shards))
        self._key_to_idx: dict[str, int] = {it["key"]: i for i, it in enumerate(self.items)}
        self._pid: int | None = None
        self._fds: dict[int, Any] = {}
        self._mmaps: dict[int, mmap.mmap] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, key: str) -> bool:
        return key in self._key_to_idx

    def index_of(self, key: str) -> int:
        return self._key_to_idx[key]

    def meta(self, idx_or_key: int | str) -> dict[str, Any]:
        idx = self._key_to_idx[idx_or_key] if isinstance(idx_or_key, str) else int(idx_or_key)
        return self.items[idx]

    def _ensure_mmap(self, shard_idx: int) -> mmap.mmap:
        pid = os.getpid()
        if self._pid != pid:
            self.close()
            self._pid = pid
        mm = self._mmaps.get(shard_idx)
        if mm is None:
            fpath = os.path.join(self.data_dir, self.shards[shard_idx]["file"])
            fh = open(fpath, "rb")
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._fds[shard_idx] = fh
            self._mmaps[shard_idx] = mm
        return mm

    def get_view(self, idx_or_key: int | str) -> memoryview:
        """返回零拷贝只读 `memoryview`（调用方使用完若需释放 mmap 请 del 视图）。"""
        rec = self.meta(idx_or_key)
        mm = self._ensure_mmap(rec["shard"])
        off, nb = rec["offset"], rec["nbytes"]
        return memoryview(mm)[off : off + nb]

    def get_bytes(self, idx_or_key: int | str) -> bytes:
        rec = self.meta(idx_or_key)
        mm = self._ensure_mmap(rec["shard"])
        off, nb = rec["offset"], rec["nbytes"]
        return mm[off : off + nb]

    def get_array(self, idx_or_key: int | str, *, copy: bool = False) -> Any:
        """返回零拷贝只读 `numpy.ndarray`（bfloat16 回退 uint16；copy=True 返回可写副本）。"""
        import numpy as np  # type: ignore

        rec = self.meta(idx_or_key)
        mm = self._ensure_mmap(rec["shard"])
        dt_name = rec["dtype"]
        np_dt = np.uint16 if dt_name == "bfloat16" else np.dtype(dt_name)
        arr = np.frombuffer(mm, dtype=np_dt, count=rec["nbytes"] // np_dt.itemsize, offset=rec["offset"])
        if "shape" in rec:
            arr = arr.reshape(rec["shape"])
        return arr.copy() if copy else arr

    def get_tensor(self, idx_or_key: int | str, *, copy: bool = False) -> Any:
        """返回 `torch.Tensor`（零拷贝或可写副本，原生支持 bfloat16）。"""
        import torch  # type: ignore

        rec = self.meta(idx_or_key)
        dt = getattr(torch, rec["dtype"])
        raw = self.get_bytes(idx_or_key) if copy else self.get_view(idx_or_key)
        buf = bytearray(raw) if copy else raw
        t = torch.frombuffer(buf, dtype=dt)
        if "shape" in rec:
            t = t.reshape(rec["shape"])
        return t

    def iter_keys(self) -> Iterator[str]:
        for it in self.items:
            yield it["key"]

    def verify(self, sample_n: int | None = None) -> dict[str, Any]:
        """校验分片存在、尺寸足够以及 sha256 哈希（sample_n=None 校验全量）。"""
        checked = bad = 0
        errors: list[str] = []
        step = 1 if not sample_n or sample_n >= len(self.items) else max(1, len(self.items) // sample_n)
        for i in range(0, len(self.items), step):
            rec = self.items[i]
            checked += 1
            data = self.get_bytes(i)
            if len(data) != rec["nbytes"]:
                bad += 1
                errors.append(f"idx={i} key={rec['key']}: size {len(data)} != {rec['nbytes']}")
                continue
            want = rec.get("sha256")
            if want:
                got = hashlib.sha256(data).hexdigest()[: len(want)]
                if got != want:
                    bad += 1
                    errors.append(f"idx={i} key={rec['key']}: sha256 {got} != {want}")
        return {"ok": bad == 0, "checked": checked, "bad": bad, "errors": errors[:10]}

    def stats(self, seq_bw_gbs: float = 2.0) -> dict[str, Any]:
        gb = self.total_bytes / (1024**3)
        return {
            "data_dir": self.data_dir,
            "n_items": len(self.items),
            "n_shards": len(self.shards),
            "total_gib": round(gb, 4),
            "io_floor_s": round(gb / max(seq_bw_gbs, 1e-6), 3),
        }

    def close(self) -> None:
        for mm in self._mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
        for fh in self._fds.values():
            try:
                fh.close()
            except Exception:
                pass
        self._mmaps.clear()
        self._fds.clear()

    def __del__(self) -> None:
        self.close()


class PackedTorchDataset:
    """直接喂给 `torch.utils.data.DataLoader(ds, num_workers=$XP_CPU, pin_memory=True, persistent_workers=True)`。"""

    def __init__(self, data_dir: str, transform=None, as_tensor: bool = True, copy: bool = True):
        self.data_dir = os.path.abspath(data_dir)
        self.transform = transform
        self.as_tensor = as_tensor
        self.copy = copy
        self._reader: PackedShardReader | None = None
        # 主进程先读一次长度与索引元数据，worker 内惰性建 mmap
        r = PackedShardReader(self.data_dir)
        self._len = len(r)
        r.close()

    def _get_reader(self) -> PackedShardReader:
        if self._reader is None:
            self._reader = PackedShardReader(self.data_dir)
        return self._reader

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int):
        r = self._get_reader()
        x = r.get_tensor(idx, copy=self.copy) if self.as_tensor else r.get_array(idx, copy=self.copy)
        rec = r.meta(idx)
        return self.transform(x, rec) if self.transform is not None else (x, rec)
