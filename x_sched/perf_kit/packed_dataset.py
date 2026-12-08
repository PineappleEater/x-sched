"""Zero-decode sequential binary shard reader/writer (memmap + manifest).

Use cases: raw image/video datasets, depth/radar/IMU streams, multi-channel biosignal waveforms.
Design:
1. A CPU-only job decodes/preprocesses once into 64-byte-aligned `.bin` shards + `index.json` (with sha256).
2. Training and evaluation open shards read-only via `mmap` (lazily reopened after fork for lock-free zero-copy DataLoader workers).
3. Zero hard external dependencies: works with bytes/memoryview without numpy/torch, and returns zero-copy array/tensor views when installed.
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
    """Write samples sequentially into size-bounded binary shards and atomically commit `index.json` on close."""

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
        """Append one 64-byte-aligned sample and return its integer index."""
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
        """Write a `numpy.ndarray` or `torch.Tensor` (made contiguous, preserving shape and dtype)."""
        mod = type(arr).__module__.split(".")[0]
        if mod == "torch":
            arr = arr.detach().cpu().contiguous()
            dtype = str(arr.dtype).replace("torch.", "")
            shape = list(arr.shape)
            try:
                raw = arr.numpy().tobytes()
            except Exception:
                # bfloat16 cannot convert directly via .numpy(); store raw bytes through a uint16 view
                raw = arr.view(arr.new_empty((), dtype=getattr(__import__("torch"), "uint16")).dtype).numpy().tobytes()
            return self.add_bytes(key, raw, shape=shape, dtype=dtype, meta=meta)
        # numpy array or buffer-like with shape/dtype
        if hasattr(arr, "shape") and hasattr(arr, "dtype") and hasattr(arr, "tobytes"):
            import numpy as np  # type: ignore

            c_arr = np.ascontiguousarray(arr)
            return self.add_bytes(key, c_arr.tobytes(), shape=list(c_arr.shape), dtype=str(c_arr.dtype), meta=meta)
        raise TypeError(f"Unsupported array type: {type(arr)!r}")

    def close(self) -> dict[str, Any]:
        """Flush shards, atomically write `index.json`, and return a summary dict."""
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
    """Read-only zero-copy mmap shard reader (fork-safe: automatically reopens mmaps when PID changes)."""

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
        """Return a zero-copy read-only `memoryview` (delete the view before closing the mmap if needed)."""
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
        """Return a zero-copy read-only `numpy.ndarray` (bfloat16 falls back to uint16; `copy=True` returns a writable copy)."""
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
        """Return a `torch.Tensor` (zero-copy or writable copy, natively supporting bfloat16)."""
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
        """Verify shard existence, byte sizes, and sha256 hashes (`sample_n=None` checks all items)."""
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
    """Dataset wrapper ready for `torch.utils.data.DataLoader(ds, num_workers=$XP_CPU, pin_memory=True, persistent_workers=True)`."""

    def __init__(self, data_dir: str, transform=None, as_tensor: bool = True, copy: bool = True):
        self.data_dir = os.path.abspath(data_dir)
        self.transform = transform
        self.as_tensor = as_tensor
        self.copy = copy
        self._reader: PackedShardReader | None = None
        # Read dataset length once in the main process; workers open mmaps lazily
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


DELTA_MAGIC = b"XKTD\x01"
DELTA_STREAM_MAGIC = b"XKTDS\x01"


def encode_shard_delta(shard_bytes: bytes | bytearray | memoryview, shard_items: list[dict[str, Any]]) -> bytes:
    """Apply lossless temporal delta + multi-byte bit-plane transpose to a single shard (preserving alignment padding for bit-exact sha256)."""
    import math
    import numpy as np  # type: ignore

    mv = memoryview(shard_bytes)
    orig_len = mv.nbytes
    out_buf = bytearray(mv)
    ops: list[list[Any]] = []
    for it in sorted(shard_items, key=lambda r: int(r.get("offset", 0))):
        off, nb = int(it.get("offset", 0)), int(it.get("nbytes", 0))
        dt = str(it.get("dtype", ""))
        sh = it.get("shape")
        esz = _DTYPE_ITEMSIZE.get(dt, 0)
        if esz not in (1, 2, 4) or not isinstance(sh, (list, tuple)) or len(sh) < 2:
            continue
        dims = [int(x) for x in sh]
        if any(x <= 0 for x in dims) or max(dims) < 8 or math.prod(dims) * esz != nb or off < 0 or off + nb > orig_len:
            continue
        u_dt = {1: np.uint8, 2: np.uint16, 4: np.uint32}[esz]
        ax = int(np.argmax(dims))
        u = np.frombuffer(mv[off : off + nb], dtype=u_dt).reshape(dims)
        d = u.copy()
        sc, sp = [slice(None)] * len(dims), [slice(None)] * len(dims)
        sc[ax], sp[ax] = slice(1, None), slice(0, -1)
        d[tuple(sc)] = u[tuple(sc)] - u[tuple(sp)]
        enc_b = d.view(np.uint8).reshape(-1, esz).T.tobytes() if esz > 1 else d.tobytes()
        out_buf[off : off + nb] = enc_b
        ops.append([off, nb, esz, ax, dims])
    hdr = json.dumps({"orig_len": orig_len, "ops": ops}, separators=(",", ":")).encode("utf-8")
    return DELTA_MAGIC + struct.pack("<I", len(hdr)) + hdr + bytes(out_buf)


def decode_shard_delta(blob: bytes | bytearray | memoryview) -> bytes:
    """Invert `encode_shard_delta` to restore the original shard bytes bit-identically."""
    import numpy as np  # type: ignore

    mv = memoryview(blob)
    if mv[:5].tobytes() != DELTA_MAGIC:
        raise ValueError("Invalid XKTD shard delta magic")
    hlen = struct.unpack("<I", mv[5:9])[0]
    meta = json.loads(mv[9 : 9 + hlen].tobytes().decode("utf-8"))
    buf = bytearray(mv[9 + hlen :])
    if len(buf) != int(meta["orig_len"]):
        raise ValueError(f"Decoded buffer size mismatch: {len(buf)} != {meta['orig_len']}")
    for off, nb, esz, ax, dims in meta["ops"]:
        u_dt = {1: np.uint8, 2: np.uint16, 4: np.uint32}[int(esz)]
        sl = memoryview(buf)[off : off + nb]
        if esz > 1:
            d = np.frombuffer(sl, dtype=np.uint8).reshape(esz, -1).T.copy().view(u_dt).reshape(dims)
        else:
            d = np.frombuffer(sl, dtype=u_dt).reshape(dims)
        u = np.cumsum(d, axis=int(ax), dtype=u_dt)
        buf[off : off + nb] = u.tobytes()
    return bytes(buf)


def dump_delta_stream(src_dir: str, out_stream: Any, *, compress: bool = True) -> dict[str, Any]:
    """Encode a PackedShard directory (including auxiliary files) into a lossless delta + zstd/zlib stream for fast cross-node staging."""
    import shutil
    import subprocess
    import zlib

    src = os.path.abspath(src_dir)
    idx_path = os.path.join(src, "index.json")
    with open(idx_path, "rb") as f:
        idx_raw = f.read()
    doc = json.loads(idx_raw.decode("utf-8"))
    by_shard: dict[int, list[dict[str, Any]]] = {}
    for it in doc.get("items") or []:
        by_shard.setdefault(int(it["shard"]), []).append(it)
    shard_files = {s["file"]: i for i, s in enumerate(doc.get("shards") or [])}

    records: list[tuple[str, str, bytes]] = [("raw", "index.json", idx_raw)]
    raw_total = len(idx_raw)
    for fn in sorted(os.listdir(src)):
        if fn == "index.json" or fn.endswith(".tmp"):
            continue
        fp = os.path.join(src, fn)
        if not os.path.isfile(fp):
            continue
        with open(fp, "rb") as fh:
            b = fh.read()
        raw_total += len(b)
        if fn in shard_files:
            records.append(("xktd", fn, encode_shard_delta(b, by_shard.get(shard_files[fn], []))))
        else:
            records.append(("raw", fn, b))

    framing = bytearray()
    for kind, fn, payload in records:
        fn_b = fn.encode("utf-8")
        k_b = kind.encode("ascii")
        framing += struct.pack("<BBHI", len(k_b), 0, len(fn_b), len(payload)) + k_b + fn_b + payload

    if not compress:
        codec = b"none"
        comp = bytes(framing)
    elif shutil.which("zstd"):
        codec = b"zstd"
        comp = subprocess.run(["zstd", "-1", "-q", "-c", "-T2"], input=bytes(framing), capture_output=True, check=True).stdout
    else:
        codec = b"zlib"
        comp = zlib.compress(bytes(framing), level=1)

    out_stream.write(DELTA_STREAM_MAGIC + codec + struct.pack("<Q", len(comp)))
    out_stream.write(comp)
    out_stream.flush()
    return {"raw_bytes": raw_total, "wire_bytes": len(comp) + 18, "codec": codec.decode("ascii"), "ratio": round(raw_total / max(1, len(comp)), 3)}


def load_delta_stream(in_stream: Any, dst_dir: str, *, verify: bool = True) -> dict[str, Any]:
    """Restore a PackedShard directory from a `dump_delta_stream` byte stream (e.g. into `/dev/shm/<name>`) and verify sha256."""
    import subprocess
    import zlib

    def _read_exact(n: int) -> bytes:
        chunks, rem = [], n
        while rem > 0:
            b = in_stream.read(rem)
            if not b:
                raise EOFError(f"Unexpected EOF reading delta stream ({n - rem}/{n} bytes)")
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    head = _read_exact(len(DELTA_STREAM_MAGIC) + 4 + 8)
    if head[: len(DELTA_STREAM_MAGIC)] != DELTA_STREAM_MAGIC:
        raise ValueError("Invalid XKTDS stream magic")
    codec = head[len(DELTA_STREAM_MAGIC) : len(DELTA_STREAM_MAGIC) + 4].decode("ascii")
    clen = struct.unpack("<Q", head[-8:])[0]
    comp = _read_exact(clen)
    if codec == "none":
        framing = comp
    elif codec == "zstd":
        framing = subprocess.run(["zstd", "-d", "-q", "-c"], input=comp, capture_output=True, check=True).stdout
    elif codec == "zlib":
        framing = zlib.decompress(comp)
    else:
        raise ValueError(f"Unsupported codec: {codec!r}")

    dst = os.path.abspath(dst_dir)
    os.makedirs(dst, exist_ok=True)
    mv = memoryview(framing)
    pos, files_written, bytes_written = 0, 0, 0
    while pos < len(mv):
        kl, _, fnl, pl = struct.unpack("<BBHI", mv[pos : pos + 8])
        pos += 8
        kind = mv[pos : pos + kl].tobytes().decode("ascii")
        pos += kl
        fn = mv[pos : pos + fnl].tobytes().decode("utf-8")
        pos += fnl
        if "/" in fn or "\\" in fn or fn in ("", ".", ".."):
            raise ValueError(f"Unsafe filename in delta stream: {fn!r}")
        payload = mv[pos : pos + pl]
        pos += pl
        out_b = decode_shard_delta(payload) if kind == "xktd" else payload.tobytes()
        tmp = os.path.join(dst, f".{fn}.tmp.{os.getpid()}")
        with open(tmp, "wb") as fh:
            fh.write(out_b)
        os.replace(tmp, os.path.join(dst, fn))
        files_written += 1
        bytes_written += len(out_b)

    ver = {"ok": True}
    if verify:
        r = PackedShardReader(dst)
        ver = r.verify()
        r.close()
        if not ver["ok"]:
            raise RuntimeError(f"PackedShard sha256 verification failed on {dst}: {ver['errors']}")
    return {"dst_dir": dst, "files": files_written, "bytes": bytes_written, "verified": ver["ok"]}


def _cli(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog=f"python3 -m {__package__ or 'perf_kit'}.packed_dataset")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_enc = sub.add_parser("pack-delta", help="Encode a PackedShard directory into a delta-compressed stream")
    p_enc.add_argument("src_dir")
    p_enc.add_argument("out_file", nargs="?", default="-", help="Output file path, or '-' for stdout")
    p_enc.add_argument("--no-compress", action="store_true")
    p_dec = sub.add_parser("unpack-delta", help="Restore a PackedShard directory from a delta stream and verify sha256")
    p_dec.add_argument("in_file", help="Input file path, or '-' to read from stdin")
    p_dec.add_argument("dst_dir")
    p_dec.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "pack-delta":
        if args.out_file == "-":
            meta = dump_delta_stream(args.src_dir, sys.stdout.buffer, compress=not args.no_compress)
            sys.stderr.write(json.dumps(meta, ensure_ascii=False) + "\n")
        else:
            with open(args.out_file, "wb") as fh:
                meta = dump_delta_stream(args.src_dir, fh, compress=not args.no_compress)
            print(json.dumps(meta, ensure_ascii=False))
        return 0
    if args.in_file == "-":
        res = load_delta_stream(sys.stdin.buffer, args.dst_dir, verify=not args.no_verify)
    else:
        with open(args.in_file, "rb") as fh:
            res = load_delta_stream(fh, args.dst_dir, verify=not args.no_verify)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
