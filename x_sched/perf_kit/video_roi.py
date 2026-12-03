"""Video/image ROI-first preprocessing & dynamic LPT work-stealing CPU pool.

Eliminates four common research bottlenecks:
1. Full-frame 16-bit (`rgb48le`) conversion + full-frame `np.rot90` before cropping a tiny (~6%) ROI;
2. `stream.thread_type="AUTO"` + multi-threaded BLAS/OpenCV inside multi-process workers (core thrashing);
3. Static sharding that puts the two longest videos on the same worker (straggler tails);
4. `PYTHONDONTWRITEBYTECODE=1` on shared slow storage causing multi-minute `STAT=Dl` cold starts.
"""
from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def order_longest_first(
    items: Sequence[T],
    weight_fn: Callable[[T], float] | None = None,
) -> list[tuple[int, T]]:
    """Order items by descending estimated cost (LPT heuristic), returning [(orig_idx, item), ...]."""
    indexed = list(enumerate(items))
    if weight_fn is None:
        return indexed
    return sorted(indexed, key=lambda pair: float(weight_fn(pair[1])), reverse=True)


def clamp_even_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Clamp (x0, y0, x1, y1) inside (width, height) and snap to even YUV420 chroma boundaries."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    w_even = max(2, (int(width) // 2) * 2)
    h_even = max(2, (int(height) // 2) * 2)
    x0 = max(0, min(w_even - 2, (x0 // 2) * 2))
    y0 = max(0, min(h_even - 2, (y0 // 2) * 2))
    x1 = max(x0 + 2, min(w_even, ((x1 + 1) // 2) * 2))
    y1 = max(y0 + 2, min(h_even, ((y1 + 1) // 2) * 2))
    return (x0, y0, x1, y1)


def crop_yuv420_planes(y: Any, u: Any, v: Any, bbox: tuple[int, int, int, int]) -> tuple[Any, Any, Any]:
    """Crop native YUV420 planes BEFORE color conversion, bit-shift, or rotation."""
    h, w = y.shape[:2]
    x0, y0, x1, y1 = clamp_even_bbox(bbox, w, h)
    y_roi = y[y0:y1, x0:x1]
    u_roi = u[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    v_roi = v[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2]
    return y_roi, u_roi, v_roi


def yuv420_roi_to_rgb8(
    y: Any,
    u: Any,
    v: Any,
    bbox: tuple[int, int, int, int],
    *,
    bit_depth: int = 8,
    rot90_k: int = 0,
    bt709: bool = True,
) -> Any:
    """Crop YUV420 ROI first, then downshift bit depth, convert to uint8 RGB, and rotate ONLY the ROI."""
    import numpy as np

    y_r, u_r, v_r = crop_yuv420_planes(y, u, v, bbox)
    shift = max(0, int(bit_depth) - 8)
    if shift > 0:
        yf = y_r.astype(np.float32) * (1.0 / float(1 << shift))
        uf = u_r.astype(np.float32) * (1.0 / float(1 << shift))
        vf = v_r.astype(np.float32) * (1.0 / float(1 << shift))
    else:
        yf = y_r.astype(np.float32)
        uf = u_r.astype(np.float32)
        vf = v_r.astype(np.float32)

    uf = np.repeat(np.repeat(uf, 2, axis=0), 2, axis=1) - 128.0
    vf = np.repeat(np.repeat(vf, 2, axis=0), 2, axis=1) - 128.0
    if bt709:
        r = yf + 1.5748 * vf
        g = yf - 0.187324 * uf - 0.468124 * vf
        b = yf + 1.8556 * uf
    else:
        r = yf + 1.402 * vf
        g = yf - 0.344136 * uf - 0.714136 * vf
        b = yf + 1.772 * uf
    rgb = np.clip(np.stack((r, g, b), axis=-1), 0.0, 255.0).astype(np.uint8)
    k = int(rot90_k) % 4
    if k:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=k))
    return rgb


def ffmpeg_roi_filter(
    bbox: tuple[int, int, int, int],
    *,
    transpose: int | None = None,
    out_size: tuple[int, int] | None = None,
) -> str:
    """Build an FFmpeg `-vf` filtergraph that crops first, then rotates/scales only the ROI."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    w, h = max(2, x1 - x0), max(2, y1 - y0)
    parts = [f"crop={w}:{h}:{x0}:{y0}"]
    if transpose is not None:
        parts.append(f"transpose={int(transpose)}")
    if out_size is not None:
        parts.append(f"scale={int(out_size[0])}:{int(out_size[1])}")
    return ",".join(parts)


def build_nvdec_roi_cmd(
    video_path: str,
    bbox: tuple[int, int, int, int],
    *,
    transpose: int | None = None,
    out_size: tuple[int, int] | None = None,
    hwaccel: str | None = "cuda",
    cuda_device: str | int | None = None,
    max_frames: int | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[list[str], tuple[int, int]]:
    """Build a GIL-deadlock-free FFmpeg NVDEC + ROI crop command, returning `(cmd, (out_h, out_w))`."""
    x0, y0, x1, y1 = (int(v) for v in bbox)
    crop_w, crop_h = max(2, x1 - x0), max(2, y1 - y0)
    if out_size is not None:
        out_w, out_h = int(out_size[0]), int(out_size[1])
    elif transpose in (0, 1, 2, 3):
        out_w, out_h = crop_h, crop_w
    else:
        out_w, out_h = crop_w, crop_h
    vf = ffmpeg_roi_filter(bbox, transpose=transpose, out_size=out_size)
    cmd = [ffmpeg_bin, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if hwaccel:
        cmd += ["-hwaccel", str(hwaccel)]
        if cuda_device is not None:
            cmd += ["-hwaccel_device", str(cuda_device)]
    else:
        cmd += ["-threads", "1"]
    cmd += ["-i", str(video_path), "-vf", vf]
    if max_frames is not None and int(max_frames) > 0:
        cmd += ["-frames:v", str(int(max_frames))]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    return cmd, (out_h, out_w)


def iter_nvdec_roi_frames(
    video_path: str,
    bbox: tuple[int, int, int, int],
    *,
    transpose: int | None = None,
    out_size: tuple[int, int] | None = None,
    hwaccel: str | None = "cuda",
    cuda_device: str | int | None = None,
    max_frames: int | None = None,
    fallback_cpu: bool = True,
    ffmpeg_bin: str = "ffmpeg",
):
    """Subprocess-isolated NVDEC ROI frame generator with safe early `break` cleanup (avoids PyAV `FRAME` GIL deadlock)."""
    import subprocess
    import numpy as np

    modes: list[str | None] = [hwaccel]
    if hwaccel and fallback_cpu:
        modes.append(None)
    last_err = ""
    for gi, mode in enumerate(modes):
        cmd, (out_h, out_w) = build_nvdec_roi_cmd(
            video_path,
            bbox,
            transpose=transpose,
            out_size=out_size,
            hwaccel=mode,
            cuda_device=cuda_device if mode else None,
            max_frames=max_frames,
            ffmpeg_bin=ffmpeg_bin,
        )
        frame_bytes = out_h * out_w * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        yielded = False
        try:
            assert proc.stdout is not None
            while True:
                buf = proc.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    break
                yielded = True
                yield np.frombuffer(buf, dtype=np.uint8).reshape(out_h, out_w, 3).copy()
            rc = proc.wait(timeout=5)
            if yielded or rc == 0:
                return
            err = (proc.stderr.read().decode("utf-8", "replace") if proc.stderr else "").strip()
            last_err = err[-240:] or f"rc={rc}"
            if gi + 1 < len(modes):
                continue
            raise RuntimeError(f"ffmpeg decode failed ({last_err}): {video_path}")
        finally:
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            try:
                if proc.stderr:
                    proc.stderr.close()
            except Exception:
                pass


@dataclass
class DecodeStats:
    """Counters filled in by `iter_frames_tolerant` (readable while/after iterating)."""

    frames: int = 0
    bad_packets: int = 0
    demux_error: str = ""
    errors: list = field(default_factory=list)  # first few error strings, for logs


def _av_error_types(av: Any) -> tuple:
    types: list = []
    err_mod = getattr(av, "error", None)
    for owner, name in ((err_mod, "FFmpegError"), (err_mod, "InvalidDataError"), (av, "AVError")):
        t = getattr(owner, name, None) if owner is not None else None
        if isinstance(t, type) and t not in types:
            types.append(t)
    types.append(ValueError)
    return tuple(types)


def iter_frames_tolerant(
    path: str,
    *,
    pix_fmt: str = "rgb24",
    max_frames: int | None = None,
    stats: DecodeStats | None = None,
    on_bad_packet: Callable[[int, BaseException], None] | None = None,
    thread_type: str | None = None,
):
    """Streaming, fault-tolerant PyAV decoder: yields `(frame_uint8, t_seconds)` one frame at a time.

    Demuxes packet by packet and skips (and counts) packets whose decode raises, instead of crashing the
    whole video; never materialises the clip (a 640x480x4300-frame avi as a float32 list is ~16 GB/worker).
    Frames are `to_ndarray(format=pix_fmt)` (default RGB, HxWx3 uint8, same channel order as the NVDEC path).
    Timestamp = `pts*time_base`, falling back to `index/fps`. Pass `stats=DecodeStats()` to read the
    bad-packet count; `on_bad_packet(packet_index, exc)` is an optional callback. PyAV is imported lazily.
    """
    import av  # lazy: the module imports without PyAV

    st = stats if stats is not None else DecodeStats()
    bad_types = _av_error_types(av)
    container = av.open(path)
    try:
        stream = container.streams.video[0]
        if thread_type:  # default: leave PyAV single-threaded (AUTO/FRAME steal cores / can deadlock)
            stream.thread_type = thread_type
        tb = getattr(stream, "time_base", None)
        tb_f = float(tb) if tb is not None else 0.0
        rate = getattr(stream, "average_rate", None)
        fps = float(rate) if rate else 0.0
        idx = 0
        pkt_i = -1
        it = iter(container.demux(stream))
        while True:
            try:
                packet = next(it)
            except StopIteration:
                break
            except bad_types as exc:  # demux generator is dead after raising; record and stop
                st.bad_packets += 1
                st.demux_error = f"{type(exc).__name__}: {exc}"[:240]
                break
            pkt_i += 1
            try:
                frames = packet.decode()
            except bad_types as exc:
                st.bad_packets += 1
                if len(st.errors) < 5:
                    st.errors.append(f"pkt{pkt_i}: {type(exc).__name__}: {exc}"[:240])
                if on_bad_packet is not None:
                    on_bad_packet(pkt_i, exc)
                continue
            for frame in frames:
                pts = getattr(frame, "pts", None)
                if pts is not None and tb_f:
                    ts = float(pts) * tb_f
                else:
                    ts = idx / fps if fps else float(idx)
                arr = frame.to_ndarray(format=pix_fmt)
                idx += 1
                st.frames = idx
                yield arr, ts
                if max_frames is not None and idx >= max_frames:
                    return
    finally:
        try:
            container.close()
        except Exception:
            pass


def _video_worker_init(extra_env: dict[str, str] | None = None) -> None:
    """Enforce single-threaded decoding and zero CUDA contexts inside each CPU worker."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("PYTHONDONTWRITEBYTECODE", None)
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TORCH_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENCV_FOR_THREADS_NUM",
    ):
        os.environ[k] = "1"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["AV_CODEC_THREAD_TYPE"] = "NONE"
    if extra_env:
        for k, v in extra_env.items():
            os.environ[str(k)] = str(v)


def _timed_call(fn: Callable[[T], R], idx: int, item: T) -> tuple[int, R, float]:
    t0 = time.perf_counter()
    res = fn(item)
    return idx, res, time.perf_counter() - t0


def run_dynamic_pool(
    items: Iterable[T],
    worker_fn: Callable[[T], R],
    *,
    weight_fn: Callable[[T], float] | None = None,
    workers: int | None = None,
    mp_start_method: str = "spawn",
    extra_env: dict[str, str] | None = None,
) -> tuple[list[R], dict[str, Any]]:
    """LPT-sorted dynamic work-stealing CPU pool with single-threaded, CUDA-free workers.

    Results are returned in original input order alongside timing stats.
    """
    seq = list(items)
    n = len(seq)
    if n == 0:
        return [], {"items": 0, "workers": 0, "wall_s": 0.0, "sum_item_s": 0.0, "max_item_s": 0.0, "speedup": 1.0}

    ordered = order_longest_first(seq, weight_fn)
    if workers is None:
        raw = os.environ.get("XP_CPU")
        try:
            avail = max(1, int(float(raw))) if raw else max(1, (os.cpu_count() or 2) - 1)
        except ValueError:
            avail = max(1, (os.cpu_count() or 2) - 1)
        workers = min(n, max(1, avail))
    workers = max(0, int(workers))

    t0 = time.perf_counter()
    results: list[Any] = [None] * n
    item_times: list[float] = []

    if workers <= 0:
        for idx, item in ordered:
            _, res, dt = _timed_call(worker_fn, idx, item)
            results[idx] = res
            item_times.append(dt)
    else:
        ctx = mp.get_context(mp_start_method)
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_video_worker_init,
            initargs=(extra_env,),
        ) as ex:
            futs = [ex.submit(_timed_call, worker_fn, idx, item) for idx, item in ordered]
            for fut in concurrent.futures.as_completed(futs):
                idx, res, dt = fut.result()
                results[idx] = res
                item_times.append(dt)

    wall_s = max(1e-9, time.perf_counter() - t0)
    sum_s = sum(item_times)
    stats = {
        "items": n,
        "workers": workers,
        "wall_s": round(wall_s, 4),
        "sum_item_s": round(sum_s, 4),
        "max_item_s": round(max(item_times) if item_times else 0.0, 4),
        "speedup": round(sum_s / wall_s, 2),
    }
    return results, stats
