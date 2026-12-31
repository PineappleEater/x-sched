#!/usr/bin/env python3
"""Frozen probe & training runtime primitives (zero-sync, pinned arena, VRAM packing, signed receipts).

Stdlib-first at import time; PyTorch is imported lazily only when tensor/CUDA helpers run.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

SCHEMA = "xsched_probe_receipt_v1"
PROBE_VERSION = 1
DEFAULT_MIN_CUDA_OVER_WALL = 0.70
DEFAULT_DEAD_ZONE = (0.45, 0.70)
DEFAULT_MAX_TWO_SLOT_RATIO = 1.10

_REQUIRED_RECEIPT_FIELDS = (
    "schema", "probe_version", "verdict", "script_sha256", "step_wall_ms", "cuda_kernel_ms",
    "cuda_over_wall", "cpu_dispatch_gap", "vram_peak_gib", "slot_usable_gib", "vram_frac",
    "in_pack_dead_zone", "h2d_pin_alloc_count", "zero_sync_mode", "diagnostics", "receipt_sig",
)
_ALIGN_BYTES = 64
DEFAULT_MAX_SLOT_BYTES = 2 * 1024**3
_PIN_PATCH_LOCK = threading.RLock()


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdefABCDEF" for c in val)


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _import_torch() -> Any | None:
    try:
        import torch  # type: ignore
        return torch
    except ImportError:
        return None


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val == val and abs(float(val)) != float("inf")


def _buf_is_pinned(buf: Any) -> bool:
    fn = getattr(buf, "is_pinned", None)
    return bool(fn()) if callable(fn) else bool(getattr(buf, "pinned", False))


@contextlib.contextmanager
def count_pin_memory_calls() -> Iterator[dict[str, int]]:
    """Count explicit Tensor.pin_memory() calls inside a block (thread-safe; no-op if torch absent)."""
    stats, torch = {"count": 0}, _import_torch()
    if torch is None or not hasattr(torch, "Tensor") or not hasattr(torch.Tensor, "pin_memory"):
        yield stats
        return
    with _PIN_PATCH_LOCK:
        orig = torch.Tensor.pin_memory
        torch.Tensor.pin_memory = lambda self, *a, **kw: (stats.__setitem__("count", stats["count"] + 1) or orig(self, *a, **kw))
        try:
            yield stats
        finally:
            torch.Tensor.pin_memory = orig


class PinBumpArena:
    """Double-buffered pre-allocated pinned staging arena with zero dynamic allocs after warmup."""

    def __init__(
        self,
        slots: int = 2,
        *,
        initial_bytes: int = 0,
        align: int = _ALIGN_BYTES,
        max_bytes: int | None = DEFAULT_MAX_SLOT_BYTES,
    ) -> None:
        if int(slots) < 1 or int(initial_bytes) < 0 or int(align) < 16:
            raise ValueError("require slots >= 1, initial_bytes >= 0, align >= 16")
        if max_bytes is not None and int(max_bytes) < int(align):
            raise ValueError("require max_bytes is None or max_bytes >= align")
        self.slots, self.initial_bytes, self.align = int(slots), int(initial_bytes), int(align)
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self._slot, self._warmup, self._last_use_pin = 0, True, False
        self._buffers: list[Any | None] = [None] * self.slots
        self._offsets: list[int] = [0] * self.slots
        self._retired: list[list[Any]] = [[] for _ in range(self.slots)]
        self._events: list[Any | None] = [None] * self.slots
        self._high_water_bytes = int(initial_bytes)
        self._warmup_allocs = self._dynamic_pin_allocs = self._reuses = self._total_bytes = 0
        self._auto_wraps = 0
        self._auto_wrap_warned = False

    @property
    def current_slot(self) -> int:
        return self._slot

    @property
    def warmup(self) -> bool:
        return self._warmup

    def set_warmup(self, enabled: bool) -> None:
        self._warmup = bool(enabled)

    def _alloc(self, torch: Any, cap: int, use_pin: bool) -> Any:
        buf = torch.empty(int(cap), dtype=torch.uint8, pin_memory=use_pin)
        if self._warmup:
            self._warmup_allocs += 1
        else:
            self._dynamic_pin_allocs += 1
        return buf

    def _retire(self, slot: int, buf: Any) -> None:
        if self._warmup and self._events[slot] is None:
            return
        q = self._retired[slot]
        q.append(buf)
        if len(q) > 2:
            ev = self._events[slot]
            if ev is not None:
                ev.synchronize()
                self._events[slot] = None
            del q[:-1]

    def begin_profile(self) -> None:
        """End warmup, pre-size/pin cold slots to high-water mark, and reset offsets."""
        if self._warmup and self._high_water_bytes > 0:
            torch = _import_torch()
            if torch is not None:
                cuda_on = hasattr(torch, "cuda") and bool(torch.cuda.is_available())
                use_pin = cuda_on and (self._last_use_pin or any(b is not None for b in self._buffers))
                for s in range(self.slots):
                    buf = self._buffers[s]
                    if buf is None or int(buf.numel()) < self._high_water_bytes or (cuda_on and not _buf_is_pinned(buf)):
                        if buf is not None:
                            self._retire(s, buf)
                        self._buffers[s] = self._alloc(torch, self._high_water_bytes, use_pin)
        self._offsets = [0] * self.slots
        self._warmup = False

    def reset_step(self) -> int:
        """Wait for prior async H2D DMAs on the next slot, then reset its offset and retired buffers."""
        next_slot = (self._slot + 1) % self.slots
        ev = self._events[next_slot]
        if ev is not None:
            ev.synchronize()
            self._events[next_slot] = None
        self._slot = next_slot
        self._offsets[self._slot] = 0
        self._retired[self._slot].clear()
        return self._slot

    def alloc_cpu(self, shape: Sequence[int], dtype: Any, *, slot: int | None = None, use_pin: bool | None = None) -> Any:
        """Reserve an aligned staging view of `(shape, dtype)` in the active slot for zero-copy H2D staging."""
        import torch  # type: ignore

        sh = tuple(int(x) for x in shape)
        numel = math.prod(sh) if sh else 1
        esize = int(getattr(dtype, "itemsize", 0) or torch.empty(1, dtype=dtype).element_size())
        nbytes = numel * esize
        if nbytes == 0:
            return torch.empty(sh, dtype=dtype)
        s = self._slot if slot is None else int(slot) % self.slots
        cuda_on = hasattr(torch, "cuda") and bool(torch.cuda.is_available())
        pin = (cuda_on if use_pin is None else (bool(use_pin) and cuda_on))
        self._last_use_pin = self._last_use_pin or pin
        start = _align_up(self._offsets[s], self.align)
        needed = start + nbytes
        buf = self._buffers[s]
        buf_cap = int(buf.numel()) if buf is not None else 0
        pin_upgrade = bool(buf is not None and pin and not _buf_is_pinned(buf))
        did_wrap = False
        if (
            buf is not None
            and not pin_upgrade
            and needed > buf_cap
            and self.max_bytes is not None
            and needed > self.max_bytes
            and nbytes <= buf_cap
        ):
            # Caller did not call reset_step() (e.g. post-train eval loop).
            # Sync any in-flight H2D DMA on this slot and wrap offset in place instead of doubling
            # pinned host RSS unboundedly.
            ev = self._events[s]
            if ev is not None:
                ev.synchronize()
                self._events[s] = None
            self._retired[s].clear()
            start, self._offsets[s] = 0, nbytes
            self._reuses += 1
            self._auto_wraps += 1
            did_wrap = True
            if not self._auto_wrap_warned:
                self._auto_wrap_warned = True
                import sys as _sys
                _sys.stderr.write(
                    f"[PinBumpArena] WARNING: slot {s} reached max_bytes={self.max_bytes} without reset_step(); "
                    f"auto-syncing and wrapping offset (call reset_step() each iteration)\n"
                )
        elif buf is None or buf_cap < needed or pin_upgrade:
            if buf is not None:
                self._retire(s, buf)
            doubled = min(buf_cap * 2, self.max_bytes) if self.max_bytes is not None else (buf_cap * 2)
            req_cap = needed if (self.max_bytes is None or needed <= self.max_bytes) else nbytes
            cap = max(req_cap, doubled, self.initial_bytes)
            buf = self._alloc(torch, cap, pin)
            self._buffers[s] = buf
            start, self._offsets[s] = 0, nbytes
        else:
            self._reuses += 1
            self._offsets[s] = needed
        hw = nbytes if did_wrap else (min(needed, max(self.max_bytes, nbytes)) if self.max_bytes is not None else needed)
        self._high_water_bytes = max(self._high_water_bytes, hw)
        self._total_bytes += nbytes
        return buf[start : start + nbytes].view(dtype).view(sh)

    def record_slot_event(self, slot: int | None = None) -> None:
        """Record a CUDA event on the active slot after async H2D transfers so reset_step waits safely."""
        torch = _import_torch()
        if torch is None or not (hasattr(torch, "cuda") and torch.cuda.is_available() and hasattr(torch.cuda, "Event")):
            return
        s = self._slot if slot is None else int(slot) % self.slots
        ev = self._events[s] or torch.cuda.Event()
        ev.record()
        self._events[s] = ev

    def h2d(self, tensor: Any, device: Any, *, slot: int | None = None, non_blocking: bool = True) -> Any:
        """Stage a CPU tensor in the active slot's flat uint8 arena; move non-CPU tensors directly."""
        import torch  # type: ignore

        dev = torch.device(device)
        if tensor.device.type != "cpu":
            return tensor if tensor.device == dev else tensor.to(dev, non_blocking=non_blocking)
        src = tensor if tensor.is_contiguous() else tensor.contiguous()
        nbytes = int(src.numel() * src.element_size())
        if nbytes == 0:
            return src.to(dev, non_blocking=non_blocking)
        s = self._slot if slot is None else int(slot) % self.slots
        cuda_on = hasattr(torch, "cuda") and bool(torch.cuda.is_available())
        use_pin = dev.type == "cuda" and cuda_on
        raw = self.alloc_cpu(src.shape, src.dtype, slot=s, use_pin=use_pin)
        raw.copy_(src, non_blocking=False)
        out = raw.to(dev, non_blocking=non_blocking)
        if non_blocking and use_pin:
            self.record_slot_event(s)
        return out

    def stats(self) -> dict[str, int]:
        return {"dynamic_pin_allocs": self._dynamic_pin_allocs, "warmup_allocs": self._warmup_allocs, "reuses": self._reuses,
                "auto_wraps": self._auto_wraps,
                "total_bytes": self._total_bytes, "arena_bytes": sum(int(b.numel()) for b in self._buffers if b is not None)}


class ZeroSyncGuard:
    """Context manager wrapping torch.cuda.set_sync_debug_mode with safe restore."""

    def __init__(self, mode: int = 2) -> None:
        self.mode, self.prev_mode, self.active = int(mode), None, False

    def __enter__(self) -> "ZeroSyncGuard":
        if self.mode == 0:
            return self
        torch = _import_torch()
        if torch is None or not hasattr(torch, "cuda"):
            return self
        cuda = torch.cuda
        if not cuda.is_available() or not hasattr(cuda, "set_sync_debug_mode"):
            return self
        self.prev_mode = int(cuda.get_sync_debug_mode()) if hasattr(cuda, "get_sync_debug_mode") else 0
        cuda.set_sync_debug_mode(self.mode)
        self.active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self.active:
            try:
                torch = _import_torch()
                if torch is not None and hasattr(torch, "cuda") and hasattr(torch.cuda, "set_sync_debug_mode"):
                    torch.cuda.set_sync_debug_mode(0 if self.prev_mode is None else self.prev_mode)
            finally:
                self.active = False
        return False


@dataclasses.dataclass(frozen=True)
class VramPlan:
    gpu_gib: float; usable_gib: float; micro_batch: int; grad_ckpt: bool; estimated_peak_gib: float
    utilization: float; strategy: str; in_dead_zone: bool; slots_per_gpu: int; reason: str


def choose_vram_config(
    gpu_gib: float, base_gib: float, per_sample_gib: float, *, max_batch: int = 16, usable_frac: float = 0.92,
    dead_zone: tuple[float, float] = DEFAULT_DEAD_ZONE, min_mbs_no_gckpt: int = 4,
    gckpt_base_gib: float | None = None, gckpt_per_sample_gib: float | None = None,
) -> VramPlan:
    """Pick micro-batch & grad-ckpt settings that avoid stranding VRAM inside dead_zone."""
    if gpu_gib <= 0 or not (0.0 < usable_frac <= 1.0):
        raise ValueError("gpu_gib must be > 0 and usable_frac in (0, 1]")
    if base_gib < 0 or per_sample_gib < 0 or int(max_batch) < 1:
        raise ValueError("base_gib/per_sample_gib must be >= 0 and max_batch >= 1")
    lo, hi = float(dead_zone[0]), float(dead_zone[1])
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError("dead_zone must satisfy 0 <= lo < hi <= 1")

    usable = float(gpu_gib) * float(usable_frac)
    has_gc = gckpt_base_gib is not None or gckpt_per_sample_gib is not None
    gc_base = float(base_gib if gckpt_base_gib is None else gckpt_base_gib)
    gc_ps = float(per_sample_gib if gckpt_per_sample_gib is None else gckpt_per_sample_gib)

    def _cands(b: float, ps: float, gc: bool) -> list[tuple[int, float, float, bool]]:
        return [(m, b + m * ps, (b + m * ps) / usable, gc) for m in range(1, int(max_batch) + 1) if b + m * ps <= usable]

    no_gc = _cands(float(base_gib), float(per_sample_gib), False)
    with_gc = _cands(gc_base, gc_ps, True) if has_gc else []
    if not no_gc and not with_gc:
        raise ValueError(f"mbs=1 requires {float(base_gib) + float(per_sample_gib):.2f} GiB > usable {usable:.2f} GiB")

    def _mk(cand: tuple[int, float, float, bool], strategy: str, in_dz: bool, slots: int, reason: str) -> VramPlan:
        mbs, peak, frac, forced_gc = cand
        use_gc = forced_gc or (((float(base_gib) + (mbs + 1) * float(per_sample_gib)) > usable) and mbs < int(min_mbs_no_gckpt))
        return VramPlan(round(float(gpu_gib), 4), round(usable, 4), mbs, use_gc, round(peak, 4), round(frac, 4), strategy, in_dz, slots, reason)

    sat_no_gc = [c for c in no_gc if c[2] > hi]
    if sat_no_gc:
        best = sat_no_gc[-1]
        if has_gc and best[0] < int(min_mbs_no_gckpt):
            sat_gc = [c for c in with_gc if c[2] > hi]
            if sat_gc and sat_gc[-1][0] > best[0]:
                return _mk(sat_gc[-1], "saturate_single", False, 1, "grad_ckpt unlocks larger batch above dead zone")
        return _mk(best, "saturate_single", False, 1, f"saturates single slot above {hi:.2f}")
    sat_gc = [c for c in with_gc if c[2] > hi]
    if sat_gc:
        return _mk(sat_gc[-1], "saturate_single", False, 1, f"grad_ckpt saturates single slot above {hi:.2f}")
    coloc_no_gc = [c for c in no_gc if c[2] < lo]
    if coloc_no_gc:
        return _mk(coloc_no_gc[-1], "colocate_two_slot", False, 2, f"stays below {lo:.2f} for 2-slot colocation")
    coloc_gc = [c for c in with_gc if c[2] < lo]
    if coloc_gc:
        return _mk(coloc_gc[-1], "colocate_two_slot", False, 2, f"grad_ckpt stays below {lo:.2f} for 2-slot colocation")
    return _mk(no_gc[-1] if no_gc else with_gc[-1], "dead_zone_needs_evidence", True, 1, f"physically constrained inside [{lo:.2f}, {hi:.2f}]")


def build_two_slot_evidence(
    outcome: str, *, single_step_ms: float | None = None, dual_step_ms: float | None = None,
    oom_gib: float | None = None, attempt_id: str = "", log_sha256: str = "", note: str = "",
) -> dict[str, Any]:
    """Validate and construct 2-slot colocation exemption evidence."""
    kind = str(outcome).strip()
    if kind == "oom":
        ev: dict[str, Any] = {
            "outcome": "oom", "throughput_ratio": None,
            "single_step_ms": None if single_step_ms is None else float(single_step_ms),
            "dual_step_ms": None if dual_step_ms is None else float(dual_step_ms),
            "oom_gib": None if oom_gib is None else float(oom_gib),
            "attempt_id": str(attempt_id).strip(), "log_sha256": str(log_sha256).strip(), "note": str(note),
        }
        ok, err = _validate_two_slot_evidence(ev)
        if not ok:
            raise ValueError(err)
        return ev
    if kind == "throughput_degraded":
        if not (_is_finite_num(single_step_ms) and _is_finite_num(dual_step_ms)):
            raise ValueError("throughput_degraded requires positive finite single_step_ms and dual_step_ms")
        s_ms, d_ms = float(single_step_ms), float(dual_step_ms)  # type: ignore[arg-type]
        if s_ms <= 0.0 or d_ms <= 0.0:
            raise ValueError("single_step_ms and dual_step_ms must be > 0")
        ratio = round((2.0 * s_ms) / d_ms, 4)
        if ratio >= DEFAULT_MAX_TWO_SLOT_RATIO:
            raise ValueError(f"throughput_ratio={ratio:.4f} >= {DEFAULT_MAX_TWO_SLOT_RATIO:.2f}; exemption denied")
        return {"outcome": "throughput_degraded", "throughput_ratio": ratio, "single_step_ms": s_ms, "dual_step_ms": d_ms, "note": str(note)}
    raise ValueError(f"outcome must be 'oom' or 'throughput_degraded', got {outcome!r}")


def _validate_two_slot_evidence(ev: Any) -> tuple[bool, str]:
    if not isinstance(ev, dict) or not ev:
        return False, "two_slot_evidence must be a non-empty dict"
    kind = ev.get("outcome")
    if kind == "oom":
        has_gib = _is_finite_num(ev.get("oom_gib")) and float(ev["oom_gib"]) > 0.0
        has_att = isinstance(ev.get("attempt_id"), str) and bool(ev["attempt_id"].strip())
        has_sha = isinstance(ev.get("log_sha256"), str) and bool(ev["log_sha256"].strip())
        has_note = isinstance(ev.get("note"), str) and len(ev["note"].strip()) >= 8
        if not (has_gib or has_att or has_sha or has_note):
            return False, "oom evidence requires oom_gib > 0, non-empty attempt_id/log_sha256, or note >= 8 chars"
        return True, ""
    if kind == "throughput_degraded":
        s_ms, d_ms = ev.get("single_step_ms"), ev.get("dual_step_ms")
        if not (_is_finite_num(s_ms) and _is_finite_num(d_ms)) or float(s_ms) <= 0.0 or float(d_ms) <= 0.0:
            return False, "throughput_degraded requires positive finite single_step_ms and dual_step_ms"
        exp_ratio = (2.0 * float(s_ms)) / float(d_ms)
        if exp_ratio >= DEFAULT_MAX_TWO_SLOT_RATIO:
            return False, f"step-time throughput ratio {exp_ratio:.4f} >= {DEFAULT_MAX_TWO_SLOT_RATIO:.2f}"
        r = ev.get("throughput_ratio")
        if r is not None:
            if not _is_finite_num(r) or abs(float(r) - exp_ratio) > 0.01:
                return False, f"throughput_ratio={r} inconsistent with 2*single_step_ms/dual_step_ms={exp_ratio:.4f}"
        return True, ""
    return False, f"invalid two_slot_evidence outcome: {kind!r}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_receipt_digest(payload: dict[str, Any]) -> str:
    """Unkeyed SHA-256 integrity digest (not a secret against local forgery); catches edits/stale files."""
    body = {k: v for k, v in payload.items() if k != "receipt_sig"}
    return "sha256:" + hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def sign_probe_receipt(payload: dict[str, Any], *, script_path: str | Path | None = None) -> dict[str, Any]:
    """Attach schema metadata, optional script_sha256, and unkeyed SHA-256 integrity digest."""
    doc = dict(payload)
    doc["schema"], doc["probe_version"] = SCHEMA, PROBE_VERSION
    if script_path is not None and not doc.get("script_sha256"):
        doc["script_sha256"] = sha256_file(script_path)
    doc.pop("receipt_sig", None)
    doc["receipt_sig"] = canonical_receipt_digest(doc)
    return doc


def verify_probe_receipt(payload: Any, *, script_path: str | Path | None = None) -> tuple[bool, list[str]]:
    if not isinstance(payload, dict):
        return False, ["receipt must be a JSON object"]
    errors: list[str] = []
    if payload.get("schema") != SCHEMA:
        errors.append(f"schema mismatch: expected {SCHEMA!r}, got {payload.get('schema')!r}")
    if payload.get("probe_version") != PROBE_VERSION:
        errors.append(f"probe_version mismatch: expected {PROBE_VERSION!r}, got {payload.get('probe_version')!r}")
    errors.extend(f"missing required field: {k}" for k in _REQUIRED_RECEIPT_FIELDS if k not in payload)

    sig = payload.get("receipt_sig")
    if isinstance(sig, str) and sig.startswith("sha256:") and _is_hex64(sig[7:]):
        if not hmac.compare_digest(sig.lower(), canonical_receipt_digest(payload).lower()):
            errors.append("receipt_sig mismatch")
    elif "receipt_sig" in payload:
        errors.append("invalid receipt_sig format")

    got_sha = payload.get("script_sha256")
    if script_path is not None:
        if not _is_hex64(got_sha):
            errors.append("missing or invalid 64-hex script_sha256")
        elif not hmac.compare_digest(got_sha.lower(), sha256_file(script_path).lower()):
            errors.append("script_sha256 mismatch")
    elif got_sha is not None and not _is_hex64(got_sha):
        errors.append("invalid 64-hex script_sha256")
    return not errors, errors


def _merged_cuda_kernel_ms(prof: Any, step_wall_ms: float, fallback_sum_us: float, profile_steps: int) -> float:
    """Compute union of Kineto CUDA kernel intervals so multi-stream overlap is not double-counted."""
    ev_fn = getattr(prof, "events", None)
    intervals: list[tuple[float, float]] = []
    for e in (list(ev_fn()) if callable(ev_fn) else []):
        if getattr(e, "is_user_annotation", False):
            continue
        dt_val, cat = getattr(e, "device_type", None), getattr(e, "cat", None)
        if dt_val is None or not str(dt_val).upper().endswith("CUDA"):
            continue
        if isinstance(cat, str) and cat.strip() and "kernel" not in cat.lower():
            continue
        tr = getattr(e, "time_range", None)
        if tr is not None and getattr(tr, "start", None) is not None and getattr(tr, "end", None) is not None:
            if float(tr.end) > float(tr.start):
                intervals.append((float(tr.start), float(tr.end)))
        elif getattr(e, "start_us", None) is not None and getattr(e, "duration_us", None) is not None and float(e.duration_us) > 0.0:
            intervals.append((float(e.start_us), float(e.start_us) + float(e.duration_us)))
    if not intervals:
        return min(step_wall_ms, (fallback_sum_us / 1000.0) / float(profile_steps))
    intervals.sort()
    total_us, (cur_s, cur_e) = 0.0, intervals[0]
    for s, en in intervals[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, en)
        else:
            total_us += cur_e - cur_s
            cur_s, cur_e = s, en
    return ((total_us + cur_e - cur_s) / 1000.0) / float(profile_steps)


def _profile_with_torch(run_profiled_fn: Callable[[], None], profile_steps: int) -> dict[str, Any]:
    torch = _import_torch()
    if torch is None or not torch.cuda.is_available():
        with count_pin_memory_calls() as pin_calls:
            t0 = time.perf_counter()
            run_profiled_fn()
            wall_ms = ((time.perf_counter() - t0) * 1000.0) / float(profile_steps)
        return {"step_wall_ms": wall_ms, "cuda_kernel_ms": 0.0, "vram_peak_gib": 0.0, "top_cuda_ops": [], "top_cpu_ops": [], "h2d_pin_alloc_count": pin_calls["count"]}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with count_pin_memory_calls() as pin_calls:
        if hasattr(torch.cuda, "Event"):
            ev_s, ev_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev_s.record(); run_profiled_fn(); ev_e.record(); torch.cuda.synchronize()
            wall_ms = float(ev_s.elapsed_time(ev_e)) / float(profile_steps)
        else:
            t0 = time.perf_counter(); run_profiled_fn(); torch.cuda.synchronize()
            wall_ms = ((time.perf_counter() - t0) * 1000.0) / float(profile_steps)
    vram_peak_gib = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=False) as prof:
        run_profiled_fn(); torch.cuda.synchronize()
    avgs = list(prof.key_averages())
    dev_us = lambda e: float((getattr(e, "self_device_time_total", None) if getattr(e, "self_device_time_total", None) is not None else getattr(e, "self_cuda_time_total", None)) or 0.0)
    cpu_us = lambda e: float(getattr(e, "self_cpu_time_total", None) or 0.0)
    top_cuda = sorted(((str(e.key), round(dev_us(e) / (1000.0 * profile_steps), 4)) for e in avgs if dev_us(e) > 0), key=lambda x: x[1], reverse=True)[:5]
    top_cpu = sorted(((str(e.key), round(cpu_us(e) / (1000.0 * profile_steps), 4)) for e in avgs if cpu_us(e) > 0), key=lambda x: x[1], reverse=True)[:5]
    return {
        "step_wall_ms": wall_ms, "cuda_kernel_ms": _merged_cuda_kernel_ms(prof, wall_ms, sum(dev_us(e) for e in avgs), profile_steps),
        "vram_peak_gib": vram_peak_gib, "top_cuda_ops": [{"op": k, "ms": v} for k, v in top_cuda],
        "top_cpu_ops": [{"op": k, "ms": v} for k, v in top_cpu], "h2d_pin_alloc_count": pin_calls["count"],
    }


def run_perf_probe(
    step_fn: Callable[[], Any], *, script_path: str | Path, target_slot_gib: float,
    out_path: str | Path | None = None, warmup_steps: int = 2, profile_steps: int = 5,
    zero_sync_mode: int = 2, arena: PinBumpArena | None = None,
    profiler_fn: Callable[[Callable[[], None]], dict[str, Any]] | None = None,
    two_slot_evidence: dict[str, Any] | None = None, min_cuda_over_wall: float = DEFAULT_MIN_CUDA_OVER_WALL,
    max_cpu_dispatch_gap: float = 0.30, dead_zone: tuple[float, float] = DEFAULT_DEAD_ZONE,
    usable_frac: float = 0.92, vram_peak_gib_override: float | None = None,
) -> dict[str, Any]:
    """Run warmup + profiled steps under ZeroSyncGuard and emit a signed probe receipt."""
    if int(warmup_steps) < 0 or int(profile_steps) < 1:
        raise ValueError("warmup_steps must be >= 0 and profile_steps >= 1")
    if float(target_slot_gib) <= 0 or not (0.0 < float(usable_frac) <= 1.0):
        raise ValueError("target_slot_gib must be > 0 and usable_frac in (0, 1]")
    lo, hi = float(dead_zone[0]), float(dead_zone[1])
    if not (0.0 <= lo < hi <= 1.0):
        raise ValueError("dead_zone must satisfy 0 <= lo < hi <= 1")
    if two_slot_evidence is not None:
        ok_ev, err_ev = _validate_two_slot_evidence(two_slot_evidence)
        if not ok_ev:
            raise ValueError(err_ev)

    if arena is not None:
        arena.set_warmup(True)
    for _ in range(int(warmup_steps)):
        step_fn()

    dyn_before = 0
    if arena is not None:
        arena.begin_profile()
        dyn_before = arena.stats()["dynamic_pin_allocs"]

    def _run_profiled() -> None:
        with ZeroSyncGuard(zero_sync_mode):
            for _ in range(int(profile_steps)):
                step_fn()

    prof = profiler_fn(_run_profiled) if profiler_fn is not None else _profile_with_torch(_run_profiled, int(profile_steps))
    arena_stats = arena.stats() if arena is not None else None
    pin_allocs = int(prof.get("h2d_pin_alloc_count", 0)) + ((arena_stats["dynamic_pin_allocs"] - dyn_before) if arena_stats is not None else 0)
    step_wall_ms = max(0.0, float(prof.get("step_wall_ms", 0.0)))
    cuda_kernel_ms = max(0.0, float(prof.get("cuda_kernel_ms", 0.0)))
    vram_peak_gib = float(prof.get("vram_peak_gib", 0.0) if vram_peak_gib_override is None else vram_peak_gib_override)
    # Multi-stream overlap can push raw cuda_over_wall slightly above 1.0; clamp only cpu_dispatch_gap.
    cuda_over_wall = round(cuda_kernel_ms / max(step_wall_ms, 1e-6), 4)
    cpu_dispatch_gap = round(max(0.0, 1.0 - min(1.0, cuda_over_wall)), 4)
    usable_gib = float(target_slot_gib) * float(usable_frac)
    vram_frac = round(vram_peak_gib / max(usable_gib, 1e-6), 4)
    in_dz = lo <= vram_frac <= hi

    diagnostics: list[dict[str, str]] = []
    if cuda_over_wall < float(min_cuda_over_wall):
        diagnostics.append({"code": "CUDA_UTIL_LOW", "detail": f"cuda_over_wall={cuda_over_wall:.4f} < {min_cuda_over_wall:.2f}"})
    if cpu_dispatch_gap > float(max_cpu_dispatch_gap):
        diagnostics.append({"code": "CPU_DISPATCH_GAP", "detail": f"cpu_dispatch_gap={cpu_dispatch_gap:.4f} > {max_cpu_dispatch_gap:.2f}"})
    if pin_allocs > 0:
        diagnostics.append({"code": "DYNAMIC_PIN_ALLOC", "detail": f"h2d_pin_alloc_count={pin_allocs} > 0"})
    if in_dz and two_slot_evidence is None:
        diagnostics.append({"code": "PACK_DEAD_ZONE_UNPROVEN", "detail": f"vram_frac={vram_frac:.4f} in [{lo:.2f}, {hi:.2f}] without valid two_slot_evidence"})

    receipt = sign_probe_receipt(
        {
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "target_slot_gib": round(float(target_slot_gib), 4), "usable_frac": float(usable_frac),
            "dead_zone": [lo, hi], "warmup_steps": int(warmup_steps), "profile_steps": int(profile_steps),
            "zero_sync_mode": int(zero_sync_mode),
            "sync_guard": "ZERO_SYNC_GUARD_OK" if int(zero_sync_mode) == 2 else ("WARN_ONLY" if int(zero_sync_mode) == 1 else "DISABLED"),
            "verdict": "PASS" if not diagnostics else "FAIL",
            "step_wall_ms": round(step_wall_ms, 4), "cuda_kernel_ms": round(cuda_kernel_ms, 4),
            "cuda_over_wall": cuda_over_wall, "cpu_dispatch_gap": cpu_dispatch_gap,
            "vram_peak_gib": round(vram_peak_gib, 4), "slot_usable_gib": round(usable_gib, 4),
            "vram_frac": vram_frac, "in_pack_dead_zone": in_dz, "h2d_pin_alloc_count": pin_allocs,
            "top_cuda_ops": list(prof.get("top_cuda_ops", [])), "top_cpu_ops": list(prof.get("top_cpu_ops", [])),
            "diagnostics": diagnostics, "two_slot_evidence": two_slot_evidence, "arena_stats": arena_stats,
        },
        script_path=script_path,
    )
    if out_path is not None:
        _atomic_write_json(Path(out_path), receipt)
    return receipt
