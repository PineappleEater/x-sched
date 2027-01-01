#!/usr/bin/env python3
"""Unit tests for x_sched.perf_kit.train_runner (CPU-only, stdlib unittest)."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_THIS = Path(__file__).resolve()
try:
    from x_sched.perf_kit import train_runner as tr
except ImportError:
    if (_THIS.parents[1] / "x_sched").is_dir():
        sys.path.insert(0, str(_THIS.parents[1]))
        from x_sched.perf_kit import train_runner as tr
    else:
        sys.path.insert(0, str(_THIS.parents[2] / "perf_kit"))
        import train_runner as tr  # type: ignore


def _make_fake_torch():
    """Minimal pure-Python torch shim so PinBumpArena tests run even without PyTorch installed."""

    class _Dev:
        def __init__(self, spec):
            self.type = str(spec).split(":")[0]
            self._s = str(spec)

        def __eq__(self, other):
            return isinstance(other, _Dev) and self._s == other._s

    class _Tensor:
        def __init__(self, buf, dtype="f32", shape=None, dev="cpu", pin=False):
            self.buf = buf
            self.dtype = dtype
            self.elem_size = 1 if dtype == "u8" else (8 if dtype == "i64" else 4)
            self.shape = (len(buf) // self.elem_size,) if shape is None else tuple(shape)
            self.device = _Dev(dev)
            self.pinned = bool(pin)

        def is_contiguous(self):
            return True

        def contiguous(self):
            return self

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return self.elem_size

        def __getitem__(self, sl):
            return _Tensor(self.buf[sl], dtype=self.dtype, dev=self.device._s, pin=self.pinned)

        def view(self, arg):
            if isinstance(arg, str):
                return _Tensor(self.buf, dtype=arg, dev=self.device._s, pin=self.pinned)
            return _Tensor(self.buf, dtype=self.dtype, shape=arg, dev=self.device._s, pin=self.pinned)

        def copy_(self, src, non_blocking=False):
            self.buf[:] = src.buf[: len(self.buf)]
            return self

        def to(self, dev, non_blocking=False):
            return self if self.device == dev else _Tensor(bytearray(self.buf), self.dtype, self.shape, dev._s, False)

        def is_pinned(self):
            return self.pinned

        def pin_memory(self):
            return self

    def _empty(n, dtype="u8", pin_memory=False):
        return _Tensor(bytearray(int(n)), dtype=dtype, pin=pin_memory)

    def _tensor(data_bytes, dtype="f32", shape=None, dev="cpu"):
        return _Tensor(bytearray(data_bytes), dtype=dtype, shape=shape, dev=dev)

    return types.SimpleNamespace(
        uint8="u8",
        float32="f32",
        int64="i64",
        device=_Dev,
        Tensor=_Tensor,
        empty=_empty,
        make=_tensor,
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )


class TestPinBumpArena(unittest.TestCase):
    def test_zero_dynamic_allocs_and_slot_rotation(self):
        fake = _make_fake_torch()
        t_a = fake.make(bytes(range(128)) * 4, dtype=fake.float32, shape=(8, 16))
        t_b = fake.make(bytes(range(256)), dtype=fake.int64, shape=(32,))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            out_a = arena.h2d(t_a, "cpu")
            out_b = arena.h2d(t_b, "cpu")
            self.assertEqual(bytes(out_a.buf), bytes(t_a.buf))
            self.assertEqual(bytes(out_b.buf), bytes(t_b.buf))
            self.assertEqual(arena.current_slot, 0)
            self.assertEqual(arena.reset_step(), 1)
            arena.begin_profile()
            self.assertFalse(arena.warmup)

            before = arena.stats()
            self.assertGreaterEqual(before["warmup_allocs"], 1)
            self.assertEqual(before["dynamic_pin_allocs"], 0)

            for step in range(4):
                oa = arena.h2d(t_a, "cpu")
                ob = arena.h2d(t_b, "cpu")
                self.assertEqual(bytes(oa.buf), bytes(t_a.buf))
                self.assertEqual(bytes(ob.buf), bytes(t_b.buf))
                self.assertEqual(arena.reset_step(), (1 + step + 1) % 2)

            after = arena.stats()
            self.assertEqual(after["dynamic_pin_allocs"], 0)
            self.assertGreaterEqual(after["reuses"] - before["reuses"], 8)
            self.assertGreater(after["arena_bytes"], 0)
            self.assertGreater(after["total_bytes"], before["total_bytes"])

    def test_dynamic_alloc_increments_on_post_warmup_growth(self):
        fake = _make_fake_torch()
        small = fake.make(b"\x01" * 64, dtype=fake.float32, shape=(16,))
        big = fake.make(b"\x02" * 16384, dtype=fake.float32, shape=(4096,))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            arena.h2d(small, "cpu")
            arena.reset_step()
            arena.begin_profile()
            self.assertEqual(arena.stats()["dynamic_pin_allocs"], 0)
            arena.h2d(small, "cpu")
            self.assertEqual(arena.stats()["dynamic_pin_allocs"], 0)
            out = arena.h2d(big, "cpu")
            self.assertEqual(bytes(out.buf), bytes(big.buf))
            self.assertGreaterEqual(arena.stats()["dynamic_pin_allocs"], 1)

    def test_count_pin_memory_calls_and_restore(self):
        fake = _make_fake_torch()
        orig = fake.Tensor.pin_memory
        with mock.patch.dict(sys.modules, {"torch": fake}):
            with tr.count_pin_memory_calls() as stats:
                t = fake.empty(8)
                t.pin_memory()
                t.pin_memory()
            self.assertEqual(stats["count"], 2)
            self.assertIs(fake.Tensor.pin_memory, orig)

    def test_run_perf_probe_detects_arena_dynamic_alloc(self):
        fake = _make_fake_torch()
        small = fake.make(b"\x01" * 64, dtype=fake.float32, shape=(16,))
        big = fake.make(b"\x02" * 4096, dtype=fake.float32, shape=(1024,))
        calls = {"n": 0}
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)

            def _step() -> None:
                calls["n"] += 1
                arena.h2d(small if calls["n"] <= 2 else big, "cpu")
                arena.reset_step()

            def _prof(run_fn):
                run_fn()
                return {"step_wall_ms": 100.0, "cuda_kernel_ms": 85.0, "vram_peak_gib": 60.0, "top_cuda_ops": [], "top_cpu_ops": [], "h2d_pin_alloc_count": 0}

            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "train.py"
                sp.write_text("pass\n", encoding="utf-8")
                rec = tr.run_perf_probe(_step, script_path=sp, target_slot_gib=80.0, warmup_steps=2, profile_steps=2, arena=arena, profiler_fn=_prof)
                self.assertEqual(rec["verdict"], "FAIL")
                self.assertIn("DYNAMIC_PIN_ALLOC", {d["code"] for d in rec["diagnostics"]})
                self.assertGreaterEqual(rec["h2d_pin_alloc_count"], 1)

    def test_begin_profile_resets_offsets_without_final_reset_step(self):
        fake = _make_fake_torch()
        t = fake.make(b"\x03" * 128, dtype=fake.float32, shape=(32,))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            arena.h2d(t, "cpu")
            # Intentionally omit reset_step() after warmup.
            arena.begin_profile()
            self.assertEqual(arena._offsets, [0, 0])
            arena.h2d(t, "cpu")
            self.assertEqual(arena.stats()["dynamic_pin_allocs"], 0)

    def test_max_bytes_auto_sync_and_wrap_prevents_unbounded_growth(self):
        fake = _make_fake_torch()
        syncs = {"n": 0}

        class _FakeEvent:
            def record(self):
                return None

            def synchronize(self):
                syncs["n"] += 1

        t = fake.make(b"\x04" * 512, dtype=fake.float32, shape=(128,))
        huge = fake.make(b"\x05" * 3072, dtype=fake.float32, shape=(768,))
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2, initial_bytes=1024, max_bytes=2048)
            arena.h2d(t, "cpu")
            arena.reset_step()
            arena.begin_profile()
            # Simulate a post-train eval loop forgetting reset_step() for 40 iterations.
            for _ in range(40):
                arena._events[arena.current_slot] = _FakeEvent()
                out = arena.h2d(t, "cpu")
                self.assertEqual(bytes(out.buf), bytes(t.buf))
            st = arena.stats()
            self.assertLessEqual(st["arena_bytes"], 2048 * 2)
            self.assertGreater(st["auto_wraps"], 0)
            self.assertGreater(syncs["n"], 0)
            # Single tensor larger than max_bytes still succeeds without doubling past nbytes.
            out_huge = arena.h2d(huge, "cpu")
            self.assertEqual(bytes(out_huge.buf), bytes(huge.buf))
            self.assertEqual(int(arena._buffers[arena.current_slot].numel()), 3072)

    def test_cpu_warmup_reallocates_pinned_when_cuda_becomes_active(self):
        fake = _make_fake_torch()
        t = fake.make(b"\x04" * 128, dtype=fake.float32, shape=(32,))
        cuda_on = {"v": False}
        fake.cuda = types.SimpleNamespace(is_available=lambda: cuda_on["v"])
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            arena.h2d(t, "cpu")
            self.assertFalse(arena._buffers[0].is_pinned())
            cuda_on["v"] = True
            arena.begin_profile()
            self.assertTrue(all(b is not None and b.is_pinned() for b in arena._buffers))
            self.assertEqual(arena.stats()["dynamic_pin_allocs"], 0)

    def test_cross_gpu_skips_d2h_and_reset_step_syncs_event(self):
        fake = _make_fake_torch()
        events_log = []

        class _FakeEvent:
            def __init__(self):
                self.recorded = False

            def record(self):
                self.recorded = True
                events_log.append("record")

            def synchronize(self):
                events_log.append("sync")

        fake.cuda = types.SimpleNamespace(is_available=lambda: True, Event=_FakeEvent)
        cpu_t = fake.make(b"\x05" * 64, dtype=fake.float32, shape=(16,), dev="cpu")
        gpu0_t = fake.make(b"\x06" * 64, dtype=fake.float32, shape=(16,), dev="cuda:0")
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            # Direct cross-GPU move must not allocate or touch CPU staging buffers.
            moved = arena.h2d(gpu0_t, "cuda:1")
            self.assertEqual(moved.device._s, "cuda:1")
            self.assertEqual(arena.stats()["warmup_allocs"], 0)
            self.assertEqual(arena.stats()["total_bytes"], 0)
            # Same-GPU move returns tensor unchanged.
            self.assertIs(arena.h2d(gpu0_t, "cuda:0"), gpu0_t)
            # Async CPU->CUDA H2D records an event; cycling back to slot 0 syncs it.
            out = arena.h2d(cpu_t, "cuda:0", non_blocking=True)
            self.assertEqual(out.device._s, "cuda:0")
            self.assertEqual(events_log, ["record"])
            arena.reset_step()  # -> slot 1 (no event yet)
            self.assertEqual(events_log, ["record"])
            arena.reset_step()  # -> slot 0 (must sync prior DMA!)
            self.assertEqual(events_log, ["record", "sync"])

    def test_retired_buffers_bounded(self):
        fake = _make_fake_torch()
        events = []

        class _FakeEvent:
            def record(self):
                pass

            def synchronize(self):
                events.append("sync")

        fake.cuda = types.SimpleNamespace(is_available=lambda: True, Event=_FakeEvent)
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2)
            arena.h2d(fake.make(b"\x01" * 64, dtype=fake.float32, shape=(16,)), "cuda:0")
            arena.begin_profile()
            for sz in (128, 512, 2048, 8192, 32768):
                arena.h2d(fake.make(b"\x01" * sz, dtype=fake.float32, shape=(sz // 4,)), "cuda:0")
            self.assertLessEqual(len(arena._retired[0]), 2)
            self.assertGreaterEqual(len(events), 1)


class TestZeroSyncGuard(unittest.TestCase):
    def test_cpu_or_disabled_noop(self):
        with tr.ZeroSyncGuard(mode=0) as g0:
            self.assertFalse(g0.active)
        with tr.ZeroSyncGuard(mode=2):
            pass

    def test_mock_cuda_restores_mode_on_exception(self):
        state = {"mode": 1}
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_sync_debug_mode=lambda: state["mode"],
            set_sync_debug_mode=lambda m: state.__setitem__("mode", int(m)),
        )
        with mock.patch.dict(sys.modules, {"torch": types.SimpleNamespace(cuda=fake_cuda)}):
            with self.assertRaises(RuntimeError):
                with tr.ZeroSyncGuard(mode=2) as g:
                    self.assertTrue(g.active)
                    self.assertEqual(state["mode"], 2)
                    raise RuntimeError("boom")
            self.assertEqual(state["mode"], 1)
            self.assertFalse(g.active)


class TestVramConfigAndEvidence(unittest.TestCase):
    def test_saturate_single_when_batch_reaches_above_dead_zone(self):
        plan = tr.choose_vram_config(80.0, 10.0, 12.0, max_batch=16, usable_frac=0.92)
        self.assertEqual(plan.strategy, "saturate_single")
        self.assertFalse(plan.in_dead_zone)
        self.assertEqual(plan.micro_batch, 5)
        self.assertFalse(plan.grad_ckpt)
        self.assertEqual(plan.slots_per_gpu, 1)
        self.assertGreater(plan.utilization, 0.70)

    def test_colocate_two_slot_when_staying_below_dead_zone(self):
        plan = tr.choose_vram_config(80.0, 12.0, 10.0, max_batch=2, usable_frac=0.92)
        self.assertEqual(plan.strategy, "colocate_two_slot")
        self.assertFalse(plan.in_dead_zone)
        self.assertEqual(plan.slots_per_gpu, 2)
        self.assertEqual(plan.micro_batch, 2)
        self.assertFalse(plan.grad_ckpt)
        self.assertLess(plan.utilization, 0.45)

    def test_forced_dead_zone_and_grad_ckpt_escape(self):
        plan = tr.choose_vram_config(80.0, 20.0, 28.0, max_batch=16, usable_frac=0.92)
        self.assertEqual(plan.strategy, "dead_zone_needs_evidence")
        self.assertTrue(plan.in_dead_zone)
        self.assertEqual(plan.micro_batch, 1)
        self.assertTrue(plan.grad_ckpt)

        escaped = tr.choose_vram_config(80.0, 20.0, 28.0, max_batch=16, usable_frac=0.92, gckpt_base_gib=18.0, gckpt_per_sample_gib=12.0)
        self.assertEqual(escaped.strategy, "saturate_single")
        self.assertFalse(escaped.in_dead_zone)
        self.assertTrue(escaped.grad_ckpt)
        self.assertGreater(escaped.utilization, 0.70)

    def test_oom_raises_when_mbs1_exceeds_usable(self):
        with self.assertRaises(ValueError):
            tr.choose_vram_config(40.0, 30.0, 10.0, usable_frac=0.92)

    def test_build_two_slot_evidence(self):
        oom = tr.build_two_slot_evidence("oom", note="slot 2 OOM at 74 GiB")
        self.assertEqual(oom["outcome"], "oom")
        self.assertIsNone(oom["throughput_ratio"])

        deg = tr.build_two_slot_evidence("throughput_degraded", single_step_ms=100.0, dual_step_ms=210.0, note="SM bound")
        self.assertEqual(deg["outcome"], "throughput_degraded")
        self.assertAlmostEqual(deg["throughput_ratio"], round(200.0 / 210.0, 4), places=4)

        with self.assertRaises(ValueError):
            tr.build_two_slot_evidence("throughput_degraded", single_step_ms=100.0, dual_step_ms=170.0)
        with self.assertRaises(ValueError):
            tr.build_two_slot_evidence("throughput_degraded", single_step_ms=100.0, dual_step_ms=0.0)
        with self.assertRaises(ValueError):
            tr.build_two_slot_evidence("guess")


class TestSigningAndProbe(unittest.TestCase):
    def _write_dummy_script(self, td: str, text: str = "print('ok')\n") -> Path:
        p = Path(td) / "train.py"
        p.write_text(text, encoding="utf-8")
        return p

    def test_sign_and_verify_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            sp = self._write_dummy_script(td)
            base = {
                "verdict": "PASS", "step_wall_ms": 100.0, "cuda_kernel_ms": 85.0, "cuda_over_wall": 0.85,
                "cpu_dispatch_gap": 0.15, "vram_peak_gib": 60.0, "slot_usable_gib": 73.6,
                "vram_frac": round(60.0 / 73.6, 4), "in_pack_dead_zone": False, "h2d_pin_alloc_count": 0,
                "zero_sync_mode": 2, "diagnostics": [],
            }
            signed = tr.sign_probe_receipt(base, script_path=sp)
            ok, errs = tr.verify_probe_receipt(signed, script_path=sp)
            self.assertTrue(ok, errs)
            self.assertEqual(len(signed["script_sha256"]), 64)

            tampered_metric = copy.deepcopy(signed)
            tampered_metric["cuda_over_wall"] = 0.99
            ok, errs = tr.verify_probe_receipt(tampered_metric, script_path=sp)
            self.assertFalse(ok)
            self.assertIn("receipt_sig mismatch", errs)

            tampered_sha = copy.deepcopy(signed)
            tampered_sha["script_sha256"] = "0" * 64
            tampered_sha = tr.sign_probe_receipt(tampered_sha)
            ok, errs = tr.verify_probe_receipt(tampered_sha, script_path=sp)
            self.assertFalse(ok)
            self.assertIn("script_sha256 mismatch", errs)

            missing_sig = dict(signed)
            del missing_sig["receipt_sig"]
            ok, errs = tr.verify_probe_receipt(missing_sig, script_path=sp)
            self.assertFalse(ok)
            self.assertTrue(any("receipt_sig" in e for e in errs))

    def test_run_perf_probe_pass_and_atomic_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            sp = self._write_dummy_script(td)
            out_path = Path(td) / "sub" / "receipt.json"
            steps = {"n": 0}

            def _prof(run_fn):
                run_fn()
                return {"step_wall_ms": 100.0, "cuda_kernel_ms": 84.0, "vram_peak_gib": 60.0, "top_cuda_ops": [{"op": "gemm", "ms": 70.0}], "top_cpu_ops": [{"op": "launch", "ms": 5.0}], "h2d_pin_alloc_count": 0}

            rec = tr.run_perf_probe(lambda: steps.__setitem__("n", steps["n"] + 1), script_path=sp, target_slot_gib=80.0, out_path=out_path, warmup_steps=2, profile_steps=5, profiler_fn=_prof)
            self.assertEqual(steps["n"], 7)
            self.assertEqual(rec["verdict"], "PASS")
            self.assertEqual(rec["diagnostics"], [])
            self.assertEqual(rec["sync_guard"], "ZERO_SYNC_GUARD_OK")
            self.assertGreater(rec["vram_frac"], 0.70)
            self.assertNotIn("metrics", rec)

            ok, errs = tr.verify_probe_receipt(json.loads(out_path.read_text(encoding="utf-8")), script_path=sp)
            self.assertTrue(ok, errs)

    def test_run_perf_probe_fail_low_cuda_util_and_pin_alloc(self):
        with tempfile.TemporaryDirectory() as td:
            sp = self._write_dummy_script(td)

            def _prof(run_fn):
                run_fn()
                return {"step_wall_ms": 100.0, "cuda_kernel_ms": 38.7, "vram_peak_gib": 62.0, "top_cuda_ops": [], "top_cpu_ops": [{"op": "pin_memory", "ms": 40.0}], "h2d_pin_alloc_count": 3}

            rec = tr.run_perf_probe(lambda: None, script_path=sp, target_slot_gib=80.0, profiler_fn=_prof)
            self.assertEqual(rec["verdict"], "FAIL")
            self.assertEqual({d["code"] for d in rec["diagnostics"]}, {"CUDA_UTIL_LOW", "CPU_DISPATCH_GAP", "DYNAMIC_PIN_ALLOC"})
            self.assertAlmostEqual(rec["cuda_over_wall"], 0.387, places=3)

    def test_profile_with_torch_multistream_union_and_none_guard(self):
        class _Ev:
            def __init__(self, enable_timing=False):
                self._t = 0.0

            def record(self):
                pass

            def elapsed_time(self, other):
                return 200.0  # 2 steps => 100ms/step

        class _Prof:
            def __init__(self, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def key_averages(self):
                return [
                    types.SimpleNamespace(key="gemm", self_device_time_total=None, self_cuda_time_total=100_000.0, self_cpu_time_total=None),
                    types.SimpleNamespace(key="idle_op", self_device_time_total=None, self_cuda_time_total=None, self_cpu_time_total=5_000.0),
                ]

            def events(self):
                # Two overlapping streams: each step busy [0, 50ms] on s1 and s2 (sum=100ms, union=50ms!).
                return [
                    types.SimpleNamespace(device_type="DeviceType.CUDA", cat="kernel", is_user_annotation=False, time_range=types.SimpleNamespace(start=0.0, end=50_000.0)),
                    types.SimpleNamespace(device_type="DeviceType.CUDA", cat="kernel", is_user_annotation=False, time_range=types.SimpleNamespace(start=0.0, end=50_000.0)),
                    types.SimpleNamespace(device_type="DeviceType.CUDA", cat="kernel", is_user_annotation=False, time_range=types.SimpleNamespace(start=100_000.0, end=150_000.0)),
                    types.SimpleNamespace(device_type="DeviceType.CUDA", cat="kernel", is_user_annotation=False, time_range=types.SimpleNamespace(start=100_000.0, end=150_000.0)),
                    types.SimpleNamespace(device_type="DeviceType.CPU", cat="cpu_op", is_user_annotation=False, time_range=types.SimpleNamespace(start=0.0, end=200_000.0)),
                ]

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: int(60 * (1024 ** 3)),
            Event=_Ev,
            get_sync_debug_mode=lambda: 0,
            set_sync_debug_mode=lambda m: None,
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            profiler=types.SimpleNamespace(ProfilerActivity=types.SimpleNamespace(CPU="CPU", CUDA="CUDA"), profile=_Prof),
        )
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules, {"torch": fake_torch}):
            sp = self._write_dummy_script(td)
            rec = tr.run_perf_probe(lambda: None, script_path=sp, target_slot_gib=80.0, warmup_steps=1, profile_steps=2)
            self.assertAlmostEqual(rec["step_wall_ms"], 100.0, places=3)
            self.assertAlmostEqual(rec["cuda_kernel_ms"], 50.0, places=3)
            self.assertAlmostEqual(rec["cuda_over_wall"], 0.50, places=3)
            self.assertEqual(rec["verdict"], "FAIL")
            self.assertIn("CUDA_UTIL_LOW", {d["code"] for d in rec["diagnostics"]})

    def test_end_to_end_run_perf_probe_to_probe_receipt_gate(self):
        try:
            from x_sched.gates import probe_receipt_gate as prg
        except ImportError:
            scripts_dir = _THIS.parents[2] / "scripts"
            if str(scripts_dir) not in sys.path:
                sys.path.insert(0, str(scripts_dir))
            import probe_receipt_gate as prg  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            sp = self._write_dummy_script(td)

            def _mk(name, cow_ms, vram_gib, pin=0, ev=None):
                out = Path(td) / f"{name}.json"
                tr.run_perf_probe(
                    lambda: None, script_path=sp, target_slot_gib=80.0, out_path=out,
                    profiler_fn=lambda fn: (fn() or {"step_wall_ms": 100.0, "cuda_kernel_ms": cow_ms, "vram_peak_gib": vram_gib, "top_cuda_ops": [], "top_cpu_ops": [], "h2d_pin_alloc_count": pin}),
                    two_slot_evidence=ev,
                )
                return prg.check_probe_receipt(str(out), script_path=str(sp), est_h=1.0, batch_count=4)

            ok_res = _mk("pass", 84.0, 60.0)
            self.assertTrue(ok_res["ok"], ok_res)
            self.assertEqual(ok_res["verdict"], "PASS")

            low_res = _mk("low", 38.7, 60.0)
            self.assertFalse(low_res["ok"])
            self.assertIn("CUDA_UTIL_LOW", low_res["codes"])

            pin_res = _mk("pin", 84.0, 60.0, pin=2)
            self.assertFalse(pin_res["ok"])
            self.assertIn("DYNAMIC_PIN_ALLOC", pin_res["codes"])

            dz_fail = _mk("dz_fail", 84.0, 42.0)
            self.assertFalse(dz_fail["ok"])
            self.assertIn("PACK_DEAD_ZONE_UNPROVEN", dz_fail["codes"])

            dz_oom = _mk("dz_oom", 84.0, 42.0, ev=tr.build_two_slot_evidence("oom", oom_gib=22.4))
            self.assertTrue(dz_oom["ok"], dz_oom)

            dz_deg = _mk("dz_deg", 84.0, 42.0, ev=tr.build_two_slot_evidence("throughput_degraded", single_step_ms=100.0, dual_step_ms=190.0))
            self.assertTrue(dz_deg["ok"], dz_deg)

    def test_run_perf_probe_dead_zone_requires_valid_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            sp = self._write_dummy_script(td)

            def _prof(run_fn):
                run_fn()
                return {"step_wall_ms": 100.0, "cuda_kernel_ms": 82.0, "vram_peak_gib": 42.0, "top_cuda_ops": [], "top_cpu_ops": [], "h2d_pin_alloc_count": 0}

            fail_rec = tr.run_perf_probe(lambda: None, script_path=sp, target_slot_gib=80.0, profiler_fn=_prof)
            self.assertEqual(fail_rec["verdict"], "FAIL")
            self.assertEqual([d["code"] for d in fail_rec["diagnostics"]], ["PACK_DEAD_ZONE_UNPROVEN"])

            pass_oom = tr.run_perf_probe(lambda: None, script_path=sp, target_slot_gib=80.0, profiler_fn=_prof, two_slot_evidence=tr.build_two_slot_evidence("oom", note="OOM on 2-slot"))
            self.assertEqual(pass_oom["verdict"], "PASS")

            pass_deg = tr.run_perf_probe(lambda: None, script_path=sp, target_slot_gib=80.0, profiler_fn=_prof, two_slot_evidence=tr.build_two_slot_evidence("throughput_degraded", single_step_ms=50.0, dual_step_ms=98.0))
            self.assertEqual(pass_deg["verdict"], "PASS")
            self.assertAlmostEqual(pass_deg["two_slot_evidence"]["throughput_ratio"], round(100.0 / 98.0, 4), places=4)

    def test_alloc_cpu_zero_copy_and_record_event(self):
        fake = _make_fake_torch()
        with mock.patch.dict(sys.modules, {"torch": fake}):
            arena = tr.PinBumpArena(slots=2, initial_bytes=256)
            v1 = arena.alloc_cpu((2, 4), fake.float32, use_pin=True)
            self.assertEqual(v1.shape, (2, 4))
            arena.record_slot_event()
            arena.begin_profile()
            v2 = arena.alloc_cpu((2, 4), fake.float32, use_pin=True)
            self.assertEqual(v2.shape, (2, 4))
            arena.record_slot_event()
            self.assertEqual(arena.stats()["dynamic_pin_allocs"], 0)
            self.assertGreaterEqual(arena.stats()["reuses"], 1)
            self.assertEqual(arena.stats()["total_bytes"], 64)
            arena.reset_step()


if __name__ == "__main__":
    unittest.main()
