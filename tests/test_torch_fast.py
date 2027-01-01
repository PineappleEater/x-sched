"""perf_kit.torch_fast: many signals or models in one step on the GPU."""
import contextlib
import math
import sys
import types
import unittest
from unittest import mock

from support.home import new_folder
from support.optional import np, torch

from x_sched.perf_kit import batched_causal_recurrence, enable_fast_torch, recommend_backward_chunk, stack_folds_vmap, verify_numerical_equiv
from x_sched.perf_kit.torch_fast import batched_fft_bandpass, batched_welch_psd, fused_multi_arm_step, probe_fused_step_vram_gib


class SignalTests(unittest.TestCase):
    def test_verify_numerical_equiv_pass_and_fail(self):
        ok = verify_numerical_equiv(lambda x: [x, x * 2.0], lambda x: [x + 1e-6, x * 2.0 - 1e-6], [1.0, 2.5, -3.0], atol=1e-4)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["cases"], 3)
        bad = verify_numerical_equiv(lambda x: x, lambda x: x + 0.1, [1.0, 2.0], atol=1e-4)
        self.assertFalse(bad["ok"])
        self.assertIn("case 0", bad["failed_case"])
        st = enable_fast_torch()
        self.assertIn("torch", st)

    @unittest.skipUnless(np, "needs numpy")
    def test_batched_signal_ops(self):
        fs = 30.0
        t = np.arange(300, dtype=np.float32) / fs
        # 1.5 Hz target signal + 8 Hz high-frequency noise
        sig = np.sin(2 * np.pi * 1.5 * t) + 0.8 * np.sin(2 * np.pi * 8.0 * t)
        batch = np.stack([sig, sig * 2.0], axis=0)
        filt = batched_fft_bandpass(batch, fs, 0.7, 3.0)
        freqs, psd = batched_welch_psd(filt, fs, win_len=150, hop_len=30)
        pk_hz = float(freqs[int(np.argmax(psd[0]))])
        self.assertAlmostEqual(pk_hz, 1.5, delta=0.25)
        if torch:
            tb = torch.from_numpy(batch)
            t_filt = batched_fft_bandpass(tb, fs, 0.7, 3.0)
            t_freqs, t_psd = batched_welch_psd(t_filt, fs, win_len=150, hop_len=30)
            eq = verify_numerical_equiv(lambda: psd, lambda: t_psd, [((), {})], rtol=1e-2, atol=1e-4)
            self.assertTrue(eq["ok"], eq)


class StackTests(unittest.TestCase):
    def setUp(self):
        self.td = new_folder(self)

    def test_nothing_to_stack(self):
        with self.assertRaises(ValueError):
            stack_folds_vmap([])

    @unittest.skipUnless(torch, "needs PyTorch")
    def test_stack_folds_vmap_numerical_equivalence(self):
        torch.manual_seed(0)
        folds = [torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)) for _ in range(5)]
        x = torch.randn(6, 8)
        ens = stack_folds_vmap(folds)
        y_vmap = ens(x)
        with torch.no_grad():
            y_serial = torch.stack([m.eval()(x) for m in folds], dim=0)
        self.assertEqual(tuple(y_vmap.shape), (5, 6, 3))
        self.assertTrue(torch.allclose(y_vmap, y_serial, atol=1e-5))

    @unittest.skipUnless(torch, "needs PyTorch")
    def test_batched_causal_recurrence_multi_arm_and_folds(self):
        class _TinySSM(torch.nn.Module):
            def __init__(self, d_in: int = 4, d_state: int = 6):
                super().__init__()
                self.in_proj = torch.nn.Linear(d_in, d_state)
                self.decay = torch.nn.Parameter(torch.full((d_state,), 0.85))
                self.out_proj = torch.nn.Linear(d_state, 2)

            def forward(self, x_chunk, state):
                # x_chunk: (B_arms, C, d_in), state: (B_arms, d_state)
                ys = []
                s = state
                for t in range(x_chunk.shape[1]):
                    s = s * torch.sigmoid(self.decay) + torch.tanh(self.in_proj(x_chunk[:, t]))
                    ys.append(self.out_proj(s))
                return torch.stack(ys, dim=1), s

        torch.manual_seed(42)
        k_folds, b_arms, total_t = 3, 5, 11
        folds = [_TinySSM() for _ in range(k_folds)]
        x_arms = torch.randn(b_arms, total_t, 4)
        s0 = torch.zeros(k_folds, b_arms, 6)
        valid_lens = [11, 9, 7, 11, 5]

        ys_fast, sf_fast = batched_causal_recurrence(
            x_arms,
            folds,
            init_state=s0,
            chunk_steps=3,
            valid_lengths=valid_lens,
        )
        self.assertEqual(tuple(ys_fast.shape), (k_folds, b_arms, total_t, 2))

        # Compare against per-fold, per-policy, per-frame serial reference for exact numeric parity
        with torch.no_grad():
            for ki, m in enumerate(folds):
                m.eval()
                for bi in range(b_arms):
                    vlen = valid_lens[bi]
                    st = torch.zeros(1, 6)
                    serial_steps = []
                    for ti in range(total_t):
                        if ti < vlen:
                            yt, st = m(x_arms[bi : bi + 1, ti : ti + 1], st)
                            serial_steps.append(yt[0, 0])
                        else:
                            serial_steps.append(torch.zeros(2))
                    ref = torch.stack(serial_steps, dim=0)
                    self.assertTrue(torch.allclose(ys_fast[ki, bi], ref, atol=1e-5))

    def test_recommend_backward_chunk(self):
        self.assertEqual(recommend_backward_chunk(512, 1920, channels=64, n_models=30, vram_budget_gib=14.0)['backward_chunk'], 1)

    def test_several_models_in_one_step(self):
        bwd_chunks = []
        class _T:
            def __init__(self, v, c=1):
                self.v, self.c, self.device = float(v), c, types.SimpleNamespace(type='cuda')
            def detach(self): return self
            def item(self): return self.v
            def any(self): return math.isnan(self.v)
            def sum(self): return self
            def backward(self): bwd_chunks.append(self.c)
        class _M:
            def __init__(self): self._p = _T(1.0)
            def parameters(self): return iter([self._p])
        class _O:
            def zero_grad(self, set_to_none=True): pass
            def step(self): pass
        ft = types.ModuleType('torch')
        ft.bfloat16, ft.float16 = 'bf16', 'fp16'
        ft.cuda = types.SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: int(2 * 1024**3), max_memory_reserved=lambda: int(2.5 * 1024**3),
        )
        ft.amp = types.SimpleNamespace(autocast=lambda device_type, dtype: contextlib.nullcontext())
        ft.isnan = lambda t: _T(float('nan') if math.isnan(t.v) else 0.0)
        ft.stack = lambda xs: _T(sum(x.v for x in xs), c=len(xs))
        ft.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=lambda p, n: None))
        with mock.patch.dict(sys.modules, {'torch': ft}):
            r = fused_multi_arm_step([_M() for _ in range(3)], lambda i, _m: _T(i + 1), _O(), backward_chunk=2)
            self.assertEqual((r['n_models'], bwd_chunks), (3, [2, 1]))
            pr = probe_fused_step_vram_gib([_M() for _ in range(2)], lambda i, _m: _T(i + 1), _O(), backward_chunk=2)
            self.assertEqual(pr['recommended_gpu_gib'], 3.5)
