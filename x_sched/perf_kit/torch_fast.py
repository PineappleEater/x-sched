"""PyTorch fast-path helpers, batched vectorized signal operators, and numerical equivalence verification.

Design:
1. One-line enablement for TF32, cuDNN benchmark, bf16 autocast, and safe `torch.compile`.
2. Vectorized frequency-domain bandpass filtering and Welch PSD over `(..., T)` tensors (PyTorch GPU/CPU or NumPy),
   replacing per-window Python loops over SciPy.
3. `verify_numerical_equiv()` to validate numerical equivalence after every optimization.
"""
from __future__ import annotations

import contextlib
import math
import os
from typing import Any, Callable, Sequence


def enable_fast_torch(*, cudnn_benchmark: bool = True, tf32: bool = True) -> dict[str, bool]:
    """Enable standard PyTorch fast-path flags; safely returns status dict when torch/CUDA is unavailable."""
    st = {"torch": False, "cuda": False, "tf32": False, "cudnn_benchmark": False}
    try:
        import torch  # type: ignore
    except ImportError:
        return st
    st["torch"] = True
    if tf32 and hasattr(torch, "set_float32_matmul_precision"):
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    if torch.cuda.is_available():
        st["cuda"] = True
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            st["tf32"] = True
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
            st["cudnn_benchmark"] = True
    return st


def autocast_ctx(device: str = "cuda", dtype: str = "bf16", enabled: bool = True):
    """Safe mixed-precision autocast context (falls back to fp16 if bf16 is unsupported; nullcontext without CUDA)."""
    if not enabled:
        return contextlib.nullcontext()
    try:
        import torch  # type: ignore
    except ImportError:
        return contextlib.nullcontext()
    dev_type = "cuda" if str(device).startswith("cuda") and torch.cuda.is_available() else "cpu"
    if dev_type == "cpu" and dtype in ("fp16", "float16"):
        return contextlib.nullcontext()
    if dtype in ("bf16", "bfloat16"):
        if dev_type == "cuda" and not torch.cuda.is_bf16_supported():
            td = torch.float16
        else:
            td = torch.bfloat16
    elif dtype in ("fp16", "float16"):
        td = torch.float16
    else:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=dev_type, dtype=td)


def safe_compile(model: Any, *, mode: str = "default", dynamic: bool = False, enabled: bool = True) -> tuple[Any, bool]:
    """Wrap `torch.compile` with graceful fallback to the eager model, returning `(model, compiled_ok)`."""
    if not enabled:
        return model, False
    try:
        import torch  # type: ignore

        if not hasattr(torch, "compile"):
            return model, False
        return torch.compile(model, mode=mode, dynamic=dynamic), True
    except Exception:
        return model, False


def batched_fft_bandpass(x: Any, fs: float, low_hz: float, high_hz: float, *, detrend: bool = True) -> Any:
    """Zero-phase batched FFT bandpass filter over `(..., T)` `torch.Tensor` (GPU/CPU) or `numpy.ndarray`."""
    if low_hz < 0 or high_hz <= low_hz:
        raise ValueError(f"invalid band [{low_hz}, {high_hz}] Hz")
    mod = type(x).__module__.split(".")[0]
    if mod == "torch":
        import torch  # type: ignore

        xf = x.to(torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
        if detrend:
            xf = xf - xf.mean(dim=-1, keepdim=True)
        n = xf.shape[-1]
        freqs = torch.fft.rfftfreq(n, d=1.0 / float(fs), device=xf.device, dtype=xf.dtype)
        mask = (freqs >= float(low_hz)) & (freqs <= float(high_hz))
        spec = torch.fft.rfft(xf, dim=-1) * mask
        out = torch.fft.irfft(spec, n=n, dim=-1)
        return out.to(x.dtype)
    import numpy as np  # type: ignore

    xf = np.asarray(x, dtype=np.float32)
    if detrend:
        xf = xf - xf.mean(axis=-1, keepdims=True)
    n = xf.shape[-1]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(fs))
    mask = (freqs >= float(low_hz)) & (freqs <= float(high_hz))
    spec = np.fft.rfft(xf, axis=-1) * mask
    return np.fft.irfft(spec, n=n, axis=-1).astype(np.asarray(x).dtype, copy=False)


def batched_welch_psd(x: Any, fs: float, win_len: int, hop_len: int | None = None) -> tuple[Any, Any]:
    """Vectorized batched one-sided Welch PSD (Hann window) over `(..., T)`, returning `(freqs, psd)`."""
    w = int(win_len)
    hop = max(1, w // 2 if hop_len is None else int(hop_len))
    mod = type(x).__module__.split(".")[0]
    if mod == "torch":
        import torch  # type: ignore

        xf = x.to(torch.float32) if x.dtype not in (torch.float32, torch.float64) else x
        if xf.shape[-1] < w:
            raise ValueError(f"signal length {xf.shape[-1]} < win_len {w}")
        segs = xf.unfold(dimension=-1, size=w, step=hop)  # (..., n_win, w)
        segs = segs - segs.mean(dim=-1, keepdim=True)
        win = torch.hann_window(w, periodic=True, device=xf.device, dtype=xf.dtype)
        scale = 1.0 / (float(fs) * float((win * win).sum().item()))
        spec = torch.fft.rfft(segs * win, dim=-1)
        psd = (spec.real * spec.real + spec.imag * spec.imag).mean(dim=-2) * scale
        if w % 2 == 0:
            psd[..., 1:-1] *= 2.0
        else:
            psd[..., 1:] *= 2.0
        freqs = torch.fft.rfftfreq(w, d=1.0 / float(fs), device=xf.device, dtype=xf.dtype)
        return freqs, psd
    import numpy as np  # type: ignore

    xf = np.asarray(x, dtype=np.float32)
    n = xf.shape[-1]
    if n < w:
        raise ValueError(f"signal length {n} < win_len {w}")
    n_win = 1 + (n - w) // hop
    idx = np.arange(w)[None, :] + (np.arange(n_win) * hop)[:, None]
    segs = xf[..., idx]  # (..., n_win, w)
    segs = segs - segs.mean(axis=-1, keepdims=True)
    win = np.hanning(w + 1)[:-1].astype(np.float32)
    scale = 1.0 / (float(fs) * float(np.sum(win * win)))
    spec = np.fft.rfft(segs * win, axis=-1)
    psd = (np.abs(spec) ** 2).mean(axis=-2) * scale
    if w % 2 == 0:
        psd[..., 1:-1] *= 2.0
    else:
        psd[..., 1:] *= 2.0
    freqs = np.fft.rfftfreq(w, d=1.0 / float(fs)).astype(np.float32)
    return freqs, psd


def stack_folds_vmap(models: Sequence[Any], *, randomness: str = "different") -> Callable[..., Any]:
    """Fuse K homogeneous fold models into a single forward pass `fn(x, *args) -> (K, ...)` via `stack_module_state + vmap`."""
    ms = list(models)
    if not ms:
        raise ValueError("models must be non-empty")
    import copy
    import torch  # type: ignore

    for m in ms:
        m.eval()
    if len(ms) == 1:
        def _single(x: Any, *args: Any, **kwargs: Any) -> Any:
            with torch.no_grad():
                return ms[0](x, *args, **kwargs).unsqueeze(0)
        return _single

    base = copy.deepcopy(ms[0]).to("meta")
    base.eval()
    params, buffers = torch.func.stack_module_state(ms)
    use_fallback = False

    def _call_one(p: Any, b: Any, x: Any, *args: Any) -> Any:
        return torch.func.functional_call(base, (p, b), (x, *args))

    def _batched(x: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal use_fallback
        with torch.no_grad():
            if not use_fallback and not kwargs:
                try:
                    in_dims = (0, 0) + (None,) * (1 + len(args))
                    return torch.vmap(_call_one, in_dims=in_dims, randomness=randomness)(params, buffers, x, *args)
                except Exception:
                    use_fallback = True
            return torch.stack([m(x, *args, **kwargs) for m in ms], dim=0)

    return _batched


def batched_causal_recurrence(
    x_arms: Any,
    models_or_step: Sequence[Any] | Callable[..., tuple[Any, Any]],
    *,
    init_state: Any = None,
    chunk_steps: int = 1,
    valid_lengths: Sequence[int] | None = None,
    randomness: str = "error",
) -> tuple[Any, Any]:
    """Batched multi-arm (`B_arms`) x K-fold (`stack_module_state + vmap`) causal streaming recurrence."""
    import copy
    import torch  # type: ignore

    if x_arms.ndim < 2:
        raise ValueError(f"x_arms must have shape (B_arms, T, ...), got {tuple(x_arms.shape)}")
    b_arms, total_t = int(x_arms.shape[0]), int(x_arms.shape[1])
    step = max(1, int(chunk_steps))
    lens_t = None
    if valid_lengths is not None:
        if len(valid_lengths) != b_arms:
            raise ValueError(f"valid_lengths len {len(valid_lengths)} != B_arms {b_arms}")
        lens_t = torch.as_tensor(valid_lengths, device=x_arms.device, dtype=torch.long)

    is_model_list = not callable(models_or_step)
    if is_model_list:
        ms = list(models_or_step)
        if not ms:
            raise ValueError("models_or_step sequence must be non-empty")
        for m in ms:
            m.eval()
        k_folds = len(ms)
        base = copy.deepcopy(ms[0]).to("meta")
        base.eval()
        params, buffers = torch.func.stack_module_state(ms)
        use_fallback = False

        if init_state is None:
            state = [None] * k_folds
        elif isinstance(init_state, torch.Tensor) and init_state.shape[0] == k_folds:
            state = init_state
        else:
            state = torch.stack([init_state.clone() for _ in range(k_folds)], dim=0)

        def _step_k(x_ch: Any, st: Any) -> tuple[Any, Any]:
            nonlocal use_fallback
            if k_folds == 1:
                st0 = st[0] if isinstance(st, list) else st.squeeze(0)
                y0, ns0 = ms[0](x_ch, st0)
                return y0.unsqueeze(0), (ns0.unsqueeze(0) if isinstance(ns0, torch.Tensor) else [ns0])
            if not use_fallback and isinstance(st, torch.Tensor):
                try:
                    def _one(p: Any, b: Any, s_i: Any) -> tuple[Any, Any]:
                        return torch.func.functional_call(base, (p, b), (x_ch, s_i))
                    return torch.vmap(_one, in_dims=(0, 0, 0), randomness=randomness)(params, buffers, st)
                except Exception:
                    use_fallback = True
            ys_l, ns_l = [], []
            for idx, m in enumerate(ms):
                s_i = st[idx] if isinstance(st, (list, tuple, torch.Tensor)) else st
                yi, nsi = m(x_ch, s_i)
                ys_l.append(yi)
                ns_l.append(nsi)
            ns_out = torch.stack(ns_l, dim=0) if all(isinstance(z, torch.Tensor) for z in ns_l) else ns_l
            return torch.stack(ys_l, dim=0), ns_out

        ys_chunks = []
        with torch.no_grad():
            for t0 in range(0, total_t, step):
                t1 = min(total_t, t0 + step)
                x_ch = x_arms[:, t0:t1]
                prev_state = state
                y_ch, next_state = _step_k(x_ch, state)
                if lens_t is not None:
                    t_idx = torch.arange(t0, t1, device=x_arms.device).unsqueeze(0)
                    mask = (t_idx < lens_t.unsqueeze(1)).to(y_ch.dtype)
                    while mask.ndim < y_ch.ndim - 1:
                        mask = mask.unsqueeze(-1)
                    y_ch = y_ch * mask.unsqueeze(0)
                    if isinstance(next_state, torch.Tensor) and isinstance(prev_state, torch.Tensor):
                        active = (lens_t > t0).view(1, b_arms, *([1] * (next_state.ndim - 2)))
                        next_state = torch.where(active, next_state, prev_state)
                ys_chunks.append(y_ch)
                state = next_state
        return torch.cat(ys_chunks, dim=2), state

    step_fn = models_or_step
    state = init_state
    ys_chunks = []
    with torch.no_grad():
        for t0 in range(0, total_t, step):
            t1 = min(total_t, t0 + step)
            x_ch = x_arms[:, t0:t1]
            prev_state = state
            y_ch, next_state = step_fn(x_ch, state)
            if lens_t is not None:
                t_idx = torch.arange(t0, t1, device=x_arms.device).unsqueeze(0)
                mask = (t_idx < lens_t.unsqueeze(1)).to(y_ch.dtype)
                while mask.ndim < y_ch.ndim:
                    mask = mask.unsqueeze(-1)
                y_ch = y_ch * mask
                if isinstance(next_state, torch.Tensor) and isinstance(prev_state, torch.Tensor):
                    active = (lens_t > t0).view(b_arms, *([1] * (next_state.ndim - 1)))
                    next_state = torch.where(active, next_state, prev_state)
            ys_chunks.append(y_ch)
            state = next_state
    return torch.cat(ys_chunks, dim=1), state


def causal_ema_scan(
    x: Any,
    alpha: Any,
    *,
    init: Any = None,
    chunk: int = 128,
    return_state: bool = False,
    max_matrix_elems: int = 32_000_000,
) -> Any:
    """Vectorised causal EMA / first-order linear scan `y[t] = a*y[t-1] + (1-a)*x[t]` (time on last axis).

    No Python per-timestep loop: inside each chunk of `L` steps the scan is one matmul with the lower-triangular
    Toeplitz matrix `W[t,s]=a^(t-s)` (all powers <= 1, so stable for alpha near 1 and thousands of steps); the
    chunk-to-chunk carry is a short loop over `T/L` chunks. `x`: (..., T); `alpha`: scalar or broadcastable to
    `x.shape[:-1]` (per-channel); `init`: optional initial state y[-1], broadcastable to `x.shape[:-1]`
    (default 0, i.e. y[0]=(1-a)x[0]). Returns y (and final state with `return_state=True`).
    """
    import torch

    x = torch.as_tensor(x)
    if not x.is_floating_point():
        x = x.float()
    bshape = tuple(x.shape[:-1])
    T = int(x.shape[-1])
    a = torch.as_tensor(alpha, dtype=x.dtype, device=x.device)
    shared = a.numel() == 1
    xf = x.reshape(-1, T)
    N = xf.shape[0]
    if shared:
        a_n = a.reshape(1)
    else:
        a_n = torch.broadcast_to(a, bshape).reshape(N)
    if init is None:
        s = torch.zeros(N, dtype=x.dtype, device=x.device)
    else:
        s = torch.broadcast_to(torch.as_tensor(init, dtype=x.dtype, device=x.device), bshape).reshape(N).clone()
    if T == 0:
        y0 = x
        return (y0, s.reshape(bshape)) if return_state else y0
    rows = 1 if shared else N
    L = max(8, min(int(chunk), int((max_matrix_elems / max(rows, 1)) ** 0.5)))
    L = min(L, T)
    K = -(-T // L)
    pad = K * L - T
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    xr = xf.reshape(N, K, L)
    ar = torch.arange(L, device=x.device, dtype=x.dtype)
    diff = ar[:, None] - ar[None, :]  # t - s
    mask = diff >= 0
    # W[n,t,s] = a_n^(t-s) for t>=s else 0 (clamp exponent so masked entries never produce inf*0)
    W = torch.where(mask, a_n.reshape(-1, 1, 1) ** diff.clamp(min=0), torch.zeros((), dtype=x.dtype, device=x.device))
    W = W * (1.0 - a_n).reshape(-1, 1, 1)
    local = torch.matmul(xr, W.transpose(-1, -2))  # zero-state response per chunk (N,K,L)
    p = a_n.reshape(-1, 1) ** (ar[None, :] + 1.0)  # a^(t+1): decay of the carried state
    outs = []
    for k in range(K):
        o = local[:, k] + p * s[:, None]
        outs.append(o)
        s = o[:, -1]
    y = torch.stack(outs, dim=1).reshape(N, K * L)[:, :T]
    if pad:
        # state must be y[T-1], not the padded tail
        s = y[:, -1]
    y = y.reshape(*bshape, T)
    return (y, s.reshape(bshape)) if return_state else y


def _flatten_floats(obj: Any) -> list[float]:
    if isinstance(obj, (int, float)):
        return [float(obj)]
    mod = type(obj).__module__.split(".")[0]
    if mod == "torch":
        return [float(v) for v in obj.detach().cpu().reshape(-1).tolist()]
    if mod == "numpy":
        return [float(v) for v in obj.reshape(-1).tolist()]
    if isinstance(obj, dict):
        out: list[float] = []
        for k in sorted(obj):
            out.extend(_flatten_floats(obj[k]))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for x in obj:
            out.extend(_flatten_floats(x))
        return out
    raise TypeError(f"Unsupported output type for numerical comparison: {type(obj)!r}")


def verify_numerical_equiv(
    ref_fn: Callable[..., Any],
    opt_fn: Callable[..., Any],
    inputs: Sequence[tuple[tuple[Any, ...], dict[str, Any]] | Any],
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare reference and optimized implementations across all inputs for max absolute/relative error.

    Each entry in `inputs` may be `(args_tuple, kwargs_dict)` or a single positional argument.
    Returns `{ok, cases, max_abs, max_rel, failed_case}`.
    """
    max_abs = 0.0
    max_rel = 0.0
    failed_case = None
    for ci, item in enumerate(inputs):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple) and isinstance(item[1], dict):
            args, kwargs = item
        else:
            args, kwargs = (item,), {}
        ref_vals = _flatten_floats(ref_fn(*args, **kwargs))
        opt_vals = _flatten_floats(opt_fn(*args, **kwargs))
        if len(ref_vals) != len(opt_vals):
            return {"ok": False, "cases": ci + 1, "max_abs": float("inf"), "max_rel": float("inf"),
                    "failed_case": f"case {ci}: len {len(opt_vals)} != {len(ref_vals)}"}
        for a, b in zip(ref_vals, opt_vals):
            if math.isnan(a) != math.isnan(b):
                return {"ok": False, "cases": ci + 1, "max_abs": float("nan"), "max_rel": float("nan"),
                        "failed_case": f"case {ci}: NaN mismatch ({a} vs {b})"}
            if math.isnan(a):
                continue
            ad = abs(a - b)
            rd = ad / max(abs(a), 1e-12)
            if ad > max_abs:
                max_abs = ad
            if rd > max_rel:
                max_rel = rd
            if ad > atol + rtol * abs(a) and failed_case is None:
                failed_case = f"case {ci}: abs={ad:.3e} rel={rd:.3e} (ref={a}, opt={b})"
    return {
        "ok": failed_case is None,
        "cases": len(inputs),
        "max_abs": round(max_abs, 10),
        "max_rel": round(max_rel, 10),
        "failed_case": failed_case,
    }


def recommend_backward_chunk(
    batch_size: int,
    seq_len: int,
    channels: int = 64,
    n_models: int = 1,
    *,
    vram_budget_gib: float | None = None,
    activation_layers: int = 20,
    bytes_per_elem: int = 4,
    safety_margin: float = 0.60,
    max_chunk: int = 8,
) -> dict[str, Any]:
    """Recommend chunk size for fused multi-model `.backward()` so stacked activations fit VRAM budget.

    Prevents multi-arm OOMs caused by simultaneously holding `backward_chunk` full fp32 activation
    graphs on long sequences: each chunk frees its autograd graph before the next chunk runs while
    all models still share a single `foreach=True` optimizer step.
    """
    if vram_budget_gib is None:
        raw = os.environ.get("XP_GPU_GIB") or os.environ.get("XP_ALLOC_GIB")
        try:
            vram_budget_gib = float(raw) if raw else 16.0
        except ValueError:
            vram_budget_gib = 16.0
    budget = max(1.0, float(vram_budget_gib))
    per_model_gib = (
        max(1, int(batch_size))
        * max(1, int(seq_len))
        * max(1, int(channels))
        * max(1, int(activation_layers))
        * max(1, int(bytes_per_elem))
    ) / float(1024 ** 3)
    usable = max(0.5, budget * max(0.1, min(0.9, float(safety_margin))))
    raw_chunk = int(usable // max(per_model_gib, 1e-6))
    cap = min(max(1, int(n_models)), max(1, int(max_chunk)))
    chunk = max(1, min(cap, raw_chunk))
    return {
        "backward_chunk": chunk,
        "est_per_model_gib": round(per_model_gib, 3),
        "est_peak_act_gib": round(per_model_gib * chunk, 3),
        "vram_budget_gib": round(budget, 2),
    }


def fused_multi_arm_step(
    models: Sequence[Any],
    forward_loss_fn: Callable[[int, Any], Any],
    optimizer: Any,
    *,
    backward_chunk: int = 2,
    max_grad_norm: float | None = 2.0,
    autocast_dtype: str = "bf16",
    probe_vram: bool = False,
) -> dict[str, Any]:
    """Run one fused training step over multiple independent models with chunked `.backward()` and one optimizer step.

    `forward_loss_fn(model_idx, model)` must return a scalar loss tensor for model `model_idx`.
    Only `backward_chunk` autograd graphs reside in memory at once, cutting activation VRAM linearly
    while preserving single-call `foreach` AdamW throughput.
    """
    import torch  # type: ignore

    n = len(models)
    if n == 0:
        return {"losses": [], "n_models": 0, "backward_chunk": 0}
    chunk = max(1, int(backward_chunk))
    dev_type = "cpu"
    for m in models:
        p = next(m.parameters(), None)
        if p is not None:
            dev_type = p.device.type
            break
    if probe_vram and dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)
    losses_out: list[float] = []
    for g0 in range(0, n, chunk):
        g1 = min(n, g0 + chunk)
        chunk_losses = []
        with autocast_ctx(device=dev_type, dtype=autocast_dtype, enabled=(dev_type == "cuda")):
            for idx in range(g0, g1):
                ls = forward_loss_fn(idx, models[idx])
                if ls is not None and not torch.isnan(ls).any():
                    chunk_losses.append(ls)
                    losses_out.append(float(ls.detach().item()))
                else:
                    losses_out.append(float("nan"))
        if chunk_losses:
            torch.stack(chunk_losses).sum().backward()

    if max_grad_norm is not None and max_grad_norm > 0:
        for m in models:
            torch.nn.utils.clip_grad_norm_(m.parameters(), float(max_grad_norm))
    optimizer.step()

    res: dict[str, Any] = {"losses": losses_out, "n_models": n, "backward_chunk": chunk}
    if probe_vram:
        if dev_type == "cuda" and torch.cuda.is_available():
            alloc = torch.cuda.max_memory_allocated() / float(1024 ** 3)
            rsv = torch.cuda.max_memory_reserved() / float(1024 ** 3)
            res["peak_alloc_gib"] = round(alloc, 3)
            res["peak_reserved_gib"] = round(rsv, 3)
            res["recommended_gpu_gib"] = round(max(alloc, rsv) * 1.2 + 0.5, 2)
        else:
            res["peak_alloc_gib"] = None
            res["peak_reserved_gib"] = None
            res["recommended_gpu_gib"] = None
    return res


def probe_fused_step_vram_gib(
    models: Sequence[Any],
    forward_loss_fn: Callable[[int, Any], Any],
    optimizer: Any,
    *,
    backward_chunk: int = 2,
    max_grad_norm: float | None = 2.0,
    autocast_dtype: str = "bf16",
) -> dict[str, Any]:
    """Execute 1 real-shape fused step and return measured CUDA peak VRAM + recommended `--gpu-gib`."""
    return fused_multi_arm_step(
        models,
        forward_loss_fn,
        optimizer,
        backward_chunk=backward_chunk,
        max_grad_norm=max_grad_norm,
        autocast_dtype=autocast_dtype,
        probe_vram=True,
    )
