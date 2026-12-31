#!/usr/bin/env python3
"""Minimal, zero-bloat GPU eval & preprocessing acceleration primitives.

Zero-dependency at import time (PyTorch is imported lazily when tensor helpers run):
  1. kv_greedy_decode: left-padded batched KV-cache autoregressive decode (1 prefill + cached 1-tok steps).
  2. merge_eval_shards: lossless N-way sharded eval merger with [hits, total] counter aggregation.
  3. FrozenFeatureCache: atomic .pt disk cache for frozen backbone / baseline features across seeds.
  4. parallel_cpu_map & project_perf_gate: XP_CPU-aware ThreadPoolExecutor + 60s roofline budget gate.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_pt(path: Path, obj: Any) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parallel_cpu_map(fn: Callable[[Any], Any], items: Sequence[Any], max_workers: int | None = None) -> list[Any]:
    """Run GIL-releasing CPU work (OpenCV/NumPy/I/O) across XP_CPU cores in exact input order."""
    n = len(items)
    if n <= 1:
        return [fn(x) for x in items]
    cap = max_workers or int(os.environ.get("XP_CPU") or os.cpu_count() or 4)
    nw = max(1, min(n, int(cap)))
    if nw == 1:
        return [fn(x) for x in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=nw) as ex:
        return list(ex.map(fn, items))


class FrozenFeatureCache:
    """Atomic disk cache keyed by (namespace, key) for frozen backbone features & baseline states."""

    def __init__(self, cache_dir: str | Path | None, namespace: str) -> None:
        self.root = Path(cache_dir) if cache_dir else None
        self.namespace = str(namespace).strip()

    def path_for(self, key: str) -> Path | None:
        if self.root is None or not self.namespace:
            return None
        safe_ns = self.namespace.replace("/", "_").replace(" ", "_")
        safe_k = str(key).replace("/", "_").replace(" ", "_")
        return self.root / f"{safe_ns}__{safe_k}.pt"

    def get_or_compute(self, key: str, compute_fn: Callable[[], Any], *, enabled: bool = True) -> Any:
        p = self.path_for(key) if enabled else None
        if p is not None and p.is_file():
            import torch

            return torch.load(p, map_location="cpu", weights_only=False)
        val = compute_fn()
        if p is not None:
            _atomic_save_pt(p, val)
        return val


def kv_greedy_decode(
    lm: Any,
    emb_fn: Callable[[Any], Any],
    lm_head: Callable[[Any], Any],
    seqs: Sequence[Any],
    poss: Sequence[Any],
    next_p: Sequence[int],
    eos_id: int,
    max_new_tokens: int = 3,
    vms: Sequence[Any] | None = None,
    dss: Sequence[Sequence[Any]] | None = None,
) -> list[list[int]]:
    """Left-padded batched greedy decode with KV-cache (1 prefill + <=max_new_tokens-1 cached steps)."""
    import torch

    with torch.no_grad():
        b = len(seqs)
        if b == 0:
            return []
        dev = seqs[0].device
        lm_len = max(int(s.shape[0]) for s in seqs)
        d = int(seqs[0].shape[1])
        is_3d = poss[0].ndim == 3
        eb = seqs[0].new_zeros((b, lm_len, d))
        pb = poss[0].new_zeros((3, b, lm_len) if is_3d else (b, lm_len))
        attn = torch.zeros((b, lm_len), dtype=torch.long, device=dev)
        vmb = torch.zeros((b, lm_len), dtype=torch.bool, device=dev) if vms is not None else None
        for i in range(b):
            li = int(seqs[i].shape[0])
            pad = lm_len - li
            eb[i, pad:] = seqs[i]
            if is_3d:
                pb[:, i, pad:] = poss[i][:, 0]
            else:
                pb[i, pad:] = poss[i][0]
            attn[i, pad:] = 1
            if vmb is not None and vms is not None:
                vmb[i, pad:] = vms[i]
        was_gc = bool(getattr(lm, "is_gradient_checkpointing", False))
        if was_gc:
            lm.gradient_checkpointing_disable()
        try:
            kw: dict[str, Any] = {"inputs_embeds": eb, "position_ids": pb, "attention_mask": attn, "use_cache": True}
            if vmb is not None:
                kw["visual_pos_masks"] = vmb
                n_ds = len(dss[0]) if (dss and dss[0]) else 0
                kw["deepstack_visual_embeds"] = [torch.cat([dss[i][l] for i in range(b)], 0) for l in range(n_ds)] if n_ds else []
            out0 = lm(**kw)
            pkv = out0.past_key_values
            tok_next = lm_head(out0.last_hidden_state[:, -1]).argmax(-1)
            gen: list[list[int]] = [[] for _ in range(b)]
            done = [False] * b
            for step in range(max_new_tokens):
                for i, ni in enumerate(tok_next.tolist()):
                    if not done[i]:
                        if int(ni) == int(eos_id):
                            done[i] = True
                        else:
                            gen[i].append(int(ni))
                if step == max_new_tokens - 1 or all(done):
                    break
                attn = torch.cat([attn, torch.ones((b, 1), dtype=torch.long, device=dev)], 1)
                p_cur = torch.tensor([int(next_p[i]) + step for i in range(b)], device=dev, dtype=pb.dtype)
                p_cur = p_cur.view(1, b, 1).expand(3, b, 1) if is_3d else p_cur.view(b, 1)
                os_ = lm(inputs_embeds=emb_fn(tok_next.view(b, 1)), position_ids=p_cur, attention_mask=attn, past_key_values=pkv, use_cache=True)
                pkv = os_.past_key_values
                tok_next = lm_head(os_.last_hidden_state[:, -1]).argmax(-1)
            return gen
        finally:
            if was_gc:
                lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})


def merge_eval_shards(
    shard_paths: Iterable[Path],
    out_json: Path,
    *,
    counter_key: str = "_counters",
    summary_fn: Callable[[dict[str, list[int]]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge independent eval shard JSONs into one canonical report with exact [hits, total] aggregation."""
    shards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in shard_paths]
    if not shards:
        raise ValueError("merge_eval_shards requires at least one shard")
    merged_eval: dict[str, Any] = {}
    counters: dict[str, list[int]] = {}
    for sh in shards:
        ev = sh.get("eval", sh)
        for k, v in ev.items():
            if k == counter_key and isinstance(v, dict):
                for ck, pair in v.items():
                    acc = counters.setdefault(ck, [0, 0])
                    acc[0] += int(pair[0])
                    acc[1] += int(pair[1])
            elif not k.startswith("_"):
                merged_eval[k] = v
    if summary_fn is not None:
        merged_eval["summary"] = summary_fn(counters)
    elif counters:
        merged_eval["counter_summary"] = {k: round(100.0 * v[0] / max(1, v[1]), 2) for k, v in counters.items()}
    base = dict(shards[0])
    base["eval"] = merged_eval
    base["vram_peak_gib"] = max(float(s.get("vram_peak_gib", 0.0)) for s in shards)
    base["elapsed_s"] = round(max(float(s.get("elapsed_s", 0.0)) for s in shards), 1)
    base["elapsed_sum_s"] = round(sum(float(s.get("elapsed_s", 0.0)) for s in shards), 1)
    base["n_shards"] = len(shards)
    _atomic_write_json(out_json, base)
    return base


def project_perf_gate(
    *,
    batch_gpu_s: float,
    batch_cpu_preproc_s: float,
    batch_n: int,
    total_n: int,
    max_eval_min: float = 15.0,
    max_cpu_ratio: float = 0.25,
    sharded: bool = False,
) -> dict[str, Any]:
    """60s pre-submit roofline gate: rejects CPU-bottlenecked or >15m unsharded eval scripts."""
    step_s = max(1e-6, float(batch_gpu_s) + float(batch_cpu_preproc_s))
    proj_min = (step_s * (float(total_n) / max(1, int(batch_n)))) / 60.0
    cpu_ratio = float(batch_cpu_preproc_s) / max(1e-6, float(batch_gpu_s))
    errs = []
    if cpu_ratio > max_cpu_ratio:
        errs.append(f"CPU_PREPROC_BOTTLENECK ratio={cpu_ratio:.2f}>{max_cpu_ratio} (move tensor ops to GPU or use parallel_cpu_map)")
    if (not sharded) and proj_min > max_eval_min:
        errs.append(f"UNSHARDED_EVAL_TOO_SLOW projected={proj_min:.1f}m>{max_eval_min}m (split via --eval-group shards or FrozenFeatureCache)")
    return {"projected_min": round(proj_min, 2), "cpu_over_gpu_ratio": round(cpu_ratio, 3), "ok": not errs, "errors": errs}
