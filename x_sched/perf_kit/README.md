# `x_sched/perf_kit/` — Reusable High-Performance Research Compute Primitives

Zero-dependency (Python stdlib at import time, optional NumPy/PyTorch fast paths) primitives for common ML/scientific workload bottlenecks so experiments do not re-implement slow data pipelines, leak CUDA contexts, or oversubscribe CPUs.

## Modules

| Module | Bottleneck Addressed | Main Entry Points |
|---|---|---|
| [`packed_dataset.py`](packed_dataset.py) | Repeated online decoding of raw PNG/AVI/EDF/depth files | `PackedShardWriter`, `PackedShardReader`, `PackedTorchDataset` |
| [`cpu_gpu_pipeline.py`](cpu_gpu_pipeline.py) | `ProcessPool` workers creating per-worker CUDA contexts or BLAS thread spinning | `run_cpu_gpu_pipeline`, `default_cpu_workers` |
| [`video_roi.py`](video_roi.py) | Full-frame decode/rotate before small ROI crop, decoder thread oversubscription, static shard stragglers | `iter_nvdec_roi_frames`, `build_nvdec_roi_cmd`, `yuv420_roi_to_rgb8`, `ffmpeg_roi_filter`, `run_dynamic_pool` |
| [`gpu_handoff.py`](gpu_handoff.py) | Serial CPU decode/postprocessing stalling GPU utilization | `run_gpu_forward_handoff`, `run_cpu_postprocess_handoff`, `ShardHandoffStore` |
| [`manifest_verify.py`](manifest_verify.py) | Missing folds, empty files, or truncated shards after remote sync | `write_manifest`, `verify_manifest`, `verify_expected_grid`, `assert_complete` |
| [`paired_stats.py`](paired_stats.py) | Window-level bootstrap producing narrow CIs, or silent NaN/unmatched ID drops | `align_paired_records`, `paired_bootstrap_ci`, `paired_sign_flip_pvalue`, `format_paired_summary` |
| [`shared_vllm.py`](shared_vllm.py) | Greedy vLLM full-GPU pre-allocation and unbounded REPL sandbox CPU oversubscription | `build_vllm_cmd`, `BoundedSandboxPool` |
| [`torch_fast.py`](torch_fast.py) | Missing TF32/bf16, serial K-fold inference, Python-loop SciPy FFT/PSD, missing numerical checks | `enable_fast_torch`, `stack_folds_vmap`, `batched_fft_bandpass`, `batched_welch_psd`, `verify_numerical_equiv` |
| [`train_runner.py`](train_runner.py) | Hidden waits for the GPU in the training loop, a newly pinned buffer per batch, VRAM left unused by a small micro-batch | `ZeroSyncGuard`, `PinBumpArena`, `choose_vram_config`, `run_perf_probe` |
| [`pagecache_warm.py`](pagecache_warm.py) | Random reads of a memory-mapped dataset on a hard disk | `warm_mmap_pagecache` |
| [`api_eval_runner.py`](api_eval_runner.py) | Partial-subject writes, budget overruns, and inaccurate draining ETA in concurrent API evals | `LockedBudgetLedger`, `tapered_concurrency_limit`, `compute_api_eta`, `run_subject_window_eval` |
| [`fast_eval_primitives.py`](fast_eval_primitives.py) | Repeated prefill in multi-token eval, >15m serial multi-benchmark evals, recomputing frozen backbones across seeds, single-core CPU preproc | `kv_greedy_decode`, `merge_eval_shards`, `FrozenFeatureCache`, `parallel_cpu_map`, `project_perf_gate` |

## Minimal Examples

### 1. Zero-Decode Binary Dataset (CPU-Only Pack -> Zero-Copy Sequential Read)
```python
from x_sched.perf_kit import PackedShardWriter, PackedShardReader

# Step 1 (one-time CPU job):
with PackedShardWriter("data/pure-packed") as w:
    for rec_id, frames_u8 in decode_all_once():
        w.add_array(rec_id, frames_u8, meta={"fps": 30})

# Step 2 (zero-decode reads across all training/eval folds):
reader = PackedShardReader("data/pure-packed")
arr = reader.get_array(0)   # zero-copy mmap view, no image/video decoding
```

### 2. Leak-Free CPU->GPU Producer-Consumer Pipeline
```python
from x_sched.perf_kit import run_cpu_gpu_pipeline

# cpu_fn runs in pure-CPU workers (CUDA_VISIBLE_DEVICES="" + OMP=1)
# gpu_batch_fn runs only in the main process (single CUDA context)
results, stats = run_cpu_gpu_pipeline(
    items=video_ids,
    cpu_fn=load_and_crop_cpu,
    gpu_batch_fn=model_forward_batch,
    batch_size=32,
    prefetch_batches=3,
)
print(stats)  # wall_s, cpu_wait_s, gpu_s, items_per_s, gpu_fraction
```

### 3. Shared vLLM (Explicit KV Cache Cap) + Bounded CPU Sandbox Pool
```python
from x_sched.perf_kit import build_vllm_cmd, BoundedSandboxPool

cmd = build_vllm_cmd("Qwen/Qwen3-8B", port=8000, kv_cache_gib=12.0, max_num_seqs=32)
pool = BoundedSandboxPool()  # defaults to $XP_CPU, never oversubscribes cores
res = await pool.run_async(["python3", "sandbox.py"], input_text=code)
```

### 4. PyTorch Fast Path + Numerical Equivalence Verification
```python
from x_sched.perf_kit import enable_fast_torch, batched_fft_bandpass, verify_numerical_equiv

enable_fast_torch()
report = verify_numerical_equiv(old_fn, new_fn, sample_inputs, atol=1e-4)
assert report["ok"], report
```

### 5. ROI-First Video/Image Preprocessing + Dynamic LPT CPU Pool
```python
from x_sched.perf_kit import yuv420_roi_to_rgb8, ffmpeg_roi_filter, run_dynamic_pool

# Crop YUV420 planes on even chroma boundaries before bit-depth/RGB8/rotation conversion
roi_rgb8 = yuv420_roi_to_rgb8(y_plane, u_plane, v_plane, bbox=(200, 160, 520, 480), bit_depth=10, rot90_k=1)

# Or build a crop-first FFmpeg -vf filter chain
vf = ffmpeg_roi_filter((200, 160, 520, 480), transpose=1, out_size=(128, 128))

# Longest-processing-time (LPT) dynamic dispatch with isolated CUDA/BLAS/decoder threads
results, stats = run_dynamic_pool(video_paths, process_one_video, weight_fn=os.path.getsize, workers=8)
```

### 6. Decoupled GPU Forward Handoff + CPU Postprocessing
```python
from x_sched.perf_kit import run_gpu_forward_handoff, run_cpu_postprocess_handoff

gpu_stats = run_gpu_forward_handoff(samples, model_forward_batch, out_dir="runs/raw_preds", batch_size=32)
scores, cpu_stats = run_cpu_postprocess_handoff("runs/raw_preds", decode_and_score_shard, workers=8)
```

### 7. Cross-Fold / Cross-Node Output Integrity Gate
```python
from x_sched.perf_kit import verify_expected_grid, assert_complete, write_manifest, verify_manifest

expected = [f"fold_{f}/subj_{s}.npz" for f in range(5) for s in subjects]
assert_complete(verify_expected_grid("runs/exp1", expected, min_bytes=64), context="exp1 5-fold")
write_manifest("runs/exp1", "runs/exp1/manifest.json")
assert_complete(verify_manifest("runs/exp1", "runs/exp1/manifest.json"))
```

### 8. Subject/Cluster-Level Paired Bootstrap CI & Sign-Flip Test
```python
from x_sched.perf_kit import align_paired_records, paired_bootstrap_ci, format_paired_summary

keys, base_v, cand_v = align_paired_records(base_by_id, cand_by_id)
rep = paired_bootstrap_ci(base_v, cand_v, clusters=subject_ids, higher_is_better=False, seed=0)
print(format_paired_summary(rep, metric_name="MAE"))
```

## Inclusion Criteria

New primitives are added to `x_sched/perf_kit/` when they satisfy three gates:
1. **Rule of Two**: the bottleneck recurs across >= 2 projects/experiments, or yields >= 10 GPU-h saved / >= 3x measured speedup.
2. **Project-Agnostic**: only generic primitives (zero-decode IO, pipelines, ROI, handoff, integrity checks, paired stats, sandboxing, fast Torch) with no hardcoded dataset paths or domain fields.
3. **Complete Package**: stdlib-compatible implementation + unit tests (`tests/test_perf_kit.py`) + minimal example above + optional static check in `x_sched/gates/perf_gate.py`.
