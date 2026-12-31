---
name: x-sched-perf
description: Agent-native GPU/CPU performance engineering and pre-submit optimization skill for `x-sched` workloads. Use before writing or submitting GPU training scripts, multi-benchmark evaluation suites, vLLM serving jobs, or heavy CPU preprocessing — and whenever diagnosing low GPU utilization, CPU bottlenecks, OOMs, or `perf_gate` rejections.
---

# `x-sched-perf` — Agent-Native Compute Performance & Pre-Submit Optimization

Efficiency is a first-class submission requirement. Never submit a slow, CPU-starved, unsharded, or uncalibrated GPU job and hope to "fix it later" — optimize once up front using `x_sched.perf_kit` and verify with a 60-second probe before fanning out.

---

## 1. Mandatory 8-Point Pre-Submit Checklist (Train + Eval + Preprocess)

Verify every item that applies before submitting any GPU training or evaluation workload:

1. **Pre-extract & batch invariants (no per-sample module/FFT loops or `B=1` auxiliary passes)**
   - Move fixed operators, resamplers, and shared vision/backbone encodings out of inner loops.
   - Bucket by length and run adapters, bridges, and `torch.fft` in batched `(B, ...)` form — never `for i in range(B): module(x[i])`.
   - Fold auxiliary losses (distillation, static-image KL, regularizers) into the final micro-batch's forward/backward pass instead of launching a separate `B=1` backbone pass.

2. **Steady-state Zero-Sync Guard + asynchronous prefetch**
   - Inside inner training/eval loops, forbid per-step host-device syncs (`.item()`, `.tolist()`, `float(tensor)`, `torch.cuda.synchronize()`, `.cpu()`). Accumulate on GPU and read scalars only on logging steps.
   - Wrap a steady-state verification step (e.g., step 2 and first step after phase switch) in `torch.cuda.set_sync_debug_mode("error")` to mechanically catch hidden CUDA syncs.
   - Use `DataLoader(num_workers>=2, pin_memory=True, persistent_workers=True)` or `x_sched.perf_kit.run_cpu_gpu_pipeline` whenever decoding images, audio, video, or calling `AutoProcessor`.

3. **Worst-length peak probe + hardware-adaptive sizing**
   - Project `lm_head` only on supervised tokens (`labels != -100`), never the full padded sequence.
   - Probe the theoretical worst-case sequence length first and choose the largest `micro_batch` that fills ~85–90% of card VRAM.
   - Read `torch.cuda.get_device_properties(0).total_memory` at runtime to adapt `micro_batch`, decode batch size, and gradient checkpointing (disable `grad_ckpt` on large-VRAM `>=70 GiB` cards when memory permits).
   - **Small models (`<=8 GiB` peak VRAM or `<=50M` params)**: pack `K=8–16` runs/seeds per GPU (`# packed=K`, `# pack_rng=per-run|init-only`) or use `stack_folds_vmap` instead of stranding 1 tiny model on an 80 GiB card.

4. **Shard multi-benchmark evaluations projected `>15 min`**
   - Never cram 6–15 independent benchmarks or checkpoints into a single 60–90 minute serial GPU job.
   - Expose `--eval-group` / shard flags so independent benchmark groups fan out in parallel across available GPUs, and merge raw `[hits, total]` counters losslessly with `x_sched.perf_kit.merge_eval_shards()`.

5. **Mandatory KV-cache for `>=2`-token autoregressive decoding**
   - Any multi-token generation (numbers, short answers, chain-of-thought) MUST use left-padded batched `use_cache=True` / `past_key_values` (`1` prefill + cached `1-token` steps) via `x_sched.perf_kit.kv_greedy_decode` or vLLM.
   - Never re-prefill the entire prompt at every decoding step in a Python loop, and skip redundant baseline decodes on gated-out samples.

6. **Cross-seed / cross-ablation disk caching for frozen backbones**
   - When the backbone or baseline model is frozen across seeds (`s42`, `s102`, `s202`) or ablations, cache frozen features / baseline predictions atomically on disk with `x_sched.perf_kit.FrozenFeatureCache` instead of recomputing identical forward passes.

7. **CPU vs. GPU preprocessing split (never stall a GPU on 1 CPU core)**
   - Move compact `uint8` tensors `.to(device, non_blocking=True)` first, then perform normalization, temporal detrending, `F.interpolate`, and synthetic overlays on GPU.
   - For unavoidable CPU/OpenCV/codec ops (optical flow, FFmpeg/video decode), parallelize across `$XP_CPU` with `x_sched.perf_kit.parallel_cpu_map` or `run_dynamic_pool` (LPT scheduling) and overlap with GPU execution.

8. **60-second pre-submit `--perf-probe` + `perf_gate` receipts & scoped exemptions**
   - Before submitting a new family estimated `>20 min`, run a 60s probe and check `x_sched.perf_kit.project_perf_gate(batch_gpu_s=..., batch_cpu_preproc_s=..., batch_n=..., total_n=...)`: require `cpu_preproc_s / gpu_s <= 0.25` and unsharded eval `<= 15 min`.
   - For large batches (`>=15 GPU-h` under `strict-lab`), attach `# perf_receipt=<path>` generated from an `n=1` probe (`xctl receipt <probe-job> --write receipts/<family>.txt`).
   - When a static lint rule genuinely does not apply, use **rule-scoped exemptions only**:
     ```bash
     # perf_lint_exempt=rules:<rule1>,<rule2>; reason=<concrete explanation>
     ```
     Never use blanket exemptions to hide missing KV-cache or single-core CPU bottlenecks.

---

## 2. `x_sched.perf_kit` Quick-Reference Map (Zero-Dependency at Import)

Reuse these tested primitives instead of re-implementing slow loops:

| Bottleneck | Module (`x_sched.perf_kit.*`) | Key Entry Points |
|---|---|---|
| Multi-token decode, >15m serial eval, frozen-backbone recompute, CPU map, 60s gate | `fast_eval_primitives` | `kv_greedy_decode`, `merge_eval_shards`, `FrozenFeatureCache`, `parallel_cpu_map`, `project_perf_gate` |
| Repeated PNG/AVI/EDF decoding across folds | `packed_dataset` | `PackedShardWriter`, `PackedShardReader` |
| Worker CUDA context leaks & BLAS thread spinning | `cpu_gpu_pipeline` | `run_cpu_gpu_pipeline`, `default_cpu_workers` |
| Full-frame decode before small ROI crop / straggler shards | `video_roi` | `yuv420_roi_to_rgb8`, `ffmpeg_roi_filter`, `iter_nvdec_roi_frames`, `run_dynamic_pool` |
| CPU post-processing stalling GPU forward | `gpu_handoff` | `run_gpu_forward_handoff`, `run_cpu_postprocess_handoff`, `ShardHandoffStore` |
| Greedy vLLM full-GPU grab / unbounded sandbox CPU | `shared_vllm` | `build_vllm_cmd` (`--kv-cache-memory-bytes`), `BoundedSandboxPool` |
| Missing TF32/bf16, serial K-fold infer, slow SciPy FFT/PSD | `torch_fast` | `enable_fast_torch`, `stack_folds_vmap`, `batched_fft_bandpass`, `batched_welch_psd`, `verify_numerical_equiv` |
| Silent missing folds or truncated shards | `manifest_verify` | `write_manifest`, `verify_manifest`, `verify_expected_grid`, `assert_complete` |
| Window-level CI inflation / unmatched IDs | `paired_stats` | `align_paired_records`, `paired_bootstrap_ci`, `paired_sign_flip_pvalue` |
| Concurrent API eval budget/tail ETA | `api_eval_runner` | `LockedBudgetLedger`, `tapered_concurrency_limit`, `compute_api_eta` |

---

## 3. Standard Job Header Directives (`perf_gate`)

```bash
#!/usr/bin/env bash
# line=myproj
# kind=train-large          # train-small | train-large | eval | llm-serve | cpu | api
# gpu_gib=24
# cpu=8
# est_h=1.5
# issuer_session=codex:<session-id>
# perf_receipt=receipts/my-family.txt   # required for >=15 GPU-h in strict-lab
```

- `train-small`: declare `# packed=K` (`8<=K<=16`) + `# pack_rng=per-run|init-only` (or `# pack_exempt=<reason>`).
- `eval`: batch `>=4` checkpoints per process (`# ckpts=N`) or shard independent benchmarks (`--eval-group`).
- `llm-serve`: use explicit `--kv-cache-memory-bytes` (via `build_vllm_cmd`) and bind `${XP_LOCAL_HOST:-127.0.0.1}`.
- `cpu`: set `# gpu_gib=0` and `# workers=$XP_CPU`.

---

## 4. Live Telemetry & Post-Launch Verification

Never trust "100% GPU-Util" alone when VRAM is `<35%` or `step/s` is slow. After a new family runs for 5–10 minutes:

1. Inspect `list_jobs` / `why_job` / `x-sched stats family <name>` for `vram_peak_gib`, `gpu_busy_ratio`, and `step/s`.
2. If `gpu_busy_ratio < 0.50` or `x-sched guard` flags a CPU-bound GPU job, **do not scale out the remaining queue** — profile 20 steps, move preprocessing to `cpu_gpu_pipeline` / `gpu_handoff` / `fast_eval_primitives`, verify numerical equivalence with `verify_numerical_equiv()`, and re-submit.
