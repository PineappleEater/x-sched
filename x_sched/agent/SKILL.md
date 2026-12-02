---
name: x-sched
description: Submit, monitor, accelerate, and troubleshoot GPU/CPU experiments on `x-sched` (`xctl` + `x_sched.perf_kit`). Use when launching training/evaluation jobs, sweeping folds/seeds with `--array`, checking empirical runtimes (`x-sched stats`), or generating `perf_gate` receipts.
---

# `x-sched` — AI-Agent Experiment Scheduling & Acceleration Skill

Always submit GPU and multi-core CPU workloads through `xctl` instead of running `ssh <node> python train.py` directly.

## 0. Environment Activation
If `XK_HUB` is not yet set in the shell, source the generated environment file:
```bash
[ -f ~/.xkernel/env.sh ] && source ~/.xkernel/env.sh
```

## 1. Inspect Cluster State & Empirical Runtime Stats Before Submitting
```bash
xctl status                      # Live free GPUs, queued jobs, and running jobs across all pools
x-sched stats family <job_name>  # Empirical P50/P90 runtime & P95 VRAM from past runs (if available)
```

## 2. Declare Workload Headers & Submit via `xctl`
Add declarative `# key=value` headers at the top of your job script (or pass CLI flags):
```bash
#!/usr/bin/env bash
# kind=train-small
# gpu_gib=12
# cpu=8
# est_h=1.5
# line=vision
# outputs=outputs/exp01
python3 train.py --out "$XP_WORK/outputs/exp01"
```
Submit a single job or a dynamic work-stealing array (`$XP_ITEM_INDEX` = `0..N-1`, eliminates slow-GPU straggler tails):
```bash
xctl submit --name vis-exp01 --script jobs/exp01.sh
xctl submit --name vis-sweep --array 20 --script jobs/sweep_shard.sh
```
- **Workload `kind`**: `train-small` (<2B params), `train-large`, `eval`, `llm-serve`, `api`, `prep` (CPU-only: `# gpu_gib=0`).
- **Threads & GPUs**: `agent.py` automatically sets `CUDA_VISIBLE_DEVICES`, `$XP_CPU`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS`. Never override `CUDA_VISIBLE_DEVICES` inside job scripts.

## 3. Built-in `x_sched.perf_kit` Acceleration Primitives
Prefer `x_sched.perf_kit` over ad-hoc slow DataLoaders or shell loops:
- `x_sched.perf_kit.packed_dataset` — Zero-decode `mmap` binary shards (replaces decoding millions of tiny PNG/WAV files per epoch).
- `x_sched.perf_kit.cpu_gpu_pipeline` — Single-thread, `CUDA_VISIBLE_DEVICES=""` CPU worker pool feeding a single GPU forward loop (zero child CUDA context leaks).
- `x_sched.perf_kit.video_roi` — Crop YUV420 ROI *before* color conversion/rotation + LPT dynamic work-stealing CPU pool.
- `x_sched.perf_kit.gpu_handoff` — Decouple pure GPU forward (`Stage 1 -> .npz`) from heavy CPU post-processing (`Stage 2`) so GPUs release immediately.
- `x_sched.perf_kit.shared_vllm` — Explicit `--kv-cache-memory-bytes` calculation (`build_vllm_cmd`) so co-located vLLM servers never crash on neighbor VRAM changes.
- `x_sched.perf_kit.paired_stats` & `manifest_verify` — Subject-clustered bootstrap CIs and cross-fold SHA-256 output completeness checks.

## 4. `perf_gate` Receipts & Diagnostics
- When `"perf_gate_mode": "enforce"` is enabled in `cluster.json` and a batch exceeds `15 GPU-h`:
  1. Run one short probe (`--perf-probe 1 --est-h 0.2`).
  2. Generate a verified receipt from live telemetry:
     ```bash
     xctl receipt <probe-job> --write receipts/<family>.txt
     ```
  3. Fill any remaining checklist lines (`on` or `n/a — reason`) and submit the full grid with `--perf-receipt receipts/<family>.txt`.
- **Explain placement / why a job is waiting**: `xctl why <job-name>`
- **Lend / reclaim a shared GPU from CLI**:
  ```bash
  xctl gpu-access <host> <gpu_idx> lent --note "teammate deadline"
  xctl gpu-access <host> <gpu_idx> on
  ```
