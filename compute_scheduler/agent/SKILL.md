---
name: compute-scheduler
description: Submit, monitor, profile, and recover trusted laboratory GPU/CPU jobs through Compute Scheduler v2 (`xctl` / `compute-scheduler`); covers parallelism (`--array`, `packed`, pure-gate `--after`), `perf_kit`, `xctl receipt`, and waste-guard recovery.
---

# Compute Scheduler v2 — Agent Skill

Use `xctl` (or `compute-scheduler ctl`) to drive the cluster. Never bypass the scheduler with raw SSH GPU launches.

## 1. Prepare & Submit Cleanly

1. **Use portable environment variables**: Reference `$XP_WORK`, `$XP_PY`, `$XP_DATA_<LABEL>`, `$XP_CPU`, `$XP_GPU_GIB`, and `$XP_ALLOC_GIB` — never hardcode host-specific absolute paths or credentials.
2. **Declare inputs, outputs, and environment**: Use `--needs <label>`, `# outputs=<relpath>`, and `# env=<tag>` so the scheduler can stage data and run on any idle card.
3. **Reuse `compute_scheduler.perf_kit`**: When scripts import `perf_kit`, `xctl` automatically bundles it in the code snapshot and agents add `$XP_WORK` to `PYTHONPATH`.
4. **Choose the right parallelism granularity**:
   - **Independent medium/large GPU runs (15–45 min each)**: fan out in parallel across all idle cards.
   - **Large homogeneous sweeps/shards on heterogeneous GPUs**: prefer `--array N` dynamic work-stealing over static `shard-01..K` to eliminate slow-GPU straggler tails.
   - **Tiny model training (`≤ 8 GiB`, `≤ 50M` params)**: pack `8–16` independent runs per process (`# packed=8`).
   - **Short independent CPU steps (`< 2 min`)**: batch into 10–30 min jobs using `ProcessPoolExecutor($XP_CPU)` instead of flooding the queue with tiny jobs.
   - **Logic-only `--after` gates** (`smoke`/`preflight` → full batch): pass `--anywhere` (Hub also auto-relaxes non-data gate parents).
5. **Performance probes & receipts**:
   - Run a short probe (`# perf_probe=1`, `≤ 0.5 GPU·h`), then run `xctl receipt <probe-task> --out receipt.txt` to auto-fill measured `gpu_busy`, `vram_peak`, `cpu_util`, `step_s`, and recommended `--gpu-gib`.
   - Runtime automatically enables PyTorch TF32 and caps BLAS/OpenMP threads (`OMP_WAIT_POLICY=PASSIVE`). Set `XP_STRICT_FP32=1` only if strict FP32 is required.

```bash
xctl submit --name exp-probe --script train.sh --needs train_ds --gpu-gib 16 --cpu 8 --kind train-large --perf-probe 1
xctl receipt exp-probe --out exp_receipt.txt
xctl submit --name exp-grid --script train.sh --needs train_ds --gpu-gib 14 --cpu 8 --kind train-large --perf-receipt exp_receipt.txt --array 24
```

## 2. Monitor & Recover

- Use `xctl status`, `xctl why <task>`, and `xctl eta` to diagnose placement, cooling routes, or dependency waits.
- If the 4-minute waste guard auto-holds queued siblings (`family hold`, `kind=perf`), diagnose the root cause (often CPU bottleneck or DataLoader CUDA context leak), fix code, and either submit a fixed run (`gpu_busy ≥ 50%` auto-resumes) or run `xctl family resume <family>`.
- After fixing an upstream failure, recover cleanly with `xctl retry <task> --cascade`.
