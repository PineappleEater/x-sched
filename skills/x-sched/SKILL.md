---
name: x-sched
description: Agent-native GPU/CPU experiment scheduling, monitoring, and troubleshooting on `x-sched` (MCP tools + zero-friction CLI + `x_sched.perf_kit`). Use whenever launching training/evaluation jobs, sweeping hyperparameters, inspecting logs, diagnosing pending runs, or yielding shared GPUs to colleagues.
---

# `x-sched` — Agent-Native GPU/CPU Experiment Scheduling Skill

Always run GPU and heavy CPU workloads through `x-sched` (MCP tools or `x-sched run`) instead of raw `ssh <node> python train.py`. Never kill external colleagues' processes on shared servers, and never override `CUDA_VISIBLE_DEVICES` inside job scripts (`agent.py` injects `CUDA_VISIBLE_DEVICES`, `$XP_GPUS`, `$XP_CPU`, and thread limits automatically).

## 0. Prefer MCP Tools When Available (Zero Shell Parsing)
If the `x-sched` MCP server is connected (`x-sched install-agent --claude --codex --cursor`), use these structured tools directly:
- `cluster_status` — live nodes, GPUs, free/booked VRAM, queue summary.
- `run_job` — submit a shell command or `.sh` script (`cmd` / `script_path`, `gpu_gib`, `gpus`, `cpu_only`, `cpu`, `ram_gib`, `node`, `after`, `exclusive`).
- `list_jobs` — list running, pending, and recent jobs with receipts.
- `job_logs` — tail stdout/stderr logs for local or remote jobs.
- `why_job` — explain why a job is pending or inspect its latest attempt and receipt.
- `cancel_job` — cancel one or more jobs cleanly.
- `add_node` — probe a remote SSH server's GPUs/CPU/RAM and join it to the pool.
- `set_gpu_access` — toggle a shared GPU between `on`, `lent` (yield to a colleague without killing active jobs), and `off`.

## 1. Zero-Friction CLI Equivalents (No `source env.sh` Required)
`x-sched` auto-discovers `~/.xkernel/xctl.json` across every terminal:
```bash
x-sched status                                              # Nodes, GPUs, queue summary
x-sched run -- python train.py                              # Auto-named GPU job (default 4G, auto-calibrated)
x-sched run --gpu 16G --gpus 2 -- torchrun --nproc_per_node=$XP_GPUS train.py
x-sched run --cpu-only -- python preprocess.py              # Pure CPU job
x-sched run --wait -- python eval.py                        # Wait for completion & exit with job rc
x-sched ps                                                  # Running, pending, and recent jobs
x-sched logs <job-name> -n 100                              # Tail logs (local or remote SSH)
x-sched why <job-name>                                      # Exact filter/blocker explanation
x-sched cancel <job-name>                                   # Cancel job cleanly
```

## 2. Standard Agent Experiment Loop
1. **Check capacity first**: call `cluster_status` (or `x-sched status`). If `running: false`, run `x-sched up` (auto-initializes `~/.xkernel` on first run).
2. **Submit cleanly**: launch one fast smoke check first for new training scripts, then submit the full sweep (`run_job` / `x-sched run`, or `xctl submit --array N` for dynamic work-stealing shards).
3. **Monitor without busy-looping**: use `x-sched run --wait` or check `list_jobs` / `why_job` / `job_logs` when investigating failures (OOM, missing imports, pending constraints).
4. **Coexist with lab teammates**: if a colleague needs a GPU on a shared server, call `set_gpu_access(host, gpu_index, state="lent", note="teammate deadline")` (or `xctl gpu-access <host> <idx> lent`). Active runs finish gracefully while new runs avoid that card.

## 3. Optional Acceleration & Governance (`x_sched.perf_kit` / `strict-lab`)
- **High-throughput primitives**: `x_sched.perf_kit.packed_dataset` (`mmap` shards), `cpu_gpu_pipeline` (zero child CUDA context bloat), `gpu_handoff` (decouple GPU forward from CPU post-processing), `shared_vllm` (safe `--kv-cache-memory-bytes` co-location), `paired_stats`, and `manifest_verify`.
- **Empirical calibration & `strict-lab`**: query historical runtimes with `x-sched stats family <name>`; when `strict-lab` profile is enabled on large batches (`>= 15 GPU-h`), generate a telemetry receipt with `xctl receipt <probe-job> --write receipts/<family>.txt`.
