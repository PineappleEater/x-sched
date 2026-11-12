---
name: compute-scheduler
description: Submit, monitor, and recover trusted laboratory jobs through Compute Scheduler; use for compute allocation, performance probes, dependency grids and policy-aware recovery. Does not authorize new data, paid resources or research decisions.
---

# Compute Scheduler

Use the installed `compute-scheduler` CLI. Read the deployment's private machine,
data-license and budget instructions, then `compute-scheduler policy show`.
Resource thresholds, machine order and efficiency gates come from policy; do not
copy numerical thresholds into task instructions or infer access from an idle GPU.

## Prepare and submit

1. Keep research conditions, data scope, outcome criteria and frozen inputs fixed.
   Use a new run for engineering fixes. Do not inspect held-out data without task
   authorization. Neither the scheduler nor this skill grants new access.
2. Declare every input directory with a configured `--needs` label. Use
   `--machines` only for permission constraints. Scripts use `XP_WORK`, `XP_PY`,
   `XP_DATA_<LABEL>`, `XP_CPU` and `XP_GPU_FRACTION`; set framework memory limits
   from that fraction. No credentials, host-specific paths or waiting loops.
3. Exercise the full production entrypoint on development data, including longest
   inputs, retries, empty results and error branches. Confirm meaningful output.
   A probe uses `--is-probe --entrypoint ... --model ...`, invokes that entrypoint
   with `--perf-probe`, and reports measured `gpu_busy_ratio`, `util_pct`,
   `peak_gib` through `compute_scheduler.progress.report_metrics`.
   `compute_scheduler.performance.probe_steps` provides an optional in-process
   PyTorch profiler; supply policy and independently sampled utilization.
4. Benchmark on the slowest allowed candidate according to deployment policy.
   Measure step time, GPU compute/wall ratio, utilization over a sampling window,
   peak GPU/host memory, CPU workers and I/O hotspots. The pool checks reported
   evidence; it cannot certify measurement honesty or infer script semantics.
5. Scan batch sizes and same-card independent runs; compare aggregate throughput,
   not utilization alone. For training, choose batch and learning-rate adjustment
   during design and keep them equal across comparison arms; do not change them
   in a frozen comparison. For vLLM, use the allowed memory budget for KV cache
   and find the concurrency/throughput knee. Record measurements and applicability.
6. Request GPU memory using policy's measured-peak factor. CPU requests cover all
   workers; bound host-memory concurrency. Split substantial CPU preparation and
   evaluation into CPU jobs with `--gpu-gib 0`. Use atomic progress updates in
   long loops: `compute_scheduler.progress.update(done, total, stage)`.
7. Submit the whole authorized grid and dependency chain together using
   `--after`; the pool holds dependencies without reserving hardware. Default
   dependencies pin consumers to the producer's machine. Use `--anywhere` only
   when outputs are accessible at the destination or dependencies are pure gates.
   Put useful, already validated optional units in `backlog add --priority 9`.

```sh
compute-scheduler --policy policy.json --state .pool submit \
  --name grid-f0 --script train.sh --needs demo_train --gpu-gib 12 --cpu 4 \
  --processes 4 --est-h 2 --probe production-probe --entrypoint train.py --model tiny
compute-scheduler --policy policy.json --state .pool submit \
  --name summarize --script summarize.sh --gpu-gib 0 --after grid-f0
```

Values in the example are requests, not policy defaults. Inspect actual policy
and measured evidence before using them. Waivers need explicit task/deployer
authorization, a concrete reason and expected wasted device time; a waiver does
not override hard limits. Frameworks must respect exported allocation variables.

## Monitor and recover

Use `status`, `show NAME` and the monitor. Distinguish dependency holds, missing
data, stale telemetry, CPU/memory pressure and genuine dispatch faults. Verify
throughput and effective output soon after launch; do not wait through a known
stall. Finish the interaction after submitting and verifying a long chain; use the
deployment's event watcher for continuation rather than prolonged polling.

For a failed job, preserve attempt history, diagnose the root cause, then use
`retry NAME --cascade`. A repeated error needs diagnosis before another retry.
Cancellation is explicit and never automatically retried. `set-cpu` can correct
accounting; it does not change a running process's environment. Do not edit queue
JSON, kill unrelated processes, reset relay services, or bypass node guards.
Shared excess cards require resumable jobs and yield under policy; base/excess
ownership is determined by the keeper, not by the agent.
An interrupted shared-card job returns to pending automatically with its attempt
history retained. Do not duplicate it or use failure retry for that pending job;
its consumers wait for a successful resumed completion. Explicit cancellation
remains final. Invalid deployment policy stops new placements while the router
stays alive; correct authorized configuration and let it reload.

## Report

State module/stage, completed/total units, throughput and ETA, valid output rate,
quality metric, GPU efficiency and peak resources, chosen batch/stacking/KV
settings, deviations and failures. Separate process completion from verified
scientific claims. Include comparison baselines and negative results where the
task calls for them. Identify only decisions outside the existing authorization.
