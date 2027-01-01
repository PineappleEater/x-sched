# Job Script Header Reference

A job says what it needs in lines `# key=value` of its `.sh` script. Without a script, `x-sched run --header key=value`, `headers` in the MCP tool `run_job` and the fields of a [plan](operations.md#plans) say the same.

Parsing rules (`x_sched/kernel/schema.py:header()`):
- Leading `#` characters and surrounding whitespace are stripped.
- Comma-separated list fields accept optional spaces after commas (for example `# after=prep-1, prep-2`).
- Text fields preserve spaces to end of line; scalar numeric/token fields take the first whitespace-delimited token.
- In `# resumable=`, `# exclusive_gpu=`, `# anywhere=` and `# dep_local=`, `yes`, `true` and `on` mean `1`, and `no`, `false` and `off` mean `0`.
- A job with a value that makes no sense, such as `# cpu=many`, is rejected.
- All of these count more than the script, and so do the options of `x-sched run` and `xctl submit`. Only the options of `xctl submit` for the directives in section 6 are for scripts that do not have them.

## 1. Resource Directives

| Directive | Type | Default | Description |
|---|---|---|---|
| `# gpu_gib=` | `float` | `0.0` | Per-GPU VRAM request in GiB. `0` means a CPU-only job. If a script does not say, `x-sched run` asks for 4 GiB on one GPU. |
| `# gpus=` | `int` | `1` | Number of GPUs requested on a single host (`N >= 1`). `N > 1` enables atomic single-host gang scheduling and sets `CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, and `MASTER_PORT`. |
| `# cpu=` | `int` | `1` | Host CPU cores requested. GPU jobs (`gpu_gib > 0`) are floored at `GPU_CPU_MIN = 4` cores. |
| `# host_mem_gib=` | `float` | `0.0` | Host RAM request in GiB (`0` defers to family calibration or solver defaults). |
| `# sm=` | `float` | `0.0` | Expected per-GPU SM busy ratio (`0.0`–`1.0`). Defaults to `1.0` when `exclusive_gpu=1`. |
| `# exclusive_gpu=` | `0 \| 1` | `0` | Request whole-card exclusive access (`1` sets `sm=1.0` and prevents co-location on the assigned GPU). |
| `# est_h=` | `float` | `0.0` | Estimated wall runtime in hours (used when `est_s` is unset; fallback default is `3600 s`). |
| `# est_s=` | `float` | `0.0` | Estimated wall runtime in seconds (takes precedence over `est_h`). |
| `# vram_strict=` | `text` | `""` | Opt out of downward family VRAM calibration when set. |
| `# ram_strict=` | `text` | `""` | Opt out of downward family host RAM calibration when set. |
| `# cpu_strict=` | `text` | `""` | Opt out of automatic family CPU calibration when set. |

## 2. Classification, Priority, and Preemption

| Directive | Type | Default | Description |
|---|---|---|---|
| `# line=` | `str` | `"unassigned"` | Project line for fair-share weights and `line_home` routing. |
| `# card=` | `str` | `""` | Optional experiment or tracking tag displayed in the dashboard and alerts. |
| `# issuer_session=`, `# issuer_label=`, `# submitted_via=` | `str` | found out | Who submits the job, for the dashboard: the coding agent with its session, such as `claude:<session id>`, the same for people to read, and `direct`, `mcp` or `manual`. x-sched takes them from `--issuer` or from the variables that coding agents set. Without either it is your user name. |
| `# kind=` | `str` | `""` | Workload class: `train-small`, `train-large`, `eval`, `llm-serve`, `cpu`, or `api`. Optional under `policy_profile="default"`; required under `strict-lab`. |
| `# priority=` | `int` | `5` | Integer priority (lower number = higher priority; typical range `0`–`10`). |
| `# filler=` | `0 \| 1` | `0` | Marks a low-priority backfill job eligible for preemption by non-filler work. |
| `# resumable=` | `0 \| 1` | `0` | Declares that the script checkpoints and safely resumes after preemption, migration, or a restart of its node. Required for `resumable_only` slots and `> 6h` Colab jobs. |
| `# max_retries=` | `int` | `0` | How often to run the job again, from the start, after a failure ([details](concepts.md#when-a-job-runs-again)). For an array, each item. |
| `# fairness_group=` | `str` | `""` | Locks all tasks in the group to the same GPU hardware tier for fair timing comparisons. |
| `# halving=` | `str` | `""` | Successive halving specification: `group:metric:min\|max:rungs:keep[:min_members[:timeout_x]]` (see `x_sched/gates/halving.py`). |
| `# why=` | `text` | `""` | Free-text submission reason recorded in Hub audit logs. |

## 3. Placement, Pools, and Pins

| Directive | Type | Default | Description |
|---|---|---|---|
| `# pools=` | `list[str]` | `[]` | Hard pool whitelist (normalized to `pool:<id>`, e.g., `# pools=pool:a800,pool:h200`). |
| `# machines=` | `list[str]` | `[]` | Host or pool list. Acts as a hard whitelist unless `# anywhere=1` downgrades it to soft preference (`prefer`). |
| `# anywhere=` | `0 \| 1` | `0` | Treats `# machines=` as a soft preference and relaxes `# after=` locality. |
| `# pin=` | `str` | `""` | Explicit pin mode (e.g., `hard` or `compliance`). |
| `# pin_reason=` | `text` | `""` | Structured justification for hard pins or `exclusive_gpu=1`: `<enum>[: note]`. Enforced under `strict-lab`, warned under `warn`, optional under `default`. Valid enums: `hw_timing_fairness`, `vram_physical_min`, `vllm_whole_card`, `debug_single_host`, `checkpoint_resume`, `huge_data`, `sealed_data`, `eval_holdout`, `shared_fs_pool`, `host_credentials`. |
| `# requires_cap=` | `list[str]` | `[]` | Required host capabilities (for example `colab`, `a100`, `bwrap`). |
| `# privacy=` | `str` | `"normal"` | Privacy tier: `normal` or `restricted` (restricted tasks never run on external/Colab pools). |

## 4. Dependencies, Data, Code, and Outputs

| Directive | Type | Default | Description |
|---|---|---|---|
| `# after=` | `list[str]` | `[]` | Upstream task IDs that must finish (`done`) before this task enters the ready queue. |
| `# dep_local=` | `0 \| 1` | auto | Whether to prefer the parent task's storage pool (`1` by default when `# after=` is set without `# anywhere=`, except for automatically detected pure logic-gate parents). |
| `# needs=` | `list[str]` | `[]` | [Registered data](concepts.md#data) that the job reads. It runs on a node that has all of them, or gets copies first. `$XK_STAGE_<ID>` is where they are. |
| `# workdir=` | `str` | current directory | Directory to run in, like `x-sched run -C`. The node must have it ([details](concepts.md#10-where-a-job-runs)). Cannot be combined with the headers below that name files. |
| `# venv=` | `str` | active one | Virtual or conda environment to use with `# workdir=` and `x-sched run`. Relative paths start at the job's directory. |
| `# needs_files=` | `list[str]` | `[]` | Relative paths under `$XP_WORK` required before launch (must not start with `/` or contain `..`). |
| `# checkpoint_files=` | `list[str]` | `[]` | Relative checkpoint paths under `$XP_WORK` required for resume (must not start with `/` or contain `..`). |
| `# elastic_yield=` | `0 \| 1` | `0` | The job saves a checkpoint and makes room when somebody else needs the GPU ([details](operations.md#cooperative-checkpoints)). Needs `# resumable=1` and one `# checkpoint_files=`. |
| `# code=` | `list[str]` | `[]` | Paths to send with the job besides the files that the script uses, relative to the directory you submit from (`.` for the whole project, [details](concepts.md#10-where-a-job-runs)). |
| `# code_sha=` | `str` | `""` | SHA-256 of an already-uploaded code tarball (usually populated by `xctl submit`). |
| `# env=` | `str` | `""` | The [environment](concepts.md#environments) to run in: its Python is the first on `PATH`, and `$XP_PY`. |
| `# outputs=` | `list[str]` | `[]` | Files or directories that the job writes, relative to the directory it runs in. When the job has ended with exit code 0, x-sched looks for a new file in each of them, copies them to `# home=`, and lets jobs that come `--after` this one use them. Files of earlier jobs in the same directory do no harm. Jobs that run at the same time need directories of their own, such as `results/run1`: x-sched copies a directory as it is when a job ends, also files that another job has not finished. If something is missing, the job ends as `outputs_missing`, and `x-sched why` says what. `# outputs=none`: the job writes nothing that matters. |
| `# output_key=` | `str` | `""` | Optional logical artifact key for task outputs when `# outputs=` is empty. |
| `# home=` | `str` | `""` | Node (or pool) that gets a copy of the outputs, for example your laptop. If you submitted the job there, they arrive in your project, else in the project's directory in the workspace. x-sched never replaces a file there: if another version exists, `x-sched why` names it and says how to go on. Default: `line_home[line]` in `cluster.json`. Without either, the outputs stay on the node that ran the job. |
| `# expect_files=` | `int` | `0` | The least number of new files in `# outputs=`. |
| `# outputs_verify_exempt=` | `text` | `""` | Exempts declared outputs from strict post-run verification with a recorded reason. |
| `# inherit_after_outputs=` | `text` | `""` | Controls automatic inheritance of upstream `# outputs=` artifacts. |
| `# after_outputs_exempt=` | `text` | `""` | Exempts a task from automatic upstream output inheritance. |

## 5. Task Arrays (Dynamic Work-Stealing)

| Directive | Type | Default | Description |
|---|---|---|---|
| `# items=` | `int` | `0` | Number of work items (`0..N-1`) leased dynamically via `/v1/items/<task>`. Setting `items > 0` turns the task into a TaskArray. |
| `# item_proto=` | `str` | `"env"` | How item indices are passed to workers: `env` (runs script once per leased item with `$XK_ITEM`) or `stdin` (a long-lived worker reads item IDs from stdin and answers each of them, see below). |
| `# max_workers=` | `int` | `0` | Maximum concurrent TaskArray workers (`0` = unlimited). |

With `# item_proto=stdin`, the script stays running and loads its model only once. For every item, it reads one line from stdin and then writes `<item> <exit code>` to the file descriptor `$XK_ACK_FD`. It gets the next item only after that, and the item counts as failed if the exit code is not 0. At the end of stdin there are no more items. `x-sched why` names the items that failed, and `x-sched ctl retry` runs only those again.

```bash
# items=100
# item_proto=stdin
while read -r item; do
  python step.py "$item"
  echo "$item $?" >&"$XK_ACK_FD"
done
```

In Python, answer with `os.write(int(os.environ["XK_ACK_FD"]), f"{item} 0\n".encode())`.

## 6. Performance Gate Directives (`strict-lab` / `warn`)

The [performance gate](architecture.md#6-policy-profiles-and-pluggable-gates-x_schedgates) reads these headers. Even if it is off, as with `policy_profile="default"`, the solver goes by `# kind=`, `# packed=` and the `gpu_busy` of the receipt:

| Directive | Description |
|---|---|
| `# perf_receipt=<path>` | Path to a `key: value` receipt file (generated via `xctl receipt <probe-task>`). Parsed `gpu_busy` is propagated to the solver (`receipt_gpu_busy`) to classify heavy vs. light workloads accurately. |
| `# perf_probe=1` | Marks a short (`<= 0.5 GPU-h`) probe run used to collect measurements for a receipt (capped at 2 probes per family per 24 h under `strict-lab`). |
| `# packed=<K>` | Number of independent small runs packed inside one process (`train-small`: `8 <= K <= 16` under `strict-lab`). Appends `:packK` to the calibration key. |
| `# pack_rng=per-run \| init-only` | RNG seeding strategy for packed runs (`train-small`). |
| `# ckpts=<N>` | Number of checkpoints evaluated per process (`eval`: `N >= 4` for multi-checkpoint batches under `strict-lab`). |
| `# workers=<N>` | Worker process count for `cpu` jobs (should match `# cpu=` or `$XP_CPU`). |
| `# concurrency=<N>` | Concurrent request count for `api` jobs (`N >= 8` under `strict-lab`). |
| `# stream_predictions=<val>` | Declares streaming prediction output handling for evaluation pipelines. |
| `# <rule>_exempt=<reason>` | Escape hatches (`kind_exempt`, `pack_exempt`, `ckpt_exempt`, `concurrency_exempt`, `perf_exempt`, `vram_exempt`, `probe_exempt`, `perf_lint_exempt`, `measured_estimates_exempt`) that record an audit entry when a rule does not apply. |

## 7. Runtime Environment Variables Injected by `agent.py`

When `agent.py` launches an attempt, it exports the following environment variables to the job process:

| Variable | Example | Description |
|---|---|---|
| `CUDA_VISIBLE_DEVICES` | `"2"` or `"0,1"` | Assigned GPU index or comma-separated indices for multi-GPU gang jobs (empty for CPU-only jobs). |
| `XP_GPUS` | `"1"` or `"2"` | Number of assigned GPUs (set for GPU jobs). |
| `XP_GPU_INDICES` | `"2"` or `"0,1"` | Assigned GPU index list matching `CUDA_VISIBLE_DEVICES`. |
| `MASTER_ADDR`, `MASTER_PORT` | `"127.0.0.1"`, `"43127"` | Exported automatically for multi-GPU gang jobs (`gpus >= 2`) for PyTorch DDP / `torchrun`. |
| `XP_GPU_GIB`, `XP_GPU_BURST_GIB`, `XP_GPU_FRACTION` | `"20"`, `"24"`, `"0.3000"` | Declared VRAM, effective burst cap, and card fraction. |
| `XP_CPU`, `XP_CPU_DECLARED` | `"8"`, `"8"` | Effective granted CPU cores and originally declared cores (also sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `TORCH_NUM_THREADS`, `OMP_WAIT_POLICY=PASSIVE`, `TOKENIZERS_PARALLELISM=false`). |
| `XP_WORK`, `XP_MACHINE`, `XP_JOB`, `XP_JOB_BASE` | `"/data/ws"`, `"gpu01"`, `"train-f0"`, `"train-f0"` | Directory the job runs in ([details](concepts.md#10-where-a-job-runs)), host identity, task name, and base job name. |
| `XK_TASK`, `XK_ATTEMPT` | `"train-f0"`, `"train-f0~1"` | Task ID and current attempt ID. |
| `XK_STAGE_<ID>`, `XK_STAGE_PATHS` | `XK_STAGE_IMAGES_V2="/data/images"` | Where the data in `# needs=` is on this node. The ID is in capitals, with `_` for other characters (`# needs=images-v2`). `XK_STAGE_PATHS` has all of them as JSON, by their IDs. |
| `XP_LOCAL_HOST` | `"127.0.0.1"` | Address for a server that only this node uses. On WSL2 with mirrored networking it is `127.0.0.2`. |
| `XK_YIELD_FILE`, `XK_RESUME_FROM` | paths | Only with `# elastic_yield=1`: the file whose presence asks for a checkpoint, and the checkpoint to continue from, or an empty string ([details](operations.md#cooperative-checkpoints)). |
| `JOB_PROGRESS`, `XK_CHECKPOINT_FILE`, `XP_PEAK_FILE` | `~/.xkernel/agent-.../progress/...json` | Paths for optional structured progress, checkpoint, and peak-memory reporting. |

## Example Script

```bash
#!/usr/bin/env bash
# line=vision
# kind=train-large
# gpus=2
# gpu_gib=24
# cpu=8
# host_mem_gib=48
# est_h=3.0
# resumable=1
# needs=imagenet-subset
# outputs=runs/vit-ddp-s0/metrics.json,runs/vit-ddp-s0/best.pt
# code=src/,configs/vit.yaml

set -euo pipefail
torchrun --nproc_per_node="${XP_GPUS}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  src/train.py --config configs/vit.yaml --data "${XK_STAGE_IMAGENET_SUBSET}" --out runs/vit-ddp-s0
```
