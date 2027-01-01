# Core Concepts

This document defines the domain objects and lifecycle rules used across `x-sched`.

## 1. Storage Pools (`pool:<id>`)

A **pool** represents a shared filesystem boundary (for example `pool:local`, `pool:a800`, `pool:lab-nas`, or `pool:drive` for cloud storage).

- Each host has one primary local pool (`pool`) and zero or more directly readable `shared_pools` (for example a lab NAS mounted on two servers).
- Two hosts in the same pool can read each other's artifacts with zero transfer time (`stage_s = 0`).
- Moving an artifact between different pools is handled by `x_sched/kernel/relay.py` using measured inter-pool bandwidth (`Snapshot.bw`).
- `pool:drive` is the canonical pool name for elastic Colab/Drive slots.

## 2. Project Lines (`line`)

A **line** is a research project or team queue used for fair-share accounting and home-storage routing.

- Fair-share weights live in `policy.json -> line_weights` (configured via `cluster.json -> lines`).
- A job that names no line counts as `unassigned`. The dashboard can sort such jobs by their names: see `cluster.json -> line_prefixes`.
- `line_home` names the pool that gets a copy of the outputs of each line, unless a job has its own `# home=`.

## 3. Job Families (`family`)

A **family** groups repeated runs of the same workload (such as folds, seeds, or parameter sweeps).

- Derived automatically from task names by stripping trailing `-(f|s|p|v|r|seed|fold|rep)<digits>` suffixes and replacing standalone numeric segments with `N` (`x_sched/kernel/schema.py:family()`).
- Calibration keys (`calib_key`) further normalize numeric indices while preserving revision tokens (`v2`, `r3`, `p3r3`) and `:packK` suffixes so packed jobs do not reuse single-run resource estimates.
- Used for:
  - Per-family P95 VRAM, host RAM, and CPU calibration (`hub_calibration.py`).
  - Per-tier paired co-location slowdown tables (`Snapshot.paired_slowdown`).
  - Family circuit breakers (`x_sched/kernel/hub_breaker.py`), which put queued siblings on hold after repeated identical failures or GPU waste.

The breaker trips after 2 failed imports or missing code files in a day, 3 failures in an hour that happen within 2 minutes of the start, or 20 other failures in an hour. The job that failed last ends as failed, and so does a running sibling that then fails in the same way. Waiting siblings stay queued, and `x-sched why` and `x-sched run --wait` tell you so. Fix the cause and run `x-sched ctl retry <job>` for a failed job or `x-sched ctl family resume <family>` for the waiting ones. Either lifts the hold. So does a new job of the family if no sibling waits. Holds by a person or by the GPU guard need `family resume`.

## 4. Job Kinds (`kind`)

The `# kind=` header (or `--kind` flag) classifies how a job uses hardware and how the solver and `perf_gate` treat it:

| Kind | Resource | Solver Behavior | `strict-lab` Gate Rules |
|---|---|---|---|
| `train-small` | GPU | Always treated as heavy (`HEAVY_KINDS`); prefers empty cards over stacking past baseline | `# packed=K` (`8 <= K <= 16`) + `# pack_rng=per-run\|init-only` (or `# pack_exempt=`); receipt required at `>= 15 GPU-h` |
| `train-large` | GPU | Always heavy; requesting `>= whole_frac` (0.60) VRAM runs whole-card without heavy peers (`WHOLE_KINDS`) | Receipt with `bf16`, `compile`, `fusion` at `>= 15 GPU-h` |
| `eval` | GPU | `FILL_KINDS`: fills spare VRAM on occupied cards when heavy jobs wait; spreads to empty cards if `>= eval_spread_gib` and idle cards exist | `# ckpts=N` (`N >= 4` when batch has `>= 4` checkpoints) or `# ckpt_exempt=`; receipt at `>= 15 GPU-h` |
| `llm-serve` | GPU | Always heavy and `WHOLE_KINDS` (whole-card isolation when `>= whole_frac` VRAM) | Receipt with `concurrency`, `prefix_cache`, `tp_instances` at `>= 15 GPU-h` |
| `cpu` | CPU-only | Routed by `cpu_host_cost` using live `load1m`, booked CPU/RAM, and control-plane penalties | `# workers=` must match `--cpu` or `$XP_CPU` |
| `api` | CPU / Network | `FILL_KINDS`; dispatch retries are capped (`api_dispatches`) to avoid duplicate external billing | `# concurrency=N` (`N >= 8`) or `# concurrency_exempt=` |

When `policy_profile` is `"default"`, `# kind=` is optional; when provided, it is always honored by the solver.

## 5. Slots (`Slot` / `SlotV`)

A **slot** is the schedulable unit on a host:

- GPU slots have IDs `<host>/<index>` (for example `gpu-node-a/0`), a hardware `tier` (`24g`, `32g`, `80g`, `141g`, `l4`, `a100`), usable `vram` (GiB), and optional `quota_group`.
- CPU-only capacity is represented by a single `<host>/cpu` slot (`index=None`, `tier='cpu'`).
- Slot states:
  - `up`: online and ready to accept dispatches.
  - `acquirable`: elastic/on-demand slot (e.g., cloud VM) that the solver can request via an `acquire` decision.
  - `booting`: acquisition in progress.
  - `reclaim`: marked for reclamation (no new tasks; draining).
  - `down`: offline or disabled via `gpu_access` (`off` or `lent`).
- **Single-host multi-GPU (`--gpus N`)**: A task requesting `req.gpus = N > 1` reserves `N` slots on the same host atomically. The primary slot is `attempt.slot` (`slots[0]`), and all occupied slots are listed in `attempt.slots` / `RunV.slots`.

## 6. Pins and Preferences (`pools`, `prefer`, `pin_reason`)

- **Soft preference (`prefer`)**: Passing `--machines` with `--anywhere` (or after pin softening) steers the solver toward those pools (`prefer_mismatch_frac` penalty elsewhere) without blocking placement on idle pools.
- **Hard pin (`pools` / `pin=hard`)**: Restricts placement to the listed pools only. Under `strict-lab` (`pin_gate_mode="enforce"`), hard pins and `exclusive_gpu=1` require a structured `# pin_reason=<enum>[: note]` from `x_sched/gates/pin_policy.py`:
  - `hw_timing_fairness`, `vram_physical_min`, `vllm_whole_card`, `debug_single_host`, `checkpoint_resume`, `huge_data` (`>= 300 GB` registered needs), `sealed_data`, `eval_holdout`, `shared_fs_pool`, `host_credentials`.
  - `data_local_only` is retired; declare `# needs=` / `# outputs=` / `# env=` instead.
- **Smart pin softening (`pin_soften`)**: When enabled in `hub.json`, the Hub can soften eligible hard pins (for example converting `hw_timing_fairness` into a dynamic `fairness_group` hardware-tier lock) so jobs run across equivalent hardware without waiting on a single busy host.

## 7. Artifacts and Replicas

An **artifact** (`Artifact` in `x_sched/kernel/schema.py`) is any versioned input or output tracked by the Hub across storage pools:

- `dataset` / `weights` / `thin` / `checkpoint`: [data that you register](#data).
- `code:<sha256>`: immutable tarball of source paths declared via `# code=`, uploaded to the Hub and fetched by agents on launch.
- `work:<task>` and `work-static:<line>:<rel_path>`: job outputs declared via `# outputs=` and static workspace inputs. A job that follows another one runs where the outputs are. With `solver.allow_stage: true` in `cluster.json` the Hub copies them to other nodes instead.
- `env:<tag>`: a Python [environment](#environments) that x-sched builds from a recipe.
- **Privacy tiers**: `normal` (may be staged across reachable pools, including `pool:drive`) vs `restricted` (limited to explicit `whitelist` pools; never copied to `pool:drive`).

### Data

`x-sched ctl stage register images-v2 /data/images --remote gpu-node-a` says that this node has the data. Leave out `--remote` for data on this computer, and register every copy, one for each pool. A job with `# needs=images-v2` then runs where the data is, and finds it in `$XK_STAGE_IMAGES_V2`. With [`relay.stage_datasets`](configuration.md#copies-between-nodes) it can also go to other nodes, which get a copy before it starts. `x-sched ctl stage copy images-v2 --to gpu-node-b` makes one now.

### Environments

A job can name an environment with `# env=torch-cu128`, and then runs with the same packages on every node. The recipe is a directory `~/.xkernel/envs/torch-cu128` on the machine of the Hub (`envs_dir` in `hub_extra` is another place for it), with

- `lock.txt`: the packages with their exact versions,
- `python_version`: for example `3.11`,
- `probe.py`: a program that fails if the environment does not work,
- `hosts.json`, if there are nodes where it cannot work: `{"gpu-node-c": {"status": "unsupported"}}`.

`~/.xkernel/envs/build_env.sh` builds all of them. x-sched copies it to the node together with the recipe and calls `bash build_env.sh torch-cu128 DIR`. It has to make `DIR/torch-cu128/bin/python`, and to end with the line `ENV_OK torch-cu128 <SHA-256 of lock.txt>`. This one is for nodes with [uv](https://docs.astral.sh/uv/):

```bash
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/$1"
env=$2/$1
sha=$(python3 -c 'import hashlib; print(hashlib.sha256(open("lock.txt", "rb").read()).hexdigest())')
if ! grep -qsx "lock_sha256=$sha" "$env/.env_ok"; then
  uv venv --allow-existing --python "$(cat python_version)" "$env"
  uv pip sync --python "$env/bin/python" lock.txt
  "$env/bin/python" probe.py
  echo "lock_sha256=$sha" > "$env/.env_ok"
fi
echo "ENV_OK $1 $sha"
```

`DIR` is `data` of the node in `cluster.json`. Build the environment with `x-sched ctl portable env-build torch-cu128 --pool pool:a800`, or let other nodes build it when a job needs it: `"relay": {"env_auto_build": true}`. One that is already there needs no recipe: `x-sched ctl portable env-register torch-cu128 /data/envs/torch-cu128 --pool pool:a800`.

## 8. Policy Profiles (`default`, `warn`, `strict-lab`)

A profile decides what x-sched asks for when a job is submitted. `default` accepts jobs as they are. `warn` says what is missing, such as a `# kind=`, a performance receipt or the reason for a pin. `strict-lab` rejects such jobs. The [configuration reference](configuration.md#2-policy-profiles-and-custom-gates) lists what each of them checks, where to set it, and how to add checks of your own.

## 9. Task Lifecycle State Machine

Every Task state mutation in the Hub (`hub.py` and `hub_*.py`) goes through `transition_task()` in `x_sched/kernel/lifecycle.py`, which validates `VALID_TRANSITIONS`, updates `finished_ts`, and records audit metadata (`last_transition_ts`, `last_transition_from`, `last_transition_reason`, `transitions`) in `Task.status`.

```mermaid
stateDiagram-v2
    [*] --> pending : submit
    pending --> running : dispatch attempt
    pending --> verifying_outputs : TaskArray all items done (with outputs)
    pending --> done : TaskArray all items done (no outputs)
    pending --> failed : static doom / TaskArray item failure
    pending --> cancelled : xctl cancel / halving elim

    running --> pending : stopped for another job / early failure because the node lacks something / retries left
    running --> verifying_outputs : attempt rc=0 (declared outputs)
    running --> done : attempt rc=0 (no outputs to verify)
    running --> failed : failed, killed or lost, and no retries left
    running --> cancelled : xctl cancel / halving elim

    verifying_outputs --> done : outputs verified & synced
    verifying_outputs --> outputs_missing : missing files / verify timeout
    verifying_outputs --> cancelled : xctl cancel

    outputs_missing --> verifying_outputs : re-verify / late sync
    outputs_missing --> pending : xctl retry

    failed --> pending : xctl retry
    cancelled --> pending : xctl retry
    done --> pending : xctl retry (explicit retry=True when post-sync missing)

    done --> [*] : archived after 24h
    failed --> [*] : archived after 24h
    cancelled --> [*] : archived after 24h
```

### When a Job Runs Again

**A job runs once.** If it fails, is killed, or disappears with its node, it ends as `failed`. x-sched does not start it again by itself, because another run from the start could replace the checkpoints and results that it has already written. `x-sched ctl retry <job>` runs it again. With `x-sched run --retries N`, or `# max_retries=N` in the script, x-sched does so up to `N` times after any failure. The same goes for each item of an array.

Two kinds of jobs start again without being asked:

- A job that stops in its first ten minutes because its node lacks something. If it runs out of GPU memory, it gets more, or another GPU. If a command, a Python module or a file is missing, it goes to another node, if there is one that can run it.
- A job that is made for it. `# filler=1` jobs give way to others and wait for their next turn. `# resumable=1` jobs continue from their last checkpoint when they were killed, ran out of memory, or their node was restarted.

The log of a job shows where a new run begins, and `x-sched why <job>` lists the runs before.

### Spec vs. Runtime Status Separation

The Hub separates immutable user-declared spec metadata (`Task.hdr`) from mutable scheduler runtime state (`Task.status`, dataclass `TaskStatus`):

- **`Task.hdr`**: User headers (`kind`, `card`, `outputs`, `code`, `code_sha`, `pin_reason`, `perf_receipt`, `env`, `home`, `packed`, `halving`, etc.).
- **`Task.status`**: Runtime tracking (`sync`, `drive_archive`, `gpu_oom_n`, `gpu_oom`, `co_loc_oom`, `co_loc_avoid_slots`, `excluded`, `pin_softened`, `halving_elim`, `rc0_attempts`, `api_dispatches`, `last_transition_*`, `transitions`).
- SQLite persists clean spec-only `hdr` alongside `status` and transparently migrates legacy rows on load.

## 10. Where a Job Runs

**`x-sched run`** runs a command in the directory you submit it from, with the virtual or conda environment that is active there. `-C DIR` names another directory, and the paths in the command start there. Files are not copied: the job goes to a node that has the directory. A node looks for

1. the same absolute path,
2. the same place in its home directory, if you submit from inside yours. `~/proj` on your laptop is `~/proj` on the server.
3. the same place in its workspace, if you submit from inside yours.

The directory must also contain the scripts that the command names. Nodes without them are skipped, and no cloud machine is started for such a job. A copy that x-sched made for an earlier job does not count, because nobody keeps it up to date. If no node is left, the job fails and `x-sched why` names what is missing.

A node may have another version of the project. The job uses that version, and x-sched tells you which of the scripts, modules and settings files that the command uses differ from your copy. It compares up to 64 files. It also tells you if the node does not have the environment. The job then uses the default `PATH` of that node. These notes are in the job's log and in `x-sched why`.

**Environment variables.** A job does not get the other variables of your shell. `--env NAME` passes one on, and `--env NAME=VALUE` sets one. The submission names the variables that your shell has and that the scripts, modules and settings files of the job read. Jobs on this machine also have the variables that the shell had when `x-sched up` started the agent. After a change, `x-sched down` and `x-sched up` bring the new values. `env` in the settings of a node adds some to every job there. x-sched itself sets `CUDA_VISIBLE_DEVICES` and the variables that begin with `XP_` or `XK_`. The values of `--env` are kept with the job in `~/.xkernel`, which only you can read. `x-sched why` and the MCP tools show `(hidden)` for a variable whose name looks like a secret, such as `WANDB_API_KEY`, and for the login in an address such as `postgres://me:password@host`.

**`x-sched run --code .`** sends the project with the job, except for what Git ignores. `--code src,configs` sends these paths and the files that the command uses. The machine that you submit from does not need a copy and runs the job in place, with the files as they are when it starts. So does a node with the same files at the same path, for example on a shared filesystem.

Every other node keeps a copy in its workspace, which is `~/workspace` unless you set `work` for the node. Each project has its own directory there: the code of `~/proj/a` goes to `~/workspace/proj/a`, and that of `/data/a` to `~/workspace/data/a`. A project goes to a directory like `~/workspace/my_proj-3f9a1c` instead if its path has spaces or other special characters, or if another project has that directory already. Once a project has a directory, it keeps it. The job runs there, so the files that it writes are there too.

**`x-sched ctl submit`** and `plan` always send the files that the command uses: the scripts and settings files that it names, the local modules that they import, the other modules next to a script, and small text files that the code names where it reads them, as in `open("configs/a.yaml")` or the `config_path` of Hydra. x-sched cannot see everything that a program opens, such as `_base_` configs or whatever `make` starts. The submission lists what it sent. A node has the other files of the project only if an earlier job brought them, and maybe in an old version. `--code` adds more files, and `--code .` everything.

**What stays behind.** The submission lists it.

- What Git ignores. The submission lists it only if the command or its code names it, such as `data/`.
- Secrets: `.env` files, private keys, and the credential files of common tools, also behind a link and as backups such as `.env~`. Files whose name looks like a secret, such as `hf_token` or `passwords.txt`, stay behind unless you name the file itself in `--code`.
- Data files such as `.npy` or `.pt`, unless you name the file itself in `--code` or `# needs_files=`.
- Files over 20 MiB. Put them into the project's directory on the node yourself. With `# needs_files=` a job runs only where its files are. If no node has them, it fails and says so. A job for one node (`--node`) waits until they are there.
- Files that the code reads, if it also writes them, if Git ignores them, or if they are in a directory such as `outputs/` or `logs/`. They are probably results or settings for this machine only. Name the file in the command or in `--code` to send it. With `--code .` only what Git ignores stays behind.
- Modules next to a script if Git ignores them and no import names them.
- Links to directories, and links to hidden files or to files of other users outside of the project.
- Paths in `code_exclude` in `cluster.json`, a list of regular expressions. These are not listed.
- Local copies of what the job, or a job it comes `--after`, declares as `# outputs=`. Source code among them, and files that the code reads, are listed. Source code is sent if the command uses modules from the same directory, such as `models/net.py` with `# outputs=models`.

**What x-sched replaces.** Only files that it wrote itself. If it would overwrite other code or settings, the job fails, nothing is changed and the reason names the file. Files that the new version no longer has are removed, if they are below the paths that you send and nobody has changed them. With `--code .` that is the whole project. Data files such as `.npy` or `.pt`, and what Git ignores except for source code, stay once a job has brought them, because `--code .` does not send them and other jobs may be using them. Only a job that names the path in `--code` updates them. What jobs write stays, and so do `# needs_files=` that you did not have when you submitted the job. Tables, logs, images and files like `metrics.json` that changed after x-sched began to use the workspace count as results: they stay as they are, and the job's log says so. So do files in the `# outputs=` of earlier jobs, except for source code and for files that the command names. The same goes for any file that changes after a job has started, when the job is retried or an array starts its next item. A workspace that belongs to x-sched alone can skip these checks with `code_sync: true` in the node's settings.

**One version at a time.** A node has one copy of a project. Every job gets its own version of the code right before it starts, and so does every item of an array. A job may still be loading modules in its first 60 seconds, so jobs of the same project with another version wait that long. Later, the log of a running job says which of its files another job replaced. Agents that share a workspace over a network filesystem do not wait for each other. Give each node its own `work` directory if they run different versions at the same time.

**Scripts that declare files** (`# code=`, `# needs_files=`, `# outputs=`, `# checkpoint_files=`) always bring their code, also with `x-sched run ./job.sh` or `x-sched run -- bash job.sh`. So does a job `--after` one with `# outputs=`, because it probably reads them. The paths start in the directory of the job. The Hub looks for them in the directory of the project in the workspace. On a machine where the job runs in place, x-sched makes that directory a link to the project. If the directory already has other files, x-sched leaves them alone and the job runs there. Its log and `x-sched why` say so.

`$XP_WORK` is the directory that the job runs in.
