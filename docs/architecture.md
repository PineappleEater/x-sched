# Architecture

x-sched consists of a Hub, which decides where jobs run, an agent on every node, which runs them, and the commands and the dashboard that talk to the Hub. All of it uses only the Python standard library (3.10 or later).

## Where Things Are

**What you use**

- `x_sched/cli.py`: the `x-sched` command. It hands each subcommand to the module that has it.
- `x_sched/kernel/xctl.py`: the `xctl` command (`x-sched ctl`) with all low-level operations.
- `x_sched/mcp_server.py`: the tools for coding agents (`x-sched mcp`). `x_sched/agent/` has the texts for them, and `install.py`, which is `x-sched install-agent`.
- `x_sched/client/`: what you do with jobs, and what these three share. It runs on your computer.
  - `hub_api.py`: where the Hub is, and requests to it.
  - `run.py`: `x-sched run`. `jobs.py`: `x-sched ps`, `logs`, `cancel` and `why`.
  - `job_command.py` and `job_spec.py`: from a command, from options or from a plan file to a job. `sweep.py`: one job per settings file.
  - `code_files.py`, `code_trace.py` and `send_code.py`: which files are the code of a project, which of them a command uses, and how they get to the Hub.
  - `checks.py`: the checks before a job is sent.
  - `staging.py`: registers and copies data (`xctl stage`), and fetches results from the archive.
  - `job_report.py` and `user_errors.py`: why a job waits or failed, and error messages that say what to do.
- `x_sched/cluster/`: sets up a cluster and keeps it running.
  - `cli.py`: the commands `up`, `down`, `node`, `status`, `init`, `render` and `tunnel`. `deploy.py` starts and stops a cluster, `nodes.py` adds and removes a node.
  - `cluster_json.py`: finds, reads and checks `cluster.json`. `profiles.py`: what the policy profiles turn on. `render.py`: makes the settings of the Hub, the agents and the dashboard from it.
  - `services.py`: the Hub, the dashboard and the agents on this computer. `daemons.py`: how such processes are started, found and stopped. `remote_agent.py`: the agent on another one. `hardware.py`: what a machine has.
  - `connections.py`: SSH, and the tunnels to the Hub. `silent_nodes.py`: why a node is offline. `reconnect.py`: connects it again.
- `x_sched/panel/`: the dashboard.
  - `server.py` answers the browser with the page in `static/` and with data. `views.py` makes the data for each request, `auth.py` is the sign-in.
  - `state.py` asks the Hub every few seconds. `adapter.py` turns the answers into the machines, the queue and the alerts of the page, and `history.py` keeps them for the charts.
  - `rules.py` has the part of the policy that the Rules page shows, and passes on to the Hub what you change there.
  - `static/` is the page. `js/main.js` starts it and keeps it up to date. Each part has a module and a style of its own, such as `timeline.js` and `timeline.css`. The code has the English texts, `i18n/` the translations. There is no build step.
  - `line_palette.py`: the colors of project lines. `demo.py` invents a cluster for `x-sched demo`, and `past.py` what it did before. `personal.py` is off by default. It answers `/api/personal` with private numbers from a file of yours, for a page of your own.

**The Hub, in `x_sched/kernel/`**

- `hub.py`: the main loop. Each `hub_*.py` next to it is one more part of the Hub, for example `hub_submit.py` for new jobs or `hub_outputs.py` for their results. [This table](#3-the-hub-x_schedkernel) has all of them.
- `solver.py` and `solver_plugins.py`: where the next jobs run. A pure function of a snapshot.
- `schema.py`: the database, and how `# key=value` headers become a job. `lifecycle.py`: the states of a job.
- `relay.py`: copies files between nodes. `relay_commands.py` has the shell commands for it, `relay_runner.py` runs them over SSH, `relay_drive.py` goes over a cloud drive, and `resumable_transfer.py` and `remote_exec.py` continue after a lost connection. `script_paths.py`: which files a job reads and writes, judging by its script.
- `workdir.py`, `job_env.py`, `env_locks.py` and `secret_names.py`: the directory and the environment variables of a job, and files that never leave your computer.
- `machine_policy.py`, `policy_limits.py`, `vram_truth.py` and `elastic_yield.py`: the rules of a node, temporary limits, how much GPU memory a job really uses, and jobs that make room for others.
- `runstats.py`, `provenance.py` and `hooks.py`: statistics of finished jobs, who submitted a job, and alerts, with the functions that you add yourself.
- `colab.py`: runs one job on a Colab machine. `colab_sessions.py` starts and stops the machines, `colab_bundle.py` packs what goes there and unpacks what comes back, `colab_drive.py` sends large files over Google Drive, and `colab_vm.py` has the programs that run there. `drive.py` finds the way to Drive, and gives them a key to it that lasts an hour. Which jobs may go to Colab is decided in the Hub, by `x_sched/providers/colab.py`.

**The agent on the nodes**

- `x_sched/agent_src/` is its source. `core.py` is the main loop, and the other files are its parts. [This table](#5-the-agent-x_schedagent_src) has all of them.
- `scripts/build_agent.py` joins them to `x_sched/kernel/agent.py`, the one file that is copied to the nodes. Do not edit that file.

**Around them**

- `x_sched/providers/`: machines that are started when they are needed (Colab, shell commands). In `gcp/`, for Google Cloud, `prices.py` has what a machine costs, `budget.py` the accounts, reservations and caps, `choice.py` which machine to take, and `machines.py` how it is started and deleted. The Hub does not start machines with it yet.
- `x_sched/gates/`: checks at submission, the monitor for idle GPUs, and the efficiency report ([details](#6-policy-profiles-and-pluggable-gates-x_schedgates)).
- `x_sched/perf_kit/`: helpers that job scripts can import ([README](../x_sched/perf_kit/README.md)).
- `x_sched/sim/`: the simulator ([guide](simulator.md)).
- `x_sched/lab/`: `x-sched demo --live`. `live.py` starts a cluster with pretended GPUs on your computer, and `sim_job.py` is the job that runs there.
- `skills/`: the skills for coding agents, for people who copy them from the repository. `x_sched/agent/skills/` are the same files in the package, and a test keeps both equal.
- `scripts/`: building the agent, the search for secrets, the checks before a release, and the recordings in the README (`record/`). `chrome.py` opens the dashboard in Chrome for the last two and for the tests.
- `examples/`: a `cluster.json` for several nodes, and a sweep.

## 1. Pure Solver and Filter/Score Pipeline (`x_sched/kernel/solver.py`, `solver_plugins.py`)

`solver.solve(snapshot, now) -> list[Decision]` is a pure function with zero I/O, zero database access, and zero wall-clock reads. Given an immutable `Snapshot` (`hosts`, `slots`, `tasks`, `running`, `artifacts`, `replicas`, `bw`, `fam_sm`, `slot_util`, `paired_slowdown`, `params`), it deterministically emits `Decision` records (`run`, `drain`, `kill`, `stage`, `acquire`, `release`).

### Shared Placement Pipeline

Both `solver.best_slot()` and `solver.explain()` (`GET /v1/why/<task>`) execute the exact same pipeline in `x_sched/kernel/solver_plugins.py`:

1. **Host filters (`HOST_FILTERS = STATIC_HOST_FILTERS + DYNAMIC_HOST_FILTERS`)**: paused host, per-line host exclusions, target host whitelist, allowed pools, required capabilities, Colab capability/guardrails, artifact staging reachability, host CPU/RAM availability, GPU CPU/RAM reserve, and candidate slot presence.
2. **Slot filters (`SLOT_FILTERS`)**: anti-starvation reservation, slot online state, `resumable_only`, `fairness_group` hardware-tier lock, Colab A100 threshold gate, card VRAM fit, VRAM/SM capacity, per-card CPU stacking cap, `stack_gate` heavy co-location headroom check, `quota_group` acquisition cap, and Colab ETA gain check.
3. **Soft scoring (`SCORERS`)**: ranks surviving candidate slots (or multi-GPU gangs):
   - **`scoring='legacy'` (default)**: multiplicative heuristic (`legacy_score`).
   - **`scoring='cost'`**: unified seconds-based cost model (`cost_score`, `total_s = finish_time_s + opportunity_cost_s + policy_cost_s`; see [docs/cost-model.md](cost-model.md)).

### Single-Host Multi-GPU Gang Scheduling (`gpus > 1`)

`Req.gpus` carries the per-task GPU count (`# gpus=N` or `--gpus N`). For `gpus > 1`:
- Candidate evaluation selects the lowest-cost set of `N` eligible slots on the same host (all `N` slots must pass `SLOT_FILTERS` simultaneously).
- Gang score aggregates per-slot scores via `max(scores) + 0.01 * sum(scores)`.
- `Decision.slots` records all `N` slot IDs (`Decision.slot = slots[0]`). `RunV.slots` and `Attempt.slots` keep every assigned slot booked until completion.
- At launch, the agent exports `CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, and an ephemeral `MASTER_PORT`.

### Measured Solver Latency

One round for 50 GPUs, 40 running and 1,000 waiting jobs takes **7.0 ms** (median, p95 7.3 ms) on an Apple M4 Pro, with either way of scoring. `SpeedTests` in `tests/test_solver.py` fails if it takes more than 10 ms.

## 2. Explicit Task Lifecycle FSM (`x_sched/kernel/lifecycle.py`)

All Hub task state changes go through `transition_task(task, to_state, now=..., reason=...)`:

- Validates `VALID_TRANSITIONS` across `pending`, `running`, `verifying_outputs`, `outputs_missing`, `done`, `failed`, and `cancelled`, raising `InvalidTransitionError` on illegal jumps.
- Maintains `finished_ts` and transition audit fields (`last_transition_ts`, `last_transition_from`, `last_transition_reason`, `transitions`).
- Separates user-declared spec keys (`Task.hdr`) from mutable runtime scheduler state (`Task.status: TaskStatus`), persisting clean spec-only `hdr` alongside `status` in SQLite while preserving backward-compatible `TaskHdr` indexing.

See [docs/concepts.md](concepts.md) for the full state transition diagram.

## 3. The Hub (`x_sched/kernel/`)

The Hub is one process. Jobs, attempts and GPUs are in memory and in SQLite (`schema.py:DB`, in WAL mode), and only its main thread changes them. A request that changes something waits for that thread. All others read the view that was published last (`hub.view`), so they never wait for a round.

The class `Hub` has these parts:

| Module | What it does |
|---|---|
| `hub.py` | The main loop and the round: takes the snapshot, asks the solver, carries out its decisions, and publishes the view. Takes the lock that lets only one Hub run (`hub.lock`) |
| `hub_http.py` | The [HTTP API](api.md): checks the signatures and who may ask what |
| `hub_why.py` | What a job waits for and what speaks against each node (`x-sched why`), and since when a node is silent |
| `hub_uplink.py` | What the agents send: heartbeats, GPUs, and events of their attempts |
| `hub_submit.py` | New jobs: what is refused, what gets a warning, and pins that become a mere preference (`pin_policy`) |
| `hub_ops.py` | Cancel, retry, change, `xctl stage`, and families on hold |
| `hub_snapshot.py` | Builds the `Snapshot` for the solver, and with it decides which jobs are ready |
| `hub_calibration.py` | Books what earlier jobs of a family used (P95 of GPU memory, memory and CPU cores), lends idle CPU cores, and estimates when a family is done |
| `hub_attempts.py` | The end of an attempt: done, again or failed. More GPU memory after an out-of-memory error, nodes that are ruled out, and jobs that can never start |
| `hub_array.py` | Jobs with `# items=`: gives items to workers (`/v1/items/<task>`) and sees when the last one is done |
| `hub_code.py` | The code that jobs bring along (`<sha>.tgz`) |
| `hub_inputs.py` | What a job reads: outputs of other jobs, files in the workspace, and environments. Starts the copies that it needs |
| `hub_outputs.py` | What a job wrote: checks it, registers it for other jobs, and sends it home |
| `hub_relay.py` | Orders copies from `relay.py`, and registers what has arrived |
| `hub_portable.py` | Jobs that may leave the node that they were pinned to (`/v1/portable`) |
| `hub_privacy.py` | Jobs and files that have to stay where they are |
| `hub_policy.py` | `policy.json`: who may use which GPU, the modes of the nodes, and the parameters of the solver |
| `hub_metrics.py` | Keeps measurements for 14 days, goodput, advice, `/v1/metrics`, and the comparison of two ways to score |
| `hub_breaker.py` | `FamilyBreaker`: puts a family on hold when its jobs keep failing in the same way, and resumes it when one succeeds |
| `hub_drive.py` | `DriveLeaseCoordinator`: how many jobs may write to a cloud drive at the same time, and the pause after an HTTP 429 |
| `env_locks.py` | Which version of an [environment](concepts.md#environments) a node has: the hash in its `hosts.json`, else the one of `lock.txt` |
| `hooks.py` | Alerts and the operations log (`notify.jsonl`, `audit.jsonl`), and the functions of your own in `~/.xkernel/hooks.py` ([details](operations.md#alert-and-audit-hooks)) |

There are two ways to add a part:

- **A class of its own, which the Hub holds**, for a topic that has a state of its own in a file of its own: `FamilyBreaker`, `DriveLeaseCoordinator` and `ColabProvider` (`hub.breaker`, `hub.drive`, `hub.colab`). It gets the settings and a few callbacks, and is tested without a Hub.
- **A mixin**, for code that reads and writes jobs, attempts and GPUs. It is part of the class `Hub` and uses what the others define, but never imports `hub.py`. No two parts define the same method. `tests/test_hub_parts.py` checks both.

### Shadow-Mode Solver Evaluation

When `hub.json` sets `"solver_shadow": "cost"` (or `"legacy"`), each `Hub.round(now)` evaluates the shadow scorer in an isolated `try/except` block (saving and restoring `solver.LAST_STARVE` so live scheduling is untouched), logs `SOLVER_SHADOW_DIFF` on dispatch discrepancies, and exposes rolling counters (`rounds`, `diff_rounds`, `diff_rate`, `active_ms_avg`, `shadow_ms_avg`, `recent_diffs`) at `GET /v1/metrics`.

## 4. Elastic Compute Providers (`x_sched/providers/`)

Backend-specific cloud/elastic behavior lives behind the `Provider` interface (`base.py`) and `ProviderRegistry`:

- **`Provider` hooks**: `matches_slot(slot)`, `eligible(task, ctx)`, `prepare_run(task, slot, cmd)`, `expiry_plan(policy, now)`, `acquire(slot)`, `release(slot)`, and `solver_params(policy, now)`.
- **`ShellProvider` (`shell.py`)**: Generic config-driven provider wrapping `acquire_cmd` / `release_cmd` from `hub.json` (`providers.<name>`, `booking`, or `virtual_slots`) with per-`quota_group` locking so concurrent acquisitions cannot race account caps. Suitable for RunPod, Lambda, Slurm partitions, or custom VM scripts.
- **`ColabProvider` (`colab.py`)**: Encapsulates Colab eligibility checks, FIFO credit-expiry urgency planning, exponential failure backoff, Drive input manifests, and script/bundle preparation.

## 5. The Agent (`x_sched/agent_src/`)

Nodes need neither the repository nor any package. They get one file, `x_sched/kernel/agent.py`, which uses only the standard library. It is built from these files:

| File | What it does |
|---|---|
| `core.py` | The main loop: asks the Hub for work, starts what it says, reports back, and replaces itself when the Hub has another version |
| `hub_client.py` | Signed requests to the Hub. Replies without the signature of the cluster are refused |
| `code_sync.py` | Brings the code of a job to its directory, without touching files that x-sched did not write |
| `job_env.py` | The Python, the environment variables, the CPU cores and the GPU memory that a job gets |
| `runner.py` | Starts jobs in process groups of their own and the workers of arrays, and reports how they ended |
| `failures.py` | Why a job failed: out of GPU memory, a missing module or file, or the last line of its log |
| `gpus.py` | What `nvidia-smi` says, which of it belongs to jobs, and what is left to offer |
| `job_usage.py` | What each job uses, measured every 5 seconds: memory, CPU, GPU and progress. All of it is added up in the receipt of the job |
| `telemetry.py` | What the whole node uses, measured every second and sent to the Hub for the dashboard |
| `processes.py` | What `/proc` says about processes: which job they belong to, and how much memory and CPU they use |
| `job_processes.py` | Stops jobs, also what they have started in other process groups or left behind, and never a process that is not theirs |
| `protect.py` | When to start no more jobs, and which job to stop before the node runs out of memory (CPU jobs first) |
| `storage.py` | Measures shared storage, and pauses the node while it is very slow |
| `stale_processes.py` | Finds old processes that hang in the kernel or still compute after their session has ended |
| `capabilities.py` | What a job can ask for with `# requires_cap=`, such as a sandbox |
| `background.py` | Runs what can hang, such as reading from NFS, without waiting for it forever |
| `files.py` | JSON files, fingerprints and links |

`python3 scripts/build_agent.py` builds the file, and with `--check`, as in CI, it tells whether it is up to date. All parts end up in one namespace, so a name can only be defined once, and imports have no `as`. The script says so if that is not the case.

## 6. Policy Profiles and Pluggable Gates (`x_sched/gates/`)

What the profiles `default`, `warn` and `strict-lab` turn on is in `x_sched/cluster/profiles.py`.

| File | What it does |
|---|---|
| `registry.py` | What a gate is: `check(specs, ctx) -> GateResult`. Two are built in, `pin_policy` and `perf_gate`. Others come from `gates` in `cluster.json`, `XK_GATES`, entry points (`x_sched.gates`) or `registry.register()` |
| `pin_policy.py` | The reasons for which a job may insist on certain nodes |
| `perf_gate.py` | The performance gate. It asks the files below, and keeps a record of the rules that were skipped |
| `directives.py` | What a job says in its `# key=value` lines |
| `kinds.py` | Rules for each `# kind=`, for example several checkpoints in one evaluation |
| `receipt_rules.py` | Which jobs need a performance receipt, and what it has to show |
| `receipts.py`, `receipt_eta.py`, `vram_plan.py` | What is in a receipt, and how much time and GPU memory a job needs according to it |
| `signed_receipts.py`, `probe_receipt_gate.py` | Receipts that `perf_kit/train_runner.py` has measured and signed |
| `lint.py`, `training_step.py` | Mistakes in the code of a job that leave the GPU waiting |
| `gpu_idle_guard.py` | Finds jobs that hold a GPU and do not use it. It reports them and puts the waiting jobs of the same family on hold, until one has shown that the problem is gone. Running jobs go on |
| `waste_rules.py` | What counts as a waste: an idle GPU, one that waits for the CPU, too many cores or processes, short jobs that hardly use the GPU. Jobs that wait for storage or load a model are left alone |
| `auto_guard.py` | Runs it once a minute in a cluster that `x-sched up` has started |
| `halving.py` | Ends the weaker jobs of a sweep early |
| `goodput.py` | How well the GPUs were used, in numbers for the dashboard |
| `audit.py`, `audit_report.py` | The report `x-sched audit`: how many GPU hours were used and wasted, and which jobs are worth speeding up. Its numbers and its text |

## 7. Offline Simulator (`x_sched/sim/`), `perf_kit`, and Panel (`x_sched/panel/`)

- **`x_sched/sim/`**: Deterministic discrete-event simulator (`engine.py`, `trace.py`, `synth.py`, `metrics.py`, `cli.py`) supporting synthetic workloads, recorded traces, single-host multi-GPU runs, pluggable co-location slowdown functions, and `--compare` A/B reports. See [docs/simulator.md](simulator.md).
- **`x_sched/perf_kit/`**: Reusable GPU/CPU acceleration helpers (`packed_dataset.py`, `cpu_gpu_pipeline.py`, `shared_vllm.py`, `torch_fast.py`, `api_eval_runner.py`, `gpu_handoff.py`, `manifest_verify.py`, `paired_stats.py`, `video_roi.py`), automatically bundled when imported by submitted scripts.
- **`x_sched/panel/`**: The dashboard, a web server in one process (`server.py`, port `8787` for `x-sched demo` and `panel`, `8791` for `x-sched up`). The page asks for the numbers of the machines every second, and the server tells it when there is a new snapshot of the Hub. It keeps a sample every 10 seconds for two hours in memory, and one every minute for 30 days in a SQLite file.
