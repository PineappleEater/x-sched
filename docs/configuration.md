# Configuration Reference

All cluster-specific topology, hostnames, SSH aliases, HMAC keys, privacy rules, and policies live outside the Git repository (by default under `~/.xkernel/`).

## 1. Single-File Cluster Config (`cluster.json`)

`x-sched up` creates `~/.xkernel/cluster.json` for this machine the first time it runs, and `x-sched init` for the nodes that you name (see [examples/cluster.example.json](../examples/cluster.example.json)). Both look for GPUs, CPU cores and memory, and use the next free port if another program has 18800 or 8791. `init` does not touch an existing file. `x-sched render` and `x-sched up` compile it idempotently into `hub.json`, `agent-<host>.json`, `policy.json`, `dashboard.config.json`, `keys/`, and `env.sh`.

Search order for `load_cluster_profile()`:
1. Explicit CLI path argument
2. `$XK_CLUSTER_CONFIG` (set to `"none"` to force empty defaults in tests)
3. `$XK_STATE_DIR/cluster.json`
4. `<workspace>/experiments/plans/cluster.json` or `<workspace>/cluster.json`
5. `~/.xkernel/cluster.json`

### Top-Level Sections

| Section | Type | Description |
|---|---|---|
| `cluster_name` | `str` | Display name for the cluster. |
| `state_dir` | `str` | Local directory for compiled configs, keys, SQLite DB, logs, and PID files (default `"~/.xkernel"`). |
| `hub` | `dict` | Hub settings: `host`, `ssh`, `listen` (default `"127.0.0.1:18800"`), `panel_port` (default `8791`), `panel_login` (default `true`; `false` serves the dashboard without sign-in to anyone who can reach the port), `work`, optional `stats_remote`, `colab_relay_pool`. |
| `defaults` | `dict` | Cluster-wide defaults: `slot_mode` (`"shared"`), `auto_update` (`true`), `policy_profile` (`"default"`), optional `perf_gate_mode`, `pin_gate_mode`, `script_path_guard`, `strict_outputs`, `gates`. |
| `nodes` | `dict[str, dict]` | Per-host definitions (key = host name). Fields: `ssh` (`""` for local), `pool`, `shared_pools`, `work` (default `"~/workspace"`), `data`, `slot_mode` (`"owned"` \| `"shared"` \| `"reserve"`), `tunnel` (`bool`), `tunnel_port` (the port of the Hub as seen from the node, if another program there uses `hub.listen`; x-sched chooses it), `baseline_cards`, `prime`, `cpu`, `ram_gib`, `mem_floor_gib`, `disk_floor_gib` (the node starts no jobs while the disk of `work` has less free space, default `1`), `disk_floors_gib` (the same for other disks, e.g. `{"/data": 50}`), `quota_group`, `extra_path`, `capabilities`, `gpu_source`, `label`, `mode`, `allowed_gpus`, `retired`, `gpus` (per-GPU `total_gib` / `limit_gib`, the most that x-sched may use of it / `tier` / `name`, filled in by `x-sched node add`; GPUs that you remove from it are not used), `gpu_total_gib`, `tier`, `env` (extra job environment), `code_sync`, `agent_extra` (any other `agent.json` key). |
| `code_exclude` | `list[str]` | Regular expressions for paths that are never sent with a job, for example `["(^\|/)private/"]` ([details](concepts.md#10-where-a-job-runs)). |
| `lines` | `dict[str, float]` | Project line fair-share weights (for example `{"vision": 1.0, "llm": 1.5}`). |
| `line_prefixes` | `dict[str, str]` | The line under which the dashboard shows jobs that name none, by the start of their names (for example `{"ecg-": "cardio"}`). `lines` has to list this line, too. |
| `line_home` | `dict[str, str]` | Default home storage pool per line for `# outputs=` sync. |
| `home_alias` | `dict[str, str]` | Maps read-only shared pools to writable home pools for `# home=`. |
| `host_aliases`, `policy_twins` | `dict` | Optional Hub hostname -> display/policy name mapping and twin-host policy sharing. |
| `solver` | `dict` | Solver parameter overrides copied into `hub.json -> solver` (including `scoring`, `prime_hosts`, `host_baseline`, `cpu_control_hosts`). |
| `pin_soften` | `dict` | Pin-softening overrides copied into `hub.json -> pin_soften`. |
| `relay` | `dict` | Relay settings (`local_pools`, `home_alias`, `drive_write_max`). |
| `colab` | `dict` | Elastic Colab settings (`deny_inputs`, `extra_red_patterns`, `rclone`, `rclone_conf`, `rclone_remote`, `drive_exclude_restricted_lines`, `helpers`). |
| `gates` | `list[str]` | Custom submission gate module specs (for example `["my_pkg.gates:BudgetGate"]`). |
| `hub_extra` | `dict` | Additional keys merged directly into generated `hub.json` (for example `solver_shadow`, `privacy_hard_exclude`, `providers`). `"revive": {}` keeps the Hub from connecting silent nodes again on its own. |

---

## 2. Policy Profiles and Custom Gates

Submission governance is controlled by `policy_profile` (`x_sched/gates/profiles.py`):

| Profile | `perf_gate_mode` | `pin_gate_mode` | `script_path_guard` | `strict_outputs` | Behavior |
|---|---|---|---|---|---|
| `default` (alias `open`) | `off` | `off` | `false` | `false` | Permissive default: hard pins work without `pin_reason`, and `# kind=` / `# perf_receipt=` are optional (still stamped and honored when present). |
| `warn` | `warn` | `warn` | `false` | `false` | Logs/returns warnings on missing kinds, receipts, or pin reasons without rejecting submissions. Retired pin tokens (`data_local_only`) remain rejected. |
| `strict-lab` | `enforce` | `enforce` | `true` | `true` | Enforces all `perf_gate` rules (kind, packing, receipts at `>= 15 GPU-h`, static anti-pattern checks) and `pin_policy` reason enums, and rejects scripts that name test or private paths. |

`script_path_guard` rejects a submission whose script text names a path with a `test`, `tests`, `private`, `keys` or `.env*` segment (`test` names count only when the path looks like data), which keeps held-out test data from being read by accident. Outputs with such names stay on the node that wrote them, and jobs that name `test` paths do not go to Colab.

`strict_outputs` checks `# outputs=` more strictly. All files there have to be written by the job, so each job needs a directory of its own, and `# expect_files=` is the exact number of files.

`perf_gate` also looks for `cp -a` or `cp -r` from shared storage: `/storage/`, `/mnt/nas/`, and the directories in `extra_abs_roots`, a list in `cluster.json`.

`script_path_guard` and `strict_outputs` in `cluster.json -> defaults` override the profile. Run `x-sched up` after changing them. The environment variables below do not affect them.

Resolution precedence (highest to lowest):
1. Explicit CLI/API argument
2. Environment variables: `XK_PERF_GATE_MODE` / `XK_PIN_GATE_MODE` override `XK_POLICY_PROFILE`
3. `hub.json`: `perf_gate_mode` / `pin_gate_mode` override `policy_profile`
4. `cluster.json -> defaults`: `perf_gate_mode` / `pin_gate_mode` override `policy_profile`
5. Fallback: `default` (`off` / `off`)

### Registering Custom Submission Gates

Custom gates implement `name: str` and `check(specs: list[dict], ctx: dict) -> GateResult` (`x_sched/gates/registry.py`) and can be loaded via any of:
- `cluster.json` (`defaults.gates` or top-level `gates`): `["my_pkg.gates:BudgetGate"]`
- `hub.json`: `"gates": ["my_pkg.gates:BudgetGate"]`
- Environment variable: `XK_GATES="my_pkg.gates:BudgetGate,other_mod:check_fn"`
- Python package entry points under group `x_sched.gates`
- Programmatic call: `x_sched.gates.registry.register(MyGate())`

---

## 3. `hub.json`

| Key | Type | Default | Description |
|---|---|---|---|
| `listen` | `str \| list[str]` | `"127.0.0.1:18800"` | Bind address(es) for the Hub HTTP server. |
| `db` | `str` | `"xkernel.db"` | Path to SQLite WAL database. |
| `archive_dir` | `str` | `"<db_dir>/archive"` | Directory for daily JSONL archives of finished tasks/attempts. |
| `policy_path` | `str` | `None` | Path to live `policy.json`. |
| `keys` | `dict[str, str]` | required | Principal ID -> path to `0600` HMAC key file. |
| `admins` | `list[str]` | `["admin"]` | Principals authorized for admin mutations (`submit`, `cancel`, `retry`, `policy`, `family`, `stage`, `portable`). |
| `policy_profile` | `str` | `"default"` | Active submission profile (`"default"` \| `"warn"` \| `"strict-lab"`). |
| `perf_gate_mode`, `pin_gate_mode` | `str` | from profile | Independent overrides (`"off"` \| `"warn"` \| `"enforce"`). |
| `max_retries` | `int` | `0` | How often a job that does not say so itself is run again after a failure ([details](concepts.md#when-a-job-runs-again)). Set it in `hub_extra`. |
| `script_path_guard` | `bool` | `false` | Treat test, private and key paths as off limits (see Section 2). A missing key means off. |
| `strict_outputs` | `bool` | `false` | All files in `# outputs=` have to be written by the job (see Section 2). |
| `gates` | `list[str]` | `[]` | Custom submission gate module specs. |
| `pools_of_host`, `pools` | `dict` | `{}` | Host -> primary pool mapping and pool definitions (`ssh`, `work`, `data`). |
| `line_home`, `host_aliases`, `policy_twins` | `dict` | `{}` | Home storage pools, display/policy hostname aliases, and twin-host policy maps. |
| `control_host`, `colab_relay_pool` | `str` | `"hub"`, `"pool:hub"` | Control-plane host name and staging pool for cloud runs. |
| `pin_soften` | `dict` | `{}` | Smart pin softening: `{"enabled": true, "debug_max_24h": 2, "debug_max_est_s": 3600, "vram_min_gib": 22.0, "hw_fairness_group": true}`. |
| `solver` | `dict` | `{}` | Solver parameter overrides (see Section 4 below). |
| `solver_shadow` | `str` | `""` | Alternate scoring backend (`"cost"` or `"legacy"`) evaluated in shadow every round without affecting live dispatch; counters exposed at `GET /v1/metrics`. |
| `privacy_hard_exclude` | `list[str]` | `[]` | Immutable case-insensitive substrings that block scripts, paths, or artifact labels from Colab/Drive staging even when `no_privacy_rules` is enabled. |
| `colab` | `dict` | `{}` | Colab provider settings, including `red_patterns` (regex/substring patterns blocked in normal privacy mode). |
| `colab_deny_inputs` | `list[str]` | `[]` | Relative workspace paths denied from Colab upload bundles. |
| `restricted_compute_pools` | `list[str]` | auto | Explicit whitelist of internal compute pools used when registering `sealed` work artifacts (always excludes `pool:drive`). |
| `providers` | `dict` | `{}` | Named elastic provider configs (for example `{"runpod": {"type": "shell", "pool": "pool:runpod", "acquire_cmd": "...", "release_cmd": "...", "timeout_s": 420}}`). |
| `booking`, `virtual_slots` | `dict` / `list` | `{}` / `[]` | Per-host or per-slot elastic acquisition definitions (`acquire_cmd`, `release_cmd`, `quota_group`, `tier`, `vram`). |
| `slot_overrides` | `dict` | `{}` | Per-slot caps, e.g. `{"gpu-node-b/4": {"vram": 20, "resumable_only": true}}`. |
| `drive_write_max` | `int` | `2` | Maximum concurrent cloud-storage write leases managed by `DriveLeaseCoordinator`. |
| `round_s` | `float` | `2.0` | Hub main-loop solver interval in seconds. |

### 4. Solver Parameters (`hub.json -> solver`)

| Key | Default | Description |
|---|---|---|
| `scoring` | `"legacy"` | Active soft-scoring backend: `"legacy"` (multiplicative heuristic) or `"cost"` (unified seconds-based cost model; see [docs/cost-model.md](cost-model.md)). |
| `over_baseline_s` | `1800.0` | (`cost`) Penalty in seconds per card beyond shared-host baseline. |
| `open_card_s` | `300.0` | (`cost`) Seconds preference for proven-light jobs to pack onto occupied cards with headroom. |
| `empty_opp_weight` | `1.0` | (`cost`) Multiplier on wait seconds imposed on pending heavy jobs when taking a needed empty card. |
| `big_card_opp_s` | `1200.0` | (`cost`) Opportunity-cost penalty when a small job takes a `>= big_card_gib` card while smaller empty cards fit or oversized jobs wait. |
| `avoid_slot_s` | `86400.0` | (`cost`) Soft penalty steering re-queued tasks away from recent co-location OOM slots. |
| `prefer_mismatch_frac` | `0.25` | (`cost`) Fractional runtime penalty when placed outside `task.prefer` pools. |
| `shared_host_frac` | `0.30` | (`cost`) Fractional runtime penalty for non-prime shared hosts. |
| `pack`, `pack_sm` | `0.92`, `2.0` | Max booked VRAM fraction and summed SM load when co-locating jobs on a GPU. |
| `stack_heavy`, `heavy_sm`, `stack_util_max` | `true`, `0.35`, `0.80` | Heavy-job stacking gate thresholds. |
| `prime_hosts`, `host_baseline` | `()`, `{}` | Dedicated hosts preferred first and per-host baseline card counts. |
| `big_card_gib`, `h200_only_gib` | `100.0`, `78.0` | Large-VRAM card protection and oversized-job reservation thresholds. |
| `allow_stage` | `false` | Copy the declared outputs of a job to the node of a job that needs them. Otherwise that job runs where the outputs are. |
| `cpu_control_hosts`, `cpu_low_ram_gib` | `()`, `200.0` | Hosts shielded from pure-CPU bursts. |
| `foreign_util_penalty`, `foreign_vram_gib` | `3.0`, `5.0` | Penalties for cards occupied by external non-pool processes. |

---

## 5. `agent.json`

| Key | Type | Default | Description |
|---|---|---|---|
| `host`, `id` | `str` | required | Node identity matching Hub `keys`. |
| `hub` | `str` | required | Hub HTTP URL (typically `http://127.0.0.1:18800` via SSH reverse tunnel). |
| `key_file` | `str` | required | Path to node HMAC key file (`0600`). |
| `root`, `work` | `str` | required | Agent state directory and workspace. The workspace has a directory for each project that jobs bring along ([details](concepts.md#10-where-a-job-runs)). `~` is expanded on the node. |
| `code_sync` | `bool` | `false` | `true` if the workspace belongs to x-sched alone: the code of a job is always unpacked there and may replace any file. |
| `pool`, `shared_pools` | `str`, `list[str]` | required, `[]` | Primary local storage pool and directly readable shared pools. |
| `slot_mode` | `str` | `"owned"` | `"owned"`, `"shared"`, or `"reserve"`. |
| `gpu_source` | `str` | `"nvidia-smi:"` | Where the readings of the GPUs come from: `"nvidia-smi:"`, `""` on a node without GPUs, or `"statusfile:/path"` if another program writes them, at least every 3 minutes: `{"ts": 1767225600, "gpus": {"0": {"mem_used_mib": 1024, "util_pct": 35, "external_mib": 0}}}`. `external_mib` is what others than the jobs of x-sched use. |
| `telemetry_statusfile` | `str` | `""` | Optional read-only GPU telemetry JSON (reports util/VRAM without altering `acquirable` state). |
| `cpu`, `ram_gib` | `int`, `float` | auto | Declared host CPU cores and RAM capacity. |
| `mem_floor_gib` | `float` | auto | Available host RAM floor below which `memory_protect()` intervenes (sacrificing CPU jobs before GPU jobs). |
| `disk_path`, `disk_min_gb` | `str`, `float` | `""`, `0` | The node starts no jobs while this disk has less free space (GiB). `x-sched up` enters the workspace and `disk_floor_gib` of `cluster.json`, which is `1` by default. |
| `extra_disk_floors` | `dict[str, float]` | `{}` | The same for other disks, e.g. `{"/home": 30}`. Set by `disk_floors_gib` in `cluster.json`. |
| `io_probe` | `dict`, `list[str]` or `false` | on for network storage | If the workspace or `XP_DATA` is on NFS, Lustre or the like, the node reads 4 MiB and 16 small files there every 30 seconds. For this it keeps `.xk_io_probe.<node>.bin` and `.xk_io_meta.<node>/` in that directory. It starts no new jobs while the storage is slow: twice in a row less than 12 MB/s (`min_mb_s`), or more than 800 ms for the small files (`meta_max_ms`). Once is enough if it hardly works: less than 2 MB/s, 2 seconds for the small files, an error, or no answer within 6 seconds (`timeout_s`). Nodes with the same `shared_pools` wait too. A list, or `paths` in the table, names other directories, and `false` turns this off. In `cluster.json`, put it into `agent_extra` of the node. |
| `protected_processes` | `list[str]` | `[]` | Parts of the command lines of processes to leave out when the node reports orphaned or hanging ones, such as daemons and long-running servers. Of a hanging process only the name counts, like `python3`, because Linux can let whoever reads its command line hang, too. x-sched never stops a process that is not a job. In `cluster.json`, put it into `agent_extra` of the node. |
| `auto_update` | `bool` | `true` | Automatically fetch updated `agent.py` from Hub when `agent_sha` changes and `os.execv` without killing running jobs. |
| `master_addr`, `master_port` | `str`, `int` | `"127.0.0.1"`, ephemeral | Optional DDP `MASTER_ADDR` / `MASTER_PORT` overrides for multi-GPU gang launches. |
| `gpus` | `dict[str, dict]` | `{}` | GPU inventory (`{"0": {"total_gib": 80, "limit_gib": 78, "tier": "80g"}}`); rendered from the node's `gpus` in `cluster.json`. Without it the agent offers no GPU slots. |
| `env` | `dict[str, str]` | `{}` | Extra environment variables for every job launched by this agent. |
| `cpu_phys` | `int` | detected | Override the detected physical core count (containers, emulated hosts). |
| `cpu_overload_mult` | `float` | `1.35` | Stop accepting new CPU work while 1-minute load exceeds this multiple of physical cores (`0` disables). |
| `host_override` | `dict` | `{}` | Report a configured host size to the panel (`{"nproc": 128, "mem_total_gb": 1024}`) while keeping real usage; used by the live demo lab. |
| `keep_no_bytecode` | `bool` | `false` | Preserve `PYTHONDONTWRITEBYTECODE`; by default the agent routes `.pyc` caches to a private local tmp dir (`0700`) to avoid slow shared-FS imports. |

---

## 6. `policy.json`

Live mutable policy stored at `hub.json -> policy_path` (edited atomically via `xctl` or the web panel):

| Key | Description |
|---|---|
| `revision` | Monotonic policy revision incremented on every mutation. |
| `gpu_access` | Per-host, per-GPU access state (`use`, `lent`, `off`), optional `note`, `since`, `by`. `on` means `use`. |
| `line_weights` | Per-line fair-share weights (`{"vision": 1.0, "llm": 2.0}`). |
| `machines` | Per-host settings (`label`, `mode`: `gentle` \| `balanced` \| `greedy`, `base_cards`, `max_cards`, `limits_meta`, `own_whole`). In these modes, 4, 2 or 1 GiB of each GPU stay free: by default, a 24 GB card offers 22 GiB. The Rules page of the dashboard can set another margin. |
| `colab` | Live Colab controls (`enabled`, `auto`, `auto_lines`, `burn_mode`, `min_gain_s`, `max_upload_mib`, `require_local_smoke`, `red_patterns`, `tranches`, `exhaust_lead_days`). |
| `privacy_hard_exclude` | Additional immutable substrings blocking Colab/Drive staging. |

---

## 7. `dashboard.config.json` (Dashboard)

`x-sched render` and `x-sched up` write this file from `cluster.json` and pass it to the dashboard. `x-sched panel --dash-config FILE` reads another one. Every key is optional.

| Key | Description |
|---|---|
| `order` | The machines in the order in which the dashboard shows them. Others that the Hub knows come after them. |
| `machines` | For each machine: `name` (what the dashboard calls it), `subtitle` (its hardware, for the Rules page) and `own_whole` (`true` if nobody else uses it). |
| `roles` | `{"local": "workstation"}`: the machine on which the Hub runs. |
| `lines` | The project lines: `id`, `name`, a color for each theme (`dark`, `light`) and `prefixes`, with which the names of their jobs begin. A line that is not here gets a color of its own. |
