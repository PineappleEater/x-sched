# Operations, Rollout, and Troubleshooting

## Production Layout

Keep **code** and **private cluster state** separate:

- **Code repository (Git)**: `~/x-sched` (clean working tree, tagged releases).
- **Private configuration and state (outside Git)**: `~/.xkernel/` (`cluster.json`, `hub.json`, `agent-*.json`, `policy.json`, `keys/`, `hub.db`, `archive/`, `dashboard.config.json`, `env.sh`).

### Starting and Stopping a Cluster

```bash
# Compile cluster.json and bring up Hub (:18800), Panel (:8791), SSH tunnels, and Agents
x-sched up ~/.xkernel/cluster.json

# `up` prints the dashboard link with a sign-in token. Open it once per browser, or run `up` again to print it again.
# Hub on a server? Forward the port first: ssh -L 8791:127.0.0.1:8791 <hub-host>

# Preview compilation without starting processes
x-sched up ~/.xkernel/cluster.json --dry-run

# Check or refresh SSH reverse tunnels
x-sched tunnel ~/.xkernel/cluster.json --check
x-sched tunnel ~/.xkernel/cluster.json

# Stop local Panel, Agents, SSH tunnels, and Hub (keeps running remote jobs alive)
x-sched down ~/.xkernel/cluster.json
```

### SSH Connections to the Nodes

x-sched uses your `~/.ssh/config`. `ssh HOST true` has to work without a password.

x-sched opens connections of its own, also if your terminals share one (`ControlMaster`). The exception is a server that asks for more than a key, such as a one-time code. Set `ControlMaster auto`, `ControlPath ~/.ssh/%C`, `ControlPersist yes` and `ServerAliveInterval 30` for this server and log in once. x-sched then uses that connection for as long as it is open. If you reach a node through another server (`ProxyJump`) and share connections to that server, set `ControlPersist` for it, too. Otherwise your terminals there may use x-sched's connection and end with it.

Ports that your configuration forwards for a node (`LocalForward`, for example for a notebook) are also open while x-sched is connected to it. A terminal that forwards them too warns that they are in use. If you do not want that, give x-sched a `Host` entry of its own.

### Updating x-sched

```bash
pip install -U x-sched
x-sched up
```

`up` restarts the Hub, the dashboard and the agent on this machine if they belong to another version. The agents on the other nodes then update themselves as soon as no array job is running there. Jobs keep running. Only the items of an array that are in progress on this machine start again.

In a Git checkout, run `git pull --ff-only`, then `x-sched down` and `x-sched up`. Between two releases the version number stays the same, so `up` alone cannot tell that the code is newer.

### Going Back to an Older Version

Older versions can read the job database `~/.xkernel/hub.db` too: install the version that you want and run `x-sched up`.

Agents newer than 3.4.1 ignore a Hub that does not sign its replies, and `x-sched up` of an older version does not replace a running agent. To go back to 3.4.1 or older with pip, stop the agents first. Running jobs continue.

```bash
x-sched down                                                       # with the newer version
ssh gpu01 'kill $(cat ~/.xkernel/pids/agent-gpu01.pid)'            # once for every remote node
pip install x-sched==3.4.1
x-sched up
```

---

## Monitoring and Day-2 Commands

```bash
# Hub liveness probe (loopback only, no auth headers needed; returns 200 or 503)
curl -sf http://127.0.0.1:18800/v1/health | python3 -m json.tool

# Cluster status, placement diagnostics, and queue ETAs
xctl status
x-sched why <task>
x-sched why <task> --unpin
xctl eta

# Inspect family circuit-breaker holds and resume after fixing code
xctl family list
xctl family resume <family>

# Generate a perf_gate receipt draft directly from live host telemetry
xctl receipt <probe-task> --out perf_receipt.txt

# Optional manual inspection. Standard up starts one guard per cluster.
x-sched guard tick --dry-run
x-sched guard tick

# Rebuild empirical runtime/VRAM statistics and run the weekly efficiency audit
x-sched stats build && x-sched stats node
x-sched audit                         # writes its report to ~/.xkernel/efficiency
```

### The Waste Monitor

`x-sched up` starts one local monitor per cluster. It reads the Hub once a minute. To opt out, use `x-sched up --no-guard`, `XK_AUTO_GUARD=0` or `defaults.auto_guard=false`. Stop it with `x-sched down`. A manual tick shares its writer lock. Retire any previous site-specific guard schedule or disable the built-in guard. Check `logs/guard.log` in your cluster state directory. Active jobs continue during a family hold. Startup, missing samples and unassignable activity delay or suppress automatic decisions.

### Alert and Audit Hooks

x-sched writes alerts, for example that a GPU is idle or that a job family keeps failing, to `notify.jsonl` in the state directory (`~/.xkernel`), and an operations log, who changed what and why, to `audit.jsonl`. The dashboard shows the alerts of the last 24 hours.

To do something else with them, write a file `~/.xkernel/hooks.py` with any of these functions:

```python
def notify(kind, text, **meta):                     # send the alert to a chat or by e-mail as well
    ...

def audit_log(actor, text, **meta):                 # write the entry to another log instead of audit.jsonl
    ...

def issuer(found, *, said, env, card, line):        # correct who submits a job, and return what is different
    return {"issuer_label": "..."}
```

`meta` has what is known about it, such as `line`, `where` (the node or the part of x-sched), `job`, and `digest=True` if it is not urgent. `found` has the three headers about [who submits a job](job-headers.md#2-classification-priority-and-preemption), `said` is what the user wrote, and `env` has the environment variables.

The Hub, the waste monitor, the MCP server and the commands use this file, each on its own computer, and a change takes effect at once. A mistake in it is logged and stops nothing. `$XK_HOOKS_MODULE` names an installed module to use instead. Programs that import x-sched can call `x_sched.kernel.hooks.register(notify=..., audit_log=..., issuer=...)`.

---

## Sweeps

`x-sched run --sweep "configs/*.yaml" -- python train.py` appends `--config PATH` for each file. Place `{config}` explicitly to use another argument format. The jobs run in the current directory, on nodes that have it. Names include a path digest. A nonzero exit may mean partial admission. Inspect the per-job results with `--json` before submitting more work. Plain CPU jobs request one core by default. Use `--cpu` for larger reservations.

## Plans

`xctl plan jobs.json` submits the jobs of a file, for example those that wait for each other. `xctl plan validate jobs.json` only checks them.

```json
{
  "line": "vision",
  "defaults": {"gpu_gib": 10, "est_h": 2},
  "jobs": [
    {"name": "prepare", "cmd": "python prepare.py", "gpu_gib": 0, "cpu": 8},
    {"name_tpl": "train-f{fold}", "expand_folds": [0, 1, 2], "script": "train.sh", "after": "prepare"},
    {"name": "report", "cmd": "python report.py", "gpu_gib": 0, "after": ["train-f0", "train-f1", "train-f2"]}
  ]
}
```

A job has a `cmd` or a `script`, whose path starts at the file, and all that a script can say in its [headers](job-headers.md). `defaults` is for all of them, a job can say something else, and both count more than the headers of the script. `name_tpl` and `expand_folds` give one job for each number. At the top of the file, `line`, `card` and the [directives for the performance gate](job-headers.md#6-performance-gate-directives-strict-lab--warn) apply to jobs that do not name their own, and `"retry": {"max_attempts": 3}` runs a job that fails up to three times.

## Cooperative checkpoints

Set the guaranteed GPU count and the external-pressure threshold per host in Rules. On a four-card machine with two guaranteed cards, the other two are eligible when total memory use crosses your threshold and external process memory is positively attributed. The threshold is a fraction (0.8 for 80%). The monitor asks the newest eligible task for a checkpoint. Each task must explicitly opt in. The agent never kills a task to force a checkpoint.

Use a unique regular file below `XP_WORK` and a single-GPU job. At a safe step boundary, save every component needed for an exact restart, including the optimizer, RNG and sampler. The illustration uses a counter only.

```bash
#!/usr/bin/env bash
# gpu_gib=4
# resumable=1
# checkpoint_files=counter-a.json
# elastic_yield=1
set -eu
cd "$XP_WORK"
exec python3 - <<'PY'
import json, os, time
from pathlib import Path

checkpoint = Path("counter-a.json")
resume = os.environ["XK_RESUME_FROM"]
step = json.loads(Path(resume).read_text()) if resume else 0
while step < 120:
    time.sleep(1)  # replace with one training step
    step += 1
    if Path(os.environ["XK_YIELD_FILE"]).exists():
        tmp = checkpoint.with_suffix(".tmp")
        tmp.write_text(json.dumps(step))
        os.replace(tmp, checkpoint)
        raise SystemExit(85)
print(step)
PY
```

Submit the file with `x-sched run --name counter-a -- counter.sh`. Use an upgraded Hub and agent. The worker confirms a new, nonempty replacement tied to this attempt before automatic requeue. Recovery stays on the original host, checks the saved file identity and avoids the pressured card while external use persists. The application validates checkpoint contents. A missing or changed checkpoint causes a failure that requires inspection. Arrays, wrapped execution and multi-GPU jobs do not participate.

---

## Shadow-Mode Rollout Guide: Switching `legacy` -> `cost`

`scoring='legacy'` is the default soft scorer, so that an upgrade does not change where jobs run. Follow these steps to evaluate and switch a live cluster to the unified seconds-based cost model (`scoring='cost'`, documented in [docs/cost-model.md](cost-model.md)):

### Step 1: Offline Replay in the Simulator

Replay a recorded cluster trace (or a synthetic workload) side by side:

```bash
x-sched sim --trace /path/to/trace.jsonl.gz --until 48 \
  --params '{"scoring":"legacy"}' \
  --compare '{"scoring":"cost"}' \
  --md cost-compare.md
```

Check p95 queue wait, idle card-hours while waiting, mean co-location slowdown, and preemption count.

### Step 2: Enable Hub Shadow Mode

Add `"solver_shadow": "cost"` in `hub.json` (or under `cluster.json -> hub_extra` and run `x-sched render`):

```json
{
  "solver": {
    "scoring": "legacy"
  },
  "solver_shadow": "cost"
}
```

Restart the Hub. Live dispatch remains 100% controlled by `'legacy'`, while `'cost'` runs inside an isolated `try/except` block on every round without mutating `solver.LAST_STARVE` or live state.

### Step 3: Monitor Shadow Metrics

Inspect `GET /v1/metrics` over 24–72 hours of normal lab traffic (using an admin/panel HMAC key or `xctl` client):

```bash
python3 -c "from x_sched.client.hub_api import get; import json; print(json.dumps(get('/v1/metrics')['solver_shadow'], indent=2))"
```

Verify:
- `error_rounds == 0`
- `shadow_ms_avg` is within the same range as `active_ms_avg` (well below `round_s`)
- Inspect `recent_diffs` (up to 50 recent rounds where `legacy` and `cost` chose different `(task, slot, slots)` placements) and confirm the `'cost'` placements match lab expectations (for example fewer unnecessary preemptions or better empty-card preservation for heavy training).

### Step 4: Cut Over and Reverse-Shadow (Optional)

Switch `solver.scoring` to `"cost"` and either clear `solver_shadow` (`""`) or set `"solver_shadow": "legacy"` temporarily if you want to keep auditing diffs against the previous scorer:

```json
{
  "solver": {
    "scoring": "cost"
  },
  "solver_shadow": ""
}
```

Reverting is a single config change back to `"scoring": "legacy"` and Hub restart; no database migration is involved.

---

## Troubleshooting

| Symptom | Diagnosis | Resolution |
|---|---|---|
| Task stays `pending` despite idle GPUs | Run `x-sched why <task>` and `x-sched why <task> --unpin`. | Inspect the exact failing filter from `HOST_FILTERS` / `SLOT_FILTERS` (pool pin, missing artifact replica, `stack_gate` headroom, `resumable_only`, or `family_breaker` hold). |
| `The Hub at ... rejected the key`, or `401 authentication failed` in an agent's log | The Hub still uses an older key, another program or another person's Hub has the port, or the clocks of two machines differ by more than 5 minutes. | Run `x-sched up`. For a Hub on another machine, check `XK_HUB`, `XK_KEY_FILE` and the clocks. |
| `The program at ... did not sign its answer` | A Hub from an older x-sched is still running, or another program has the port. Nothing was submitted. | Run `x-sched up`. |
| A remote node is stale in the dashboard, or `x-sched why` says that it has not reported | Its SSH tunnel broke, for example because your laptop slept or changed networks, or the server was restarted. A broken tunnel does not stop the jobs there. | Usually nothing: the Hub connects the node again, for the first time 75 seconds after its last report and then with pauses of up to 5 minutes. It takes another port if the server still holds the old one. `x-sched status` says what went wrong. After three refused logins the Hub stops trying, because many servers lock out an address that goes on. A login that ends without a reason counts too, as with `ssh -q` to a jump host in your SSH configuration. When `ssh HOST` works again, run `x-sched up`, which also tries at once in all other cases. Logs are in `~/.xkernel/logs/` on both machines; `reconnect.log` lists the attempts. |
| Task rejected with `PIN_REASON_REQUIRED` or `perf_gate` error | Cluster is using `policy_profile: "strict-lab"`. | Either supply the required `# pin_reason=` / `# kind=` / `# perf_receipt=`, in the script or with `x-sched run --header kind=eval`, or switch `defaults.policy_profile` to `"default"` or `"warn"` in `cluster.json` and re-render. |
| Job stays `pending` and `x-sched why` says that its family is on hold | Similar jobs failed several times in the same way ([details](concepts.md#3-job-families-family)). | Fix the cause, then run `x-sched ctl family resume <family>`. |
| Job fails with `has no directory ...`, `... has no train.py`, `... has a different train.py` or `... is only a copy that an earlier job with --code brought` | No node has the project you submitted from. `x-sched run` does not copy files unless you ask for it. `different` appears only for the top of a workspace, where every node may have another project. | Copy the project to a node, then `x-sched ctl retry <job>`. Or repeat the command with `x-sched run --code .` to send the project with the job ([details](concepts.md#10-where-a-job-runs)). |
| `... differs from your copy at submission` in a job's log or in `x-sched why` | The node has another version of the project. | Update the copy on the node, or send yours with `x-sched run --code .` |
| Job fails with `code snapshot would replace ...` | The copy of the project in the node's workspace has a file that x-sched did not write, or that has been edited there since. | Move the file away, then `x-sched ctl retry <job>`. If jobs write that file, do not send it: let Git ignore it, name what to send in `--code` instead of the whole project, or add it to `code_exclude` in `cluster.json`. Set `code_sync: true` if nobody edits files in that workspace. |
| Job stays `pending` with `needs_files missing on pool:<node>: <path>` | The job is limited to that node, and the node does not have the file. | Put the file at this path. x-sched looks for it every minute. |
| Job stays `pending` with `its agent is from an older x-sched and could overwrite your files` | The node's agent is 3.4.1 or older. It updates itself when no array job is running on the node. | Wait, or run `x-sched up` to install the current agent on every node. Array items in progress there start again. |
| Task rejected with `touches excluded segment` | `script_path_guard` is on (default under `strict-lab`). | Point the script at a non-test path, or set `defaults.script_path_guard` to `false` in `cluster.json`, then run `x-sched up`. |
| A job ends as `outputs_missing` although its exit code is 0 | It wrote no new file to one of its `# outputs=`, fewer files than `# expect_files=`, or another version of a file is already at `# home=`. `x-sched why <job>` says which. | Fix the path or the script, then run `x-sched ctl retry <job>`. If only the copy failed, move the old file away and run `x-sched ctl portable sync <job>`, which does not run the job again. |
| `x-sched why` says that a node is `paused` because of its disk | The disk has less free space than `disk_floor_gib` (or `disk_floors_gib`) in the node's settings. | Free some space, or change the limit in `cluster.json` and run `x-sched up`. |
| `x-sched why` says that a node is `paused` because shared storage is too slow | NFS, or whatever its workspace or data is on, is very slow at the moment or does not answer. The nodes with the same `shared_pools` wait too. | None: jobs start again once the storage has been fast twice in a row. `io_probe` in the [settings of the node](configuration.md#5-agentjson) changes the limits or turns this off. |
| WSL2 agent hangs inside `bwrap` | WSL2 kernel network-namespace deadlock with `bwrap --unshare-net`. | Run `x-sched up`. The current agent probes `bwrap --share-net` and puts a guard on the `PATH`. |
| A daemon of yours is among the old processes of a machine (in the dashboard, click the name of the machine, then Resources) | It is not a job, and has used the CPU for more than a day. x-sched only reports it, and never stops it. | To leave it out, add a part of its command line, or the name of a process that hangs, to `"agent_extra": {"protected_processes": []}` in the settings of the node, and run `x-sched up`. |
| Hub refuses to start (`hub_already_running`) | Another Hub holds `hub.lock` (`flock`). | Check `curl http://127.0.0.1:18800/v1/health` or `ps` before removing stale wrappers. |
