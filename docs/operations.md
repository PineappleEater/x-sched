# Operations, Rollout, and Troubleshooting

## 1. Production Layout

Keep **code** and **private cluster state** separate:

- **Code repository (Git)**: `~/x-sched` (clean working tree, tagged releases).
- **Private configuration and state (outside Git)**: `~/.xkernel/` (`cluster.json`, `hub.json`, `agent-*.json`, `policy.json`, `keys/`, `hub.db`, `archive/`, `dashboard.config.json`, `env.sh`).

### Starting and Stopping a Cluster

```bash
# Compile cluster.json and bring up Hub (:18800), Panel (:8791), SSH tunnels, and Agents
x-sched up ~/.xkernel/cluster.json

# Preview compilation without starting processes
x-sched up ~/.xkernel/cluster.json --dry-run

# Check or refresh SSH reverse tunnels
x-sched tunnel ~/.xkernel/cluster.json --check
x-sched tunnel ~/.xkernel/cluster.json

# Stop local Panel, Agents, SSH tunnels, and Hub (keeps running remote jobs alive)
x-sched down ~/.xkernel/cluster.json
```

### Zero-Downtime Code Updates

```bash
CS_TARGET_HOST=my-hub-host \
CS_TARGET_DIR=~/x-sched \
CS_HUB_CONFIG=~/.xkernel/hub.json \
bash scripts/deploy_prod.sh
```

Deployment steps:
1. Pulls the target branch/tag on the Hub host (`git pull --ff-only`).
2. Runs the unit test suite before touching the running Hub.
3. Restarts the Hub process while remote node agents keep active jobs running untouched.
4. Connected agents observe the new `agent_sha` on their next `/v1/poll` heartbeat, verify SHA-256, and self-update via `os.execv` without interrupting running jobs.

### Rollback

Because `~/.xkernel/hub.db` is backward-compatible across point releases (and v3 transparently migrates legacy `Task.hdr` rows into `Task.status` on load), rolling back to a tagged release is:

```bash
CS_TARGET_HOST=my-hub-host CS_TARGET_DIR=~/x-sched CS_BRANCH=v2.2.0 bash scripts/deploy_prod.sh
```

---

## 2. Monitoring and Day-2 Commands

```bash
# Hub liveness probe (loopback only, no auth headers needed; returns 200 or 503)
curl -sf http://127.0.0.1:18800/v1/health | python3 -m json.tool

# Cluster status, placement diagnostics, and queue ETAs
xctl status
xctl why <task>
xctl why <task> --unpin
xctl eta

# Inspect family circuit-breaker holds and resume after fixing code
xctl family list
xctl family resume <family>

# Generate a perf_gate receipt draft directly from live host telemetry
xctl receipt <probe-task> --out perf_receipt.txt

# Run the 4-minute GPU waste guard (dry-run or scheduled every 5 minutes)
x-sched guard tick --dry-run
x-sched guard tick

# Rebuild empirical runtime/VRAM statistics and run the weekly efficiency audit
x-sched stats build && x-sched stats node
x-sched audit
```

### Alert and Audit Hooks

Gates, the Hub, and the Colab provider report through `x_sched.kernel.hooks`:

- `notify(kind, text, **meta)`: operator alerts (perf-gate rejections/exemptions, idle GPUs, failing families, shadow diffs).
- `audit_log(actor, text, **meta)`: append-only operations log recording who changed what and why.

By default both log via Python `logging` (`x_sched.hooks`) and append JSONL records to `notify.jsonl` and `audit.jsonl` in the Hub directory or `$XK_STATE_DIR`. To route alerts to Slack, Feishu, e-mail, or an external ops log, either call `hooks.register(notify=..., audit_log=...)` in a custom launcher or set `XK_HOOKS_MODULE=<importable.module>`.

---

## 3. Shadow-Mode Rollout Guide: Switching `legacy` -> `cost`

`x-sched` v3 keeps `scoring='legacy'` as the default soft scorer so upgrades are behavior-preserving. Follow these steps to evaluate and switch a live cluster to the unified seconds-based cost model (`scoring='cost'`, documented in [docs/cost-model.md](cost-model.md)):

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
python3 -c "from x_sched.kernel.xctl import get; import json; print(json.dumps(get('/v1/metrics')['solver_shadow'], indent=2))"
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

## 4. Troubleshooting

| Symptom | Diagnosis | Resolution |
|---|---|---|
| Task stays `pending` despite idle GPUs | Run `xctl why <task>` and `xctl why <task> --unpin`. | Inspect the exact failing filter from `HOST_FILTERS` / `SLOT_FILTERS` (pool pin, missing artifact replica, `stack_gate` headroom, `resumable_only`, or `family_breaker` hold). |
| `401 authentication failed` from `xctl` or agent | Clock skew `> 300 s`, wrong `XK_KEY_FILE`, or principal ID mismatch. | Sync NTP clocks, run `source ~/.xkernel/env.sh`, and verify `keys/<id>.key` matches `hub.json -> keys`. |
| Remote host shows stale in dashboard | SSH reverse tunnel dropped or remote `agent.py` exited. | Run `x-sched tunnel ~/.xkernel/cluster.json` and check `~/.xkernel/logs/` on the Hub and agent host. |
| Task rejected with `PIN_REASON_REQUIRED` or `perf_gate` error | Cluster is using `policy_profile: "strict-lab"`. | Either supply the required `# pin_reason=` / `# kind=` / `# perf_receipt=`, or switch `defaults.policy_profile` to `"default"` or `"warn"` in `cluster.json` and re-render. |
| Task enters `outputs_missing` after `rc=0` | One or more paths in `# outputs=` were not written under `$XP_WORK` or failed `expect_files`. | Fix the output path or script, then run `xctl retry <task>` (or `# outputs=none` if the job produces no files). |
| WSL2 agent hangs inside `bwrap` | WSL2 kernel network-namespace deadlock with `bwrap --unshare-net`. | Ensure the node is running v3 `agent.py` (which probes `bwrap --share-net` and injects a PATH guard automatically). |
| Agent kills a non-job daemon during orphan scan | A long-running CPU process matched orphan heuristics. | Add the process command pattern to `agent.json -> protected_processes`. |
| Hub refuses to start (`hub_already_running`) | Another Hub holds `hub.lock` (`flock`). | Check `curl http://127.0.0.1:18800/v1/health` or `ps` before removing stale wrappers. |

---

## 5. Frequently Asked Questions

### How does `x-sched` differ from Slurm?

Slurm is designed for dedicated HPC clusters administered with root privileges (`munge`, `slurmctld`, `slurmd`) and excels at large multi-node MPI/NCCL jobs. `x-sched` requires zero root access and zero third-party packages, connects heterogeneous machines over standard SSH user accounts, tracks external non-pool users on shared lab servers, and provides live GPU lending (`use` / `lent` / `off`) without draining whole nodes. If you run multi-node distributed training across a dedicated HPC cluster with root access, use Slurm.

### How does `x-sched` differ from SkyPilot and dstack?

SkyPilot and dstack focus on provisioning and managing cloud GPU VMs across AWS, GCP, Azure, Lambda, and RunPod (including spot recovery and multi-node cloud jobs). `x-sched` focuses on turning hardware a lab already has — personal workstations, shared multi-GPU servers with colleagues, plus optional elastic cloud overflow via `Provider` hooks — into a single measurement-calibrated queue with co-location learning, host OOM protection, and waste detection. If your workload is primarily cloud-VM provisioning or multi-cloud spot orchestration, use SkyPilot or dstack.

### How does `x-sched` differ from Ray?

Ray is a distributed Python execution framework (actors, Ray Train, Ray Data, Ray Serve) suited to fine-grained distributed training, RL rollouts, and model serving inside a unified Ray cluster. `x-sched` is a lightweight batch job pool that launches arbitrary shell/Python/PyTorch scripts across loosely coupled SSH machines with different filesystems and shared colleagues. You can run a single-host Ray or `torchrun` job inside an `x-sched` `--gpus N` allocation, while multi-node Ray clusters are managed by Ray itself.

### Can I run multi-node distributed training with `x-sched`?

Not directly. `x-sched` v3 supports **single-host multi-GPU gang scheduling** (`--gpus N`, e.g., 2, 4, or 8 GPUs on one server with `CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `MASTER_ADDR`, and `MASTER_PORT`), which covers the vast majority of small-lab workloads. Multi-node distributed training across separate hosts is intentionally out of scope.

### Do I have to use `perf_gate` receipts and `pin_reason` enums?

No. In v3, the default `policy_profile` is `"default"` (`perf_gate_mode="off"`, `pin_gate_mode="off"`). Jobs submit immediately without `# kind=`, `# perf_receipt=`, or `# pin_reason=`. Those checks are strictly opt-in via `--policy-profile warn` or `--policy-profile strict-lab`.
