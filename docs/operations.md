# Operations & Single-Source-of-Truth Deployment

## Recommended Production Layout

Keep **code** and **private cluster state** completely separate:

- **Code repository (Git)**: `~/x-sched` (cloned from this repo; clean working tree, tagged releases).
- **Private configuration & state (never committed)**: `~/.xkernel/` (`hub.json`, `policy.json`, `keys/`, `hub.db`, `archive/`, `dashboard.json`).

## Zero-Downtime Deployment

Use the generic deployment helper with environment variables pointing to your Hub host:

```bash
CS_TARGET_HOST=my-hub-host \
CS_TARGET_DIR=~/x-sched \
CS_HUB_CONFIG=~/.xkernel/hub.json \
bash scripts/deploy_prod.sh
```

What happens during deployment:
1. Pulls the target branch/tag on the Hub host (`git pull --ff-only`).
2. Runs the full remote unit test suite **before** touching the running Hub.
3. Restarts the Hub process cleanly while all node agents keep running jobs untouched.
4. Connected agents detect the new `agent_sha` on their next heartbeat and self-update cleanly via `os.execv` with **zero interruption to active GPU/CPU jobs**.

## Day-2 Operational Commands

```bash
# Cluster status & per-task placement diagnostics
xctl status
xctl why <task>
xctl eta

# Generate a perf_gate receipt draft directly from real host measurements
xctl receipt <probe-task> --out perf_receipt.txt

# Run the 4-minute GPU waste guard (dry-run or cron every 5 minutes)
x-sched guard tick --dry-run
x-sched guard tick

# Resume a family auto-held by the waste guard after fixing code
xctl family resume <family>

# Weekly compute efficiency audit
x-sched audit
```

## Alert & Audit Hooks

Gates, the hub and the Colab driver report through `x_sched.kernel.hooks`:

- `notify(kind, text, **meta)` — operator alerts (perf-gate rejections/exemptions, idle GPUs, failing families). Common `meta`: `line`, `digest` (low urgency), `dedup`, `cooldown_min`.
- `audit_log(actor, text, **meta)` — append-only operations log (who changed what and why).

By default both log through Python `logging` (`x_sched.hooks`) and append JSON lines to `notify.jsonl` / `audit.jsonl` in the hub's directory (production hubs, i.e. with `policy_path`) or in `$XK_STATE_DIR` (exported by `x-sched up` / `env.sh`). Nothing is written when no state directory is configured. To deliver alerts elsewhere (chat, e-mail, an existing ops log), either call `hooks.register(notify=..., audit_log=...)` from your own launcher, or set `XK_HOOKS_MODULE=<importable module>` exposing `notify()` and/or `audit_log()`.

## Rollback

Because every release is tagged in Git and `~/.xkernel/hub.db` is backward-compatible:

```bash
CS_TARGET_HOST=my-hub-host CS_TARGET_DIR=~/x-sched CS_BRANCH=v2.0.0 bash scripts/deploy_prod.sh
```
