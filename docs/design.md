# Design

Compute Scheduler is a small trusted-user compute pool for heterogeneous laboratory machines.
Python 3.10+, standard-library runtime, JSON policy, and a build-free browser UI.
It is not a security boundary for untrusted job authors.

## Configuration and trust

`policy.json` is the sole scheduling source. Schema version 1 contains `machines`,
`modes`, `gates`, and deployer-owned `hard_limits`. Machines declare adapter, SSH
alias (never credentials), work directory, data-label paths, GPU capacities and
priorities, mode, CPU bounds, memory floor, shared base/excess cards and priority.
The three modes are `conservative`, `normal`, `aggressive`; their parameters live
in configuration, not prose. Hard limits restrict machine/GPU sets, card count,
CPU, per-card memory and excess-card resumability. Runtime edits only change mode
and GPU priority. Policy CLI cannot change deployer-owned fields; redeployment is
an explicit filesystem operation. Policy revisions use compare-and-swap, a lock,
atomic fsync/rename, retained history, an audit log, diff and reversible rollback.

## Modules and CLI

* `compute_scheduler.policy`: validation, effective limits, transactions.
* `compute_scheduler.pool`: durable central queue, dependency graph, resource admission,
  evidence gates, backlog, retry cascade, router and independent job supervisors.
* `compute_scheduler.adapters`: telemetry protocol (`collect(machine) -> snapshot`), local,
  SSH NVIDIA/proc, cgroup limits, shared keeper decisions, read-only Colab.
* `compute_scheduler.monitor`: SQLite history, synthetic demo, HTTP and single-file UI.
* `compute_scheduler.agent`: distributable skill and AGENTS fragment.

`compute-scheduler --policy FILE --state DIR pool submit|status|show|cancel|retry|set-cpu|backlog|router|node`
uses one central state owner. Router supervises local jobs and SSH workers; remote
hosts need the same package installed. Policies and queue records stay at the
controller; node guard independently validates the policy and fresh telemetry.
Scripts receive `XP_WORK`, `XP_PY`, `XP_DATA_*`, `XP_CPU`,
`XP_GPU_FRACTION`, `CUDA_VISIBLE_DEVICES`, and `JOB_PROGRESS`.
No credentials are copied and no daemon is installed automatically.

Submission snapshots scripts and validates data tags, dependencies, evidence and
static limits. Placement rechecks policy, fresh telemetry, exact GPU eligibility,
shared-card resumability, CPU/process counts and physical headroom. GPU usage is
attributed as `max(reservation, observed)` rather than subtracted twice. Known
peaks reduce accounting within requested limits. CPU admission uses sampled active
CPU and tagged process time, affinity/cgroup quotas, recent launches and hard caps.
Legacy adapter snapshots retain conservative load-based admission. Failed dependencies remain held until explicit
retry; cancellation does not trigger automatic retry. Running inputs never change.
Shared keeper computes base/excess permissions and yields only owned resumable
excess jobs when external memory reaches `yield_mem_frac`; base cards are retained.

## HTTP API

Monitor binds loopback. `GET /api/snapshot`, `/api/history`, `/api/policy` and
`/api/token` return JSON; `POST /api/policy/apply` and `/api/policy/rollback`
require a single-use session token and same-origin Host/Origin validation. Request
size is bounded. Writes cannot alter hard limits. Demo writes affect only an
in-memory synthetic policy, never a deployment. UI exposes Overview / Timeline /
Rules, English and Chinese, themes, mode/priority edits, diff and rollback.
History records samples; plans are labelled estimates, missing readings remain
unknown. Synthetic demo uses no network, GPUs, datasets or cloud APIs.

## Verification and rollout

Port behavior fixtures from the existing pool and keeper, replacing all deployment
identifiers. Add transaction/concurrency, node revalidation, admission, cgroup,
yield, evidence, CLI lifecycle and HTTP/browser tests. Scan tracked files and Git
history with a secret scanner plus a private denylist kept outside the release.
All screenshots use synthetic data. Workspace migration is a proposal only; no
live pool configuration or workspace source is modified by this task.
