# Migration proposal (not executed)

Deploy to a trusted test account first. This document does not change any active
pool, job, private workspace or machine configuration.

| Existing responsibility | Replacement |
| --- | --- |
| Dashboard server and single HTML page | `compute-scheduler monitor` |
| Pool submit/status/retry/backlog commands | `compute-scheduler pool ...` |
| Node launcher and cross-machine router | controller router plus installed node guard |
| Per-machine shared-card keepers | adapter lease decisions plus owned-job yield handling |
| Policy overlays and duplicated numerical rules | one deployer-owned JSON policy |
| Progress and allocator peak helpers | progress API and explicit in-process metrics |
| Task cards, relays and scientific registry | private integration plugin; remain outside this package |

## Private deployment inputs

Keep `tools/compute-scheduler-config/` in the private workspace: policy, SSH aliases,
work/Python paths, per-machine data labels, GPU permissions, CPU/memory caps,
shared base/excess permissions, cost/budget constraints and telemetry settings.
Never commit these to the public package. SSH identities remain in each original
host's SSH configuration; no private key copying is needed.

A thin private skill should say which policy/state paths to use, name the permitted
machines and data domains, point to `compute_scheduler/agent/SKILL.md`, and retain
local research/data/budget instructions. Do not duplicate resource thresholds.

## Cutover

1. Install the built wheel in isolated controller and candidate-node environments.
   Translate existing limits into JSON; validate and review the effective limits.
2. Run only read-only telemetry and a demo dashboard. Compare GPU ownership,
   cgroup ceilings and node availability with existing tools. Do not dual-route.
3. Exercise CPU fixtures and authorized small development probes in an isolated
   queue. Verify disconnect cleanup, progress, fail/hold/retry and policy rollback.
4. Stop new submissions to the old pool, let active jobs finish, export terminal
   records and dependency metadata. Do not rewrite in-flight commands or inputs.
5. Review one explicit import of pending jobs; preserve original identity,
   immutable scripts, dependencies and evidence. No automatic legacy import ships
   in this release. Start a single new router only after the old writer stops.
6. Switch private CLI wrappers and skill references. Verify fresh telemetry,
   scheduling reasons and all original resource/data constraints before scaling.

## Rollback

Stop new submissions, drain or explicitly cancel only this pool's jobs, retain the
new state and logs, restore the previous private entrypoints and policy snapshot,
then restart the old writer. Never run both routers against the same work.
Policy `rollback` reverses runtime resource edits; it does not undo running jobs or
replace this deployment rollback procedure.
