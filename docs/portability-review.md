# Portability review

The package carries the operational behaviors of its source pool without its
deployment state, host facts, task-card relays or service restarts.

| Capability | Portable implementation |
| --- | --- |
| One scheduling policy | Strict JSON schema, deployment limits, bounded runtime edits, CAS/diff/rollback |
| Three modes | Policy-derived table, default normal preset, per-machine switch and all-aggressive action |
| Shared excess cards | Known external presence plus total-memory pressure, consecutive fresh readings, newest job first, checkpoint grace |
| Incomplete zero-exit checkpoint | Durable marker precedes signal; archive attempt and requeue, consumers wait for resumed completion |
| CPU capacity | Active counters, process identity, affinity/cgroup quotas, external demand and recent launch charges |
| CPU accounting underuse | Continuous measured window, bounded accounting relaxation and fresh launch checks |
| Node admission | Memory/disk/CPU/GPU and policy checks independently repeated before launching |
| Swap and policy faults | Swap check requires physical RAM pressure; invalid policy stops new work while the router stays alive |
| Waiting reasons | Controller's actual rejection is displayed; monitor does not invent placement diagnoses |
| Three-tab monitor | Equal machine cards, notebook sessions, stable DOM, themes, languages and bounded local writes |
| GPU/CPU timeline | Collapsible groups, GPU-only counts, overlapping job bands, explicit gaps, CPU measured/booked/idle areas |
| Throughput | Reported samples or tokens per second, probe-best ratio, explicit missing values and sustained opportunity annotations |
| Release isolation | Installed assets travel together; demo uses synthetic memory-only state and no deployment cache |

One deliberate adaptation: external CPU demand can reduce admission below the
nominal base target, so a base is never treated as ownership of someone else's
cores. Yielded jobs preserve their identity and history when requeued; explicit
operator cancellation stays final. Deployment-owned hard limits remain absolute even when
accounting is relaxed.

There is no persistent remote pending spool: independent supervisors use bounded
SSH connection and node-check timeouts, record failures and require explicit
recovery. Legacy pending-file relocation and live-service rolling restart scripts
are consequently not transplanted. Private legacy queues and notification relays
remain optional integration work. GPU sampling never invokes a compute workload;
live multi-host, hardware and notebook CLI acceptance remain deployment checks.
