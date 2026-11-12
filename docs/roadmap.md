# Roadmap and boundaries

The first release supports a trusted Linux controller, local execution and SSH
node guards, JSON policy and a loopback monitor. SSH nodes need the installed
package and a compatible Python environment. Controller state stays on one
filesystem with POSIX locking and atomic rename; multi-controller consensus and
Windows-native execution are outside this release.

Optional plugins: scientific run registries, task-card relays, event wakeups,
organization-specific budgets, legacy queue bridges and telemetry importers.
Colab is a read-only CLI/JSONL-ledger adapter; its CLI output format must match the
deployment. Slurm integration is reserved at the adapter boundary and is not
implemented. The project is not a replacement for Slurm's authentication,
fair-share scheduling, cgroup isolation or large-cluster accounting.

Follow-up: signed node leases, continuous reconciliation of remote progress after
controller loss, enforced per-job cgroups and measured marginal-throughput
placement. Current placement uses configured machine/GPU priorities, free-card
preference and measured peak accounting. It does not claim to optimize an entire
lab's completion time. Queued timeline plans use conservative duration estimates;
missing durations stay unscheduled. Private deployment policy changes require an
explicit redeployment. Runtime APIs edit modes, priorities and bounded CPU/yield
controls; machine permissions, data paths, evidence gates and hard limits stay locked.

Legacy queue deployment scripts, private notification channels, native notebook
ledger imports and optional DCGM collection belong in deployment adapters. This
release consumes reported throughput and CPU/GPU telemetry and does not install
additional device agents or fabricate missing measurements.
