# Compute Scheduler

A small compute pool for research labs: queue work across local and SSH machines,
check resource rules before launch, and see GPUs, history and policy in one page.
Python 3.10+ · Linux · standard-library runtime · MIT

![Synthetic demo overview](docs/screenshots/overview-desktop.png)

## Five-minute start

```sh
python -m pip install .
compute-scheduler monitor --demo
# Open http://127.0.0.1:8787 — synthetic data, no hardware or cloud access.
```

For a CPU-only local pool, copy the minimal policy and set `work` and `python` to
your existing working directory and installed interpreter:

```sh
cp examples/single-machine.json policy.json
compute-scheduler policy validate
compute-scheduler submit --name hello --cmd 'echo "CPU budget: $XP_CPU"'
compute-scheduler router --once
compute-scheduler status
compute-scheduler monitor
```

The router is an explicit process: run `compute-scheduler router` in your process
supervisor for continuous dispatch. Nothing installs a daemon automatically.
Use `--policy FILE --state DIR` **before** the command to select a deployment.
Install the package on SSH nodes and set their SSH aliases and interpreters in
policy; identities remain in your existing SSH configuration.

## What it does

* Dependencies, data labels, priorities, backlog, CPU/GPU accounting and explicit
  retry cascades. Scripts and failed attempts are preserved.
* Performance-probe gates and physical headroom checks at submission/launch;
  shared excess cards accept resumable work and yield under configured policy.
* Overview, GPU timeline and editable Rules tabs; English/Chinese and light/dark.
  Mode/priority edits cannot cross deployer-owned hard limits.
* Atomic policy revisions, compare-and-swap, diff and rollback; local, SSH,
  cgroup-aware telemetry and a read-only Colab adapter.
* Sampled CPU admission with guarded accounting overcommit; CPU timeline areas,
  reported throughput and sequential shared-card yields with checkpoint grace.

[Example laboratory policy](examples/laboratory.json) includes two shared
servers, a personal machine and read-only Colab. Data labels map to paths in each
machine's `data` map. Declare `--needs demo_train` instead of guessing placement.
Policy numbers are deployment choices; examples do not grant resource access.

[CLI and schema](docs/configuration.md) · [Design/API](docs/design.md) ·
[Portability review](docs/portability-review.md) ·
[Agent skill](compute_scheduler/agent/SKILL.md) · [Migration proposal](docs/migration-from-workspace.md)

## Safety and scope

This is a trusted-user tool, not an untrusted workload sandbox. Shell jobs can
access their account's files; frameworks must respect exported allocation limits.
The policy checks reported probe evidence, not measurement honesty. Keep secrets,
private host facts and restricted datasets outside the repository. Bind is
loopback-only; use an authenticated SSH tunnel for remote browser access.

Compute Scheduler fits small heterogeneous labs. Slurm offers stronger isolation,
cluster identity and fair-share controls; use it when those are requirements.
See [current boundaries](docs/roadmap.md). Screenshots and demo use synthetic data.
