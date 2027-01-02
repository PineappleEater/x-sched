# Changelog

All notable changes to `x-sched` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.5.0] - 2027-01-02

### Security

- **Agents, CLI, MCP server and dashboard accept only replies signed by their own Hub.** Requests were already signed, replies were not. On a shared server another account could listen on the Hub's port while the Hub or its SSH tunnel was down and have agents run commands or install code as you. Commands of this version do not work with an older Hub: run `x-sched up` after the upgrade.
- **The dashboard needs a sign-in link.** `x-sched up` prints it. Before, every account on the machine that runs the Hub could open the dashboard, see job commands and change policy. `hub.panel_login: false` turns this off. `x-sched demo` still opens without it.
- **What a machine reports is only text in the dashboard.** Before, somebody with the key of an agent could bring a script of their own into the page.
- The results of jobs with `# privacy=restricted` are not archived on Google Drive. They were, with `relay.drive_auto_archive_runs`.
- The state directory, `~/.xkernel` by default, is readable only by its owner. It holds job commands, logs and the job database. `up` warns when a custom `state_dir` also holds other files and therefore stays open.

### Added

- The dashboard lists the alerts of the last 24 hours, and `GET /v1/snapshot` has them as `alerts`. They were only written to `notify.jsonl`.
- The dashboard shows processes of yours that hang in the kernel, or that still compute although their job or login ended a day ago: click the name of a machine, then *Resources*. Nodes reported them, and nothing showed it. `protected_processes` leaves out your own programs, now also hanging ones.
- `x-sched run -C DIR`, `workdir` in the MCP tool `run_job`, and the headers `# workdir=` and `# venv=` choose where a job runs. The submission shows it as `Runs in:`.
- `x-sched run --code PATHS`, and `code` in `run_job`, send code with the job, for nodes without a copy of the project: these paths and the files that the command uses. `--code .` sends the whole project except for what Git ignores.
- `x-sched run --env NAME[=VALUE]`, and `env` in `run_job`, give a job environment variables. Of the others in your shell, it gets only the virtual or conda environment. The submission now names those that your shell has and the scripts of the job read, and says that a `CUDA_VISIBLE_DEVICES` of your shell has no effect.
- `x-sched run --header NAME=VALUE`, and `headers` in `run_job`, say what a line `# NAME=VALUE` says in a script, such as `kind=eval` or `est_h=2`.
- `code_sync: true` in a node's settings gives its workspace to x-sched, as in earlier versions.
- `code_exclude` in `cluster.json`: more paths that are never sent with a job.
- `~/.xkernel/hooks.py`: functions of your own that send alerts to a chat, keep the operations log somewhere else, or correct who submits a job ([Operations](docs/operations.md#alert-and-audit-hooks)).
- `drive` in `cluster.json`: the name of your Google Drive in rclone, the directory in it for x-sched, and a proxy. [Configuration](docs/configuration.md#8-copies-between-nodes-google-drive-and-colab) now describes the settings for copies between nodes, for Drive and for Colab, and [Concepts](docs/concepts.md#environments) how to write the recipe of an environment for `# env=`.
- A node for Colab needs only its GPUs and `colab` in `capabilities`. `x-sched up` adds the commands that start, use and stop the machines.
- `x_sched.perf_kit.train_runner` (`PinBumpArena` with a 2 GiB auto-sync-and-wrap cap, `ZeroSyncGuard`, and signed Kineto `run_perf_probe`) and `x_sched.gates.probe_receipt_gate` for verifying signed probe receipts and VRAM dead-zone evidence (`kind=llm-serve` jobs use the serving receipt gate by default).
- `x_sched.perf_kit.pagecache_warm` (`warm_mmap_pagecache`) and idle IO priority (`ionice -c3` / `nice -n 19`) during `stage register` checksum scans.
- Shared `x_sched.kernel.vram_truth` effective VRAM calculation mirrored into the standalone node agent preflight.

### Changed

- **A job runs once.** A job that failed, was killed or disappeared with its node was run again from the start up to two more times, without a word. That could replace the checkpoints and results of the first run. Now it ends as `failed`. `x-sched run --retries N` and `# max_retries=N` allow more runs, and `max_retries: 2` in `hub_extra` brings back the old default. A job that stops in its first ten minutes because the node lacks GPU memory, a command, a module or a file is still tried with more memory or on another node ([details](docs/concepts.md#when-a-job-runs-again)). `x-sched run --wait`, `x-sched why` and the job's log say when a job runs again.
- **Each project has its own directory in the workspace of a node.** The code of `~/proj/a` goes to `~/workspace/proj/a`, and so do the files that the job writes. All projects shared the workspace, where they overwrote each other's code and results. Nothing moves for the project in whose directory you first ran `x-sched up`.
- `x-sched run` needs a node that has the directory you submit from. If there is none, the job fails and says so. Before, it ran in the first project of whichever node was free. Copy the project to a node, or add `--code .`
- `run_job` in an MCP session that was started in the home directory needs `workdir`.
- `x-sched ctl submit` no longer replaces code or settings in a workspace that it did not write. The job fails instead and names the file. With `--code .`, files that x-sched wrote and that the project no longer has are removed, so that an old module cannot be imported by accident. Data files, and what Git ignores except for source code, stay, because another job may be using them. On the machine that submits the job, and on nodes with the same files at the same path, it runs in place.
- After an upgrade, jobs that bring code wait until the agent of a node has updated itself, because older agents could overwrite your files. This takes a few seconds, or until the array jobs on that node are done.
- `# needs_files=` and `# code=` no longer replace the code that x-sched finds on its own. They add to it.
- A job whose `# needs_files=` are on none of its nodes fails and names the nodes. It could stay pending without a word about what is missing.
- `# outputs=` that x-sched cannot check, such as absolute paths or `..`, are rejected at submission. The job ran and then ended as `outputs_missing`.
- `x-sched run -- bash job.sh` and `./job.sh ARGS` follow the `# key=value` headers of the script. Only `./job.sh` without arguments did. In a Python script they have no effect, and the submission says so.
- A path in `--code` or `# code=` that does not exist is an error. It was ignored.
- `$XP_WORK` is the directory that the job runs in.
- A new cluster uses `~/workspace` as the workspace on this machine too. It used the directory in which `x-sched up` ran first. Existing clusters keep theirs.
- `x-sched node add` uses `~/workspace` as the workspace. It used the whole home directory if there was no `~/workspace`.
- `x-sched up` restarts the parts whose version, configuration or key changed: Hub, dashboard, agents, tunnels and the waste monitor. Before, a change in `cluster.json` had no effect until `down` and `up`. Running jobs continue. Array items in progress on a restarted agent start again.
- Local agents run from `~/.xkernel/agent.py`. Self-update no longer rewrites the installed package.
- All that x-sched keeps is in the state directory, also the code of jobs, the measured speed of connections, and the machines on Colab. These were in `~/.xkernel`, whatever `state_dir` said, and `x-sched demo --live` deleted the code of jobs that were waiting in your own cluster. If you have a `state_dir` of your own, submit such jobs again after the upgrade. Every command finds it in `cluster.json`, without `env.sh`. The waste monitor has its files in `guard/`.
- On Google Drive, x-sched uses the remote `gdrive` of rclone and the directory `x-sched`. These were `gdrive-own` and `phd-data`. To keep them, add `"drive": {"remote": "gdrive-own", "folder": "phd-data"}` to `cluster.json`. The settings for rclone in the sections `colab` and `relay` still count.
- The recipes of environments are in `envs/` in the state directory, or where `hub_extra.envs_dir` says, and not beside the installed package. `relay.envs_src` still counts.
- The file that says when compute units on Colab expire is `colab.balance_file` in `cluster.json`. `hub_extra.colab_tranches_path`, and `colab.tranches_file` in `policy.json`, no longer count. A time without a zone is one of this computer. It was one of UTC+8.
- x-sched no longer looks for `cluster.json` in the workspace (`XK_WORKSPACE`). `XK_CLUSTER_CONFIG` can name a file anywhere.
- Copies between nodes are as fast as the connection. There was a limit of 4 MB per second, which no document named. `relay.default_bps` sets one.
- **The dashboard is new.** It opens in the language of your browser.
  - Timeline: point at a bar to see which job it is, click it to zoom in, and drag to move. Dragging over the ruler, or the wheel with Ctrl, zooms as well. The buttons above show the jobs of one line, and how many GPU hours it had.
  - Rules: your changes are listed with the old and the new value until you apply them. They stay there if the Hub refuses them, and they no longer undo what somebody else has changed meanwhile. Lending a GPU takes effect at once.
  - A machine that does not answer stays on the page and says for how long.
  - *Idle* means the same everywhere: x-sched may use the GPU, nobody does, and at least 8 GiB or half of its memory is free. Averages over all machines count every GPU, GiB and core the same.
  - The addresses of its parts are `/#timeline` and `/#rules`.
- **`# outputs=` can name a directory that has files of earlier jobs.** Such a job failed. Now each path needs at least one new file, and `# expect_files=` is the least number of new files. `strict_outputs: true`, the default with `policy_profile: strict-lab`, keeps the old rules.
- **Words in a path no longer decide what a job may do.** By default, jobs were rejected if their script named a path with `test`, `private` or `keys` in it, such as `data/test`. Outputs with such names stayed on their node and could end as `outputs_missing`. This is now off, except with `policy_profile: strict-lab`. `defaults.script_path_guard: true` turns it on after the next `x-sched up`. It is separate from `no_privacy_rules`.
- Jobs on Colab get all of their code, and the log names files that are held back because their names look like credentials, such as `hf_tokens` or `passwords.txt`. `tokenizer.json`, `tests/` and paths with `mimic` were left out without a word. To keep your own names off Colab, use `colab.red_patterns` or `privacy_hard_exclude`.
- **`x-sched run` and the MCP tool `run_job` follow the rules of the cluster.** With `policy_profile: warn` or `strict-lab`, or with gates of your own, only `xctl submit` and `xctl plan` asked them. Now all four do, and a rejected job learns everything that is missing at once. Nothing changes with the default profile.
- The performance gate (`policy_profile: strict-lab`) keeps one record for each submission that skips a rule: in the audit log, and as a notice, which waits for the daily digest if the jobs need less than 15 GPU hours. Such notices were collected for ten minutes, and some never came.
- For those who import x-sched: what `x-sched`, `xctl` and the MCP server share is now in `x_sched.client`, also the former `x_sched.sweep` and `x_sched.user_errors`. `x_sched.kernel.cluster` is now a package, `x_sched.cluster`. `x_sched.kernel.portable` is split into `hub_inputs`, `hub_outputs`, `hub_relay` and `hub_portable`, and the relay into `relay*.py`. `x_sched.gates.perf_gate` has `check()`, `record()` and `stamp_spec_metadata()`, and its parts are in files of their own, such as `receipts`, `kinds` and `lint`. What counts as a waste is in `waste_rules`, apart from `gpu_idle_guard`. `x_sched.providers.gcp` is a package. [Architecture](docs/architecture.md) has the new map. `from x_sched.kernel.xctl import get, post` still works.

### Fixed

- **Common mistakes give a short message with the next step instead of a traceback**: the Hub is not running, does not answer, or uses another key, another program has its port, `XK_HUB` is wrong, a job or node name does not exist, or `cluster.json` has a comma too many or `"50GB"` for a number. With `--json` the message is JSON too. `XSCHED_DEBUG=1` brings the traceback back.
- **Jobs on the machine that runs `x-sched up` use the packages of their own environment.** They had the directory in which x-sched is installed first in `PYTHONPATH`. With x-sched in the base environment, a job in another one imported the `numpy` and `torch` of the base environment.
- **A GPU job ends when no node is left for it.** If it failed early on the only node with a GPU, or that node did not have the project, it stayed pending forever, because the laptop counted as another place to try. `run --wait` never returned.
- **A GPU that an agent has lent can be taken back.** The MCP tool `set_gpu_access` stored `on`, which the Hub took for switched off. The GPU was never used again.
- Lending one of several GPUs no longer counts as switching off the node, which the Hub then did not connect again after a break.
- `set_gpu_access` and `x-sched ctl gpu-access` refuse nodes, GPUs and states that do not exist. They answered with success, and the GPU that you meant to lend stayed in use. A new setting no longer keeps `evict` from an older one.
- `x-sched ctl retry` works for a job that waits because a node was ruled out for it. The advice to run it was printed, and the command was refused. For a job whose code was sent with it, it now says that the same code runs again.
- The log of a job shows where a new run begins. Only what the last run has written counts as the reason of a failure. An `out of memory` of an earlier run could be taken for it.
- `x-sched ctl stage copy ID --to NODE` and `--to all` copy the data. They asked for a place that does not exist, or for none. `all` leaves out the nodes that have it.
- `x-sched ctl migrate` names the job that does not exist. It said `HTTP Error 400: Bad Request`. `x-sched ctl max-cards --help` says what a limit needs.
- A new job no longer shows the node, the failures and the log of an older job with the same name.
- **A second run into the same `# outputs=` no longer stops later `--code .` jobs.** If a job had written a newer result on a node than your copy, every later job of the project failed there. Now the result stays, and the log says so, unless the command names the file.
- `x-sched why` names the items of an array that failed, with their exit codes, and so does the log. It said of every worker "it was stopped", also if all items were done.
- `x-sched why` says where the results of a job were copied to. The MCP tool `why_job` gave a path in the workspace instead of the project.
- **`x-sched install-agent` keeps the permissions of the files that it changes, and links stay links.** It made private settings such as `~/.codex/config.toml` readable for everybody on the machine.
- The MCP tools refuse arguments that they do not know and suggest the right one. A job with `gpu_mem: 30` started with 4 GiB. They understand `"true"`, one text instead of a list, and an object for `env`, and refuse what could mean more than one thing. `cluster_status` says which GPUs are lent or switched off, with the note. `cancel_job`, and `x-sched cancel --json`, list jobs that had already ended separately. `run_job` follows the headers of a script in `cmd`, like `x-sched run`.
- `--after a --after b` waits for both jobs, and `--code`, `--node` and `--pool` can be repeated as well. Only the last one counted. `--node` and `--pool` cannot be used together. `--node` was ignored then.
- A header that looks misspelled, such as `# output=` or `# gpu-gib=`, gives a warning at submission. It was ignored.
- The submission lists what Git ignores and the command or its code names, such as `data/`. The job failed on the node without a hint.
- `x-sched why` gives the whole reason. Some were cut off in the middle, so that `which x-sched did not write` became `which x-sched did`.
- `x-sched run --wait` no longer says that a job runs on a node which then hands it back.
- Nodes delete the code snapshots that they have not used for three days. They kept all of them. `x-sched node rm` says what stays on the node.
- `x-sched run --gpus 0`, and `gpus: 0` in `run_job`, start a job without a GPU. It got one. `--gpus 1` counts for a script with `# gpus=2`, and so does `--cpu-only`. Two GPUs with 0 GiB each are refused.
- `x-sched run` and `run_job` follow `# line=` and `# priority=` in a script. The defaults of their options took their place. `bash job.sh` also brings the headers along that only the performance gate reads.
- `x-sched run` follows a `# gpu_gib=` in a command of several lines, as `run_job` does. `pool` in `run_job` can name several: `a,b`.
- `x-sched up` does not replace a `policy.json` that it cannot read. It started again with empty rules, and a GPU that you had lent was used. Now it says what is wrong in the file.
- A word in `cluster.json` where a list belongs, such as `"shared_pools": "nas"`, is an error. It was taken for a list of letters.
- The dashboard calls a machine without `slot_mode` *owned* if it is the computer that you are on, as its node does.
- `x-sched ps` and the MCP tool `list_jobs` show the ten jobs that ended last. Ten failed jobs, however old, hid one that had just finished.
- A node keeps reporting its GPUs when somebody uses one with a program whose name is long and not in English. Linux cuts such names in the middle of a letter, and the agent then lost all readings.
- What a job starts with `sudo` counts as a part of it. Its GPU memory was taken for that of somebody else.
- A node whose workspace is on NFS starts jobs again after the workspace was deleted. The missing directory counted as broken storage. And while the NFS server does not answer, the node goes on watching the memory of its jobs. It could stop doing that.
- `x-sched audit` counts every GPU of a job, and the part of a long job that lies in the days of the report. It counted one GPU, and left out jobs that ran for more than three days or began earlier. Runs that were stopped, or gave way to other jobs, have a column of their own, and `preempted` in the JSON report. They counted as failed.
- `x-sched audit` writes its report to `~/.xkernel/efficiency`, and the performance gate keeps its records in the state directory. They went to the directory in which x-sched is installed.
- Alerts about a GPU that is not used have the stacks of the job again, if py-spy is installed on the node. The guard looked for the processes of the job by the wrong name and never found any.
- `x-sched sim` says what is wrong with a trace or with `--params`. It ended in a traceback, and with times in milliseconds it did not end at all.
- The performance gate counts all GPUs of a job. Four GPUs for five hours are 20 GPU hours, and need a receipt. It decides by `# est_s=` too which jobs need a signed receipt, and reads `its/s` in a receipt. If the weights of a model are larger than the measured peak, it suggests enough memory for them. `if step % args.log_interval == 0:` counts as logging now and then. A reason in a job without a GPU no longer speaks for the other jobs of a large submission.
- **A job with a wrong value in its header no longer stops the Hub.** After a plan with `"priority": "high"`, for example, no job of anybody started until that one was cancelled. Now such a job is rejected, and the answer says why. An array can have up to a million items.
- `# resumable=yes` and `# exclusive_gpu=true` count. They were ignored without a word, and `# anywhere=0` meant yes.
- A job in a plan (`xctl plan`) can have all that a script can say in its headers. `kind`, `code`, `env`, `items` and others were ignored there and in `defaults`, without a word. A name that looks misspelled gives a warning. [Operations](docs/operations.md#plans) describes the format.
- An empty `# perf_exempt=` is no reason. It took the next line of the script for one.
- `x-sched why --unpin --json` no longer ends with an error.
- The reasons for running out of GPU memory are readable, and true. On the largest GPU they said, for example, `need 8G > pool max 22G`.
- **`x-sched run --node` holds.** After 30 minutes in the queue such a job could move to any node.
- **A job that keeps failing in the same way ends as failed.** After two import errors or three quick failures it stayed pending without a reason, `run --wait` never returned, and a new job of the same name did not start either. `x-sched why` and `run --wait` now say which jobs are on hold and how to go on, and `x-sched ctl retry` lifts the hold.
- `x-sched why` names the failed job that kept a later one from starting.
- Submitting a GPU job while no node with a GPU is online gives a warning. The job waited without saying why.
- The MCP tool `cancel_job` cancels the other jobs when one name is wrong.
- `x-sched why` and `logs` work for jobs with names in any language.
- **`x-sched run` runs the project you submit from.** Every job ran in the directory where the cluster was first started. From another project, `python train.py` ran the wrong `train.py` or failed. The active virtual or conda environment is used as well. If a node has another version of the files, `x-sched why` and the job's log say which ones.
- **A large project is sent as a whole.** After 256 modules the rest was left out without a word, and the job failed on the node.
- **`x-sched ctl submit` no longer leaves out code without a word.** It dropped files if their path contained `token`, `test`, `private`, `keys` or `mimic`, such as `tokenizer.py`, and everything in `tools/`. `--code .` sent nothing. It now also finds `python -m`, settings files on the command line, small text files that the code opens by name, Hydra's `config_path`, and scripts that a shell script starts. Old copies of the results of a job and files that Git ignores stay behind. The submission lists what it sent and what it left out. It cannot see everything that a program opens. Use `--code .` to send the whole project.
- **Queued jobs no longer undo your edits.** A job from `x-sched ctl submit` unpacked its snapshot when it started, over files that you had changed since or that belonged to another project. A retry of an older snapshot could also run newer code, and an array could change its code between two items.
- **`# outputs=` works in a new cluster.** Successful jobs ended as `outputs_missing` because the Hub did not know the workspaces of the nodes. On a remote Mac they stayed in `verifying_outputs`. `x-sched why` now says why a check failed.
- `# gpu_gib=0` in a script works with `x-sched run` and `run_job`. The job asked for 4 GiB on a GPU.
- A header with an invalid number, such as `# gpu_gib=8G`, is reported in one line that names the script.
- Submitting many jobs at once reads each source file once. A sweep of 50 jobs in a project with 100 modules took half a minute.
- A job is given back if its directory disappears before it starts. It stayed "running" forever.
- `x-sched why`, `logs` and `run --wait` say why a job did not start. A missing command (exit code 126 or 127) is not retried on the same node.
- **`x-sched init` detects GPUs.** It created a cluster without any, in which GPU jobs waited forever, and it overwrote an existing `cluster.json`. For a cluster from an earlier `init`, run `x-sched node add NAME` for each node, also for this machine. GPUs are now found in WSL too, where `nvidia-smi` is not in the PATH of SSH commands.
- **A job that needs more memory than a GPU has free at the moment waits.** If somebody else was using the GPU, the job was rejected at submission as too large for it. `x-sched why` says how much others use, and a rejection says how much each GPU can offer.
- **Nodes come back by themselves.** When a laptop had slept or changed networks, or a server was restarted, its node stayed offline until somebody ran `x-sched up`. Now the Hub connects it again. `x-sched status` and `x-sched why` say why a node is offline. After three refused logins the Hub stops trying, so that the server does not lock you out. A broken connection does not interrupt the jobs there, nor the items of an array.
- **`x-sched up` connects a node again after a break.** The server often still held the port of the old tunnel. The new tunnel failed, and `up` listed the node as online. Now it takes another port, lists a node as online only when it has reported, and otherwise says what is wrong.
- **`x-sched node rm` takes effect at once.** The Hub kept sending jobs to the removed node, and its agent stayed there. `node rm` now stops the agent, and names the jobs that still run there and those that can run nowhere else.
- Several people can use x-sched on the same machines. If the port of the Hub, the dashboard or a tunnel is taken, x-sched uses the next free one.
- x-sched opens SSH connections of its own, also if your terminals share one (`ControlMaster`). The tunnel to a node was a part of the shared connection and ended with it. Only for a server that asks for more than a key does x-sched use the connection that you have opened.
- A node can be connected while a terminal uses a port that your SSH configuration forwards (`LocalForward`, for example for a notebook). The tunnel ended at once.
- Servers whose login shell is `csh` or `tcsh` can be added. `x-sched node add` ended with `Unmatched '''.`
- `x-sched node add` for a node that is already in the cluster, also for this machine, updates its hardware and keeps its other settings. It reset them. The argument can be the name of the node or its SSH host. It no longer fails because another node cannot be reached.
- **`disk_floor_gib` and `disk_floors_gib` work.** They had no effect. A node now starts no jobs while the disk of its workspace has less than 1 GiB free, unless you set another limit. `x-sched why` shows both numbers.
- `# home=` takes the name of a node, and a name that does not exist is rejected. The outputs stayed where the job ran, without a word. If another version of a file is already there, `x-sched why` names it and says how to go on.
- `# outputs=` works on macOS 14 and earlier, which have no `sha256sum`.
- Results of more than 5 GB are copied to `# home=`. The job ended as `outputs_missing`, although it had done all its work. `relay.max_sync_bytes` sets a limit.
- Colab: a second machine starts while the first one is running. The data in `# needs=` is a directory there as on other nodes, with what was in the archive, and `$XK_STAGE_<ID>` names it. Archives were not unpacked where the job looked for them. A job that is cancelled while its data is still on the way no longer starts there. `reap` leaves the machines of other clusters with the same account alone.
- Google Drive: x-sched gets a new token in time. For about ten minutes of every hour, nodes and Colab got one that had nearly run out. It uses the proxy of your environment, and not one on port 18443 of this machine.
- `x-sched ctl stage register` knows the pool of a node from `cluster.json`, and `--remote` takes the name of a node. Without `--pool`, it looked for the settings of an agent on this computer. A path that does not exist gives a short message.
- `x-sched ctl stage pull-run` gets the results of a job from Google Drive. It looked for them in a place where the Hub does not note them, and said that there are none.
- Alerts from a command, such as a job that a gate has rejected, appear in the dashboard. They did so only in a shell that had read `~/.xkernel/env.sh`.
- `~` works in the paths of an agent's settings, such as `gpus_file`, and for environments below a `data` directory with `~`.
- `agent` and `session_id` of the MCP tool `run_job` count more than `# issuer_session=` in the script.
- When a server refuses the login while x-sched fetches results, the next try is some minutes later. There were three in a row, and many servers lock out an address after a few.
- A GPU for which `nvidia-smi` prints `[N/A]`, for example with MIG, no longer stops all GPUs of the machine, and neither does a GPU that has failed.
- One GPU whose memory size `nvidia-smi` does not know no longer hides the other GPUs of a machine.
- For a cluster outside `~/.xkernel`, `init`, `up` and `node add` print commands that find it. Those that they printed led to a second cluster.
- `x-sched why` and `run --wait` say why a node takes no jobs: it has not reported for a while, its memory is low, others use its GPUs, or `nvidia-smi` does not work.
- The dashboard no longer shows a GPU for nodes that have none, or a pending change that nobody made.
- **`x-sched node add` works while the cluster is running.** The Hub did not learn about the new node, which stayed "waiting for heartbeat" until `down` and `up`.
- **Jobs run on remote nodes that have a `~/workspace`.** The agent took the `~` in its state path literally, so every job there failed with "No such file or directory". On other nodes it kept its state in a directory named `~`, which the new agent moves to `~/.xkernel`.
- `x-sched up` reports why it failed. It printed "x-sched is up" even when the Hub could not start.
- `x-sched up` explains when another program uses the Hub's or the dashboard's port.
- `x-sched down` waits until everything has stopped. An `up` right after it could find the ports still in use.
- `x-sched up`, `down` and `node rm` recognize their processes by command line. After a reboot they could take another process with the same PID for an agent, or stop it.
- **An open dashboard no longer keeps a processor busy.** In English, the page translated itself again after each translation, and every second added one more such loop. After 20 seconds it used a whole core, in the demo too. Now it uses less than a tenth of one.
- The dashboard counted nodes without a GPU as offline.
- The dashboard no longer lists a job as waiting for resources while its outputs are checked, or for good if they are missing.

### Removed

- `scripts/deploy_prod.sh`. It started the Hub in a way that `x-sched up` and `down` did not recognize. [Updating x-sched](docs/operations.md#updating-x-sched) says how to do it.
- `examples/single-machine` and `examples/multi-node-lab`. `x-sched init` writes these files.
- The sections `ui`, `line_rules` and `line_exact` of `cluster.json` are no longer documented, because they had no effect. `line_prefixes` tells the dashboard under which line it shows a job.
- From the dashboard: the Scheduler Core page, task cards, the daily digest, the disk tab, muting alerts, and the forms for cloud quotas. They needed services that are not part of x-sched.
- `colab.drive_exclude_restricted_lines` in `cluster.json`, which had no effect.
- The option `--policy-template` of `x-sched panel`. The dashboard shows the policy of the Hub.
- The options `--watch-eta` and `--on-timeout` of `xctl submit` and `xctl plan`. They needed a script that is not part of x-sched, and did nothing without it.
- Code that nothing used: among others `x_sched.kernel.view`, and functions in `resumable_transfer` and `cluster`.

## [3.4.1] - 2026-12-26

- Wait for a committed policy revision before reloading the browser in release verification. A preview alone cannot satisfy the check.
- Exclude explicitly unattributable GPU samples from automatic family decisions.

## [3.4.0] - 2026-12-26

- Apply machine modes, VRAM limits and headroom, sharing thresholds and line weights from the dashboard with revision checks.
- Run a batch with `x-sched run --sweep`, preview with `--dry-run` and inspect per-job submission and completion results.
- CPU-only CLI and MCP jobs default to one core. Explicit reservations remain in effect.
- Enable opt-in single-GPU cooperative checkpoint handoff under measured external memory pressure.
- Monitor idle GPU families automatically on `up`, with cold-start and ownership checks. Use `--no-guard` to opt out.
- Verify the installed wheel, browser controls, CLI, MCP, demo and public distribution at release time.

## [3.3.1] - 2026-12-10

### Added

- **Dense 24h multi-task / co-located live-demo history & hydrated short-window ring**: `x-sched demo --live` pre-seeds 24 hours of overlapping GPU + CPU runs (`--history-hours 24`) across 4 research lines (`nlp`, `vision`, `speech`, `bio`) and submits a 25-job catalog with `--after` DAG chains; `History._hydrate_ring()` preloads the last 2 hours from SQLite on panel startup so `Trends 30m` and KPI sparklines retain continuity across restarts.
- **Emulated CPU/memory telemetry (`host_override.emulate_cpu` / `emulate_mem`)**: virtual/emulated lab nodes on macOS report realistic job-derived CPU and host RAM utilization instead of `0%`.

### Fixed

- **Dynamic VRAM progress bar colors for custom lines (`x_sched/panel/static/index.html`)**: generated `.r4-memory-bar .line-${id}` dynamically from cluster line config (and removed stale hardcoded line selectors), fixing transparent dark gaps in the `VRAM · Ours` KPI bar and per-GPU memory bars for user-defined research lines, with deterministic line ordering.
- **Multi-GPU gang VRAM & Timeline attribution (`x_sched/panel/server.py`)**: `Adapter.job()`, `Adapter.machine()`, and `History.observe()` now attribute every GPU in a gang attempt's `slots` (e.g. `gpu-node-b/0,1`) to `Ours`, preventing secondary gang GPUs from leaking into `Others` or showing `Busy` on `Policy & Rules`, and recording all gang GPU lanes in the Timeline.
- **Eliminated cold-start sparkline cliff**: `History._hydrate_ring()` defers the first live sample briefly after hydrating recent SQLite rows, and the live demo aligns seeded history with steady-state VRAM and removes idle-GPU 420 MiB phantom overhead.
- **Test stability**: `HubShadowModeTests` now uses hex-encoded HMAC keys to prevent a 4.6% random whitespace-stripping flake.

## [3.3.0] - 2026-12-10

### Added

- **Live demo lab (`x-sched demo --live`)**: starts the real Hub, web panel and four real node agents on one machine with emulated GPUs (1× RTX 5090, 8× A800 shared with simulated colleagues, 2× H200, 4× RTX 4090) published through the standard `statusfile:` GPU source, pre-seeds 24 hours of dense multi-line/co-located history (`--history-hours 24`), and runs a realistic 4-line ML workload (GPU training, co-locatable evals, CPU prep, and `--after` DAG chains) submitted with the real CLI. Jobs are placed by the real solver and launched by the real agents; only the GPUs are simulated (`x_sched/lab/`).
- **Real recordings**: `scripts/record_demos.py` now records every README GIF and screenshot from the live lab: a real terminal session, real MCP tool calls next to the live cluster state, the real panel during a submission burst, and lending a GPU from the Rules page (written to the Hub policy).
- **Human-friendly `x-sched why`**: per-node verdicts in plain English (fits now / why not / when a GPU frees up), slot and progress bar with ETA for running jobs; `--json` keeps the raw solver explanation.
- **Colored `x-sched ps`** (TTY only; honors `NO_COLOR` / `FORCE_COLOR`) and gang jobs shown as `gpu-node-b/0,1`.
- `cluster.json` nodes accept `env` (job environment) and `agent_extra` (any `agent.json` key); agents accept `cpu_phys` and `host_override`.

### Fixed

- **GPUs probed by `x-sched node add` never reached the agent**: `render_cluster` dropped the node `gpus` inventory, so agents registered zero GPU slots and GPU jobs could not be placed.
- **Panel crashed in real (non-demo) mode**: an i18n extraction had produced `return_I(...)` calls (`ReferenceError`), and the Rules page required demo-only data (`Cannot read properties of undefined`). The panel now derives its Rules model from the Hub policy, and GPU lending from the panel is written to the Hub.
- **Panel showed empty KPIs for real clusters**: the generated `dashboard.config.json` lacked machine order, GPU counts and line colors; it now includes order, subtitles (`8× A800 80G · 128 cores · 1024 GB RAM`), GPU counts and a colored line legend.
- `x-sched up` started the panel with the default `~/.xkernel` history database and without the cluster's dashboard config; both now come from the cluster's state directory.
- Hub snapshots and the MCP `cluster_status` tool now account for every slot of a multi-GPU (gang) job, not just the first.
- Panel version badge is read from the installed package instead of a hard-coded `v3.0`; several untranslated strings in the English Rules page.

## [3.2.1] - 2026-12-09

### Fixed

- **Immediate read-after-write snapshot consistency in Hub (`x_sched/kernel/hub.py`)**: `op_submit`, `op_cancel`, and `op_retry` now publish `self.view` synchronously before returning, eliminating the up-to-2s stale snapshot window when running `x-sched run && x-sched ps` or calling MCP `run_job` immediately followed by `list_jobs`.
- **Clean Hub loop shutdown (`Hub.stop()`) and safe `save_hv()` teardown**: prevents background loop threads from racing with temporary directory cleanup during tests and short-lived runs.

## [3.2.0] - 2026-12-09

### Added

- **Zero-dependency stdlib MCP server (`x_sched/mcp_server.py`, `x-sched mcp`)**: speaks JSON-RPC 2.0 over stdio (both newline-delimited and `Content-Length` framed) and exposes 8 structured tools (`cluster_status`, `run_job`, `list_jobs`, `job_logs`, `why_job`, `cancel_job`, `add_node`, `set_gpu_access`) for Claude Code, Codex, Cursor, Windsurf, and Antigravity.
- **One-command agent integration (`x-sched install-agent`)**: installs bundled skills and safely merges the `x-sched` MCP server entry into `~/.claude.json` (`--claude`), `~/.cursor/mcp.json` (`--cursor`), and `~/.codex/config.toml` (`--codex`), with `--dry-run` and `--json` support.

### Changed

- Upgraded bundled `x-sched` and `x-sched-deploy` skills to the zero-friction Agent-Native workflow (MCP-first with `x-sched up` / `node add` / `run` / `ps` / `logs` CLI fallback, no `source env.sh` boilerplate, and clear 2-tier laptop vs lab-Linux deployment options without requiring a dedicated orchestrator box).
- Updated `README.md` and `README.zh.md` to highlight the Agent-Native setup alongside the 4-command CLI Quickstart.

## [3.1.0] - 2026-12-09

### Added

- **Zero-friction everyday CLI (`x-sched run / ps / logs / cancel / why / node`)**:
  - `x-sched run [--gpu 12G] [--gpus N] [--cpu-only] [--wait] -- <cmd...>` submits commands or `.sh` scripts with auto-generated readable job names and human-friendly size parsing (`12G`, `4096M`).
  - `x-sched ps` displays a clean table of running, pending, and recent jobs (pass `--all` for full history or `--json` for scripts).
  - `x-sched logs <job> [-n LINES] [-f]` views or follows job stdout/stderr logs seamlessly for both local and remote SSH nodes.
  - `x-sched cancel <job...>` and `x-sched why <job>` expose everyday job control directly under `x-sched`.
  - `x-sched node add <ssh-host>` auto-probes remote GPUs, CPU cores, RAM, and workspace over SSH, updates `cluster.json`, and deploys the node immediately; `x-sched node rm <name>` cleanly removes a remote node.
- **Zero-`env.sh` client config auto-discovery**: `render_cluster()` now writes `~/.xkernel/xctl.json` (mode `0600`), and `xctl.client()` automatically resolves Hub URL and admin key from `~/.xkernel/xctl.json` or `cluster.json` across new terminals (explicit `XK_*` environment variables still take precedence).
- **Auto-initializing `x-sched up`**: running `x-sched up` on a fresh machine automatically probes local GPUs, scaffolds `~/.xkernel/cluster.json`, and launches Hub, Panel, and Agent in one command.

### Changed

- Reorganized `x-sched --help` with progressive disclosure: 10 everyday commands up front and advanced/ops commands grouped separately.
- Switched `x-sched init`, `up`, `down`, `node`, `run`, `ps`, and `install-skill` to crisp human-readable output by default, with `--json` for scripting and automation.

## [3.0.0] - 2026-12-09

### Added

- **Single-host multi-GPU gang scheduling (`--gpus N` / `# gpus=N`)**: atomic multi-slot reservation on a single host (`Req.gpus`, `Decision.slots`, `RunV.slots`, `Attempt.slots`), simulator gang-slot support, and automatic agent launch environment injection (`CUDA_VISIBLE_DEVICES`, `XP_GPUS`, `XP_GPU_INDICES`, `MASTER_ADDR`, `MASTER_PORT`).
- **Unified seconds-based cost model (`scoring='cost'`) and Hub shadow mode**: `cost_score` in `x_sched/kernel/solver_plugins.py` expresses finish time, co-location contention, opportunity cost, and host-baseline policy penalties in seconds (`docs/cost-model.md`). Hub `"solver_shadow"` evaluates an alternate scorer in isolation on every round without affecting live dispatch and exposes rolling diff counters (`rounds`, `diff_rounds`, `diff_rate`, `recent_diffs`) at `GET /v1/metrics`.
- **Named policy profiles and pluggable submission gates**: `x_sched/gates/profiles.py` introduces permissive `default` (alias `open`, `off`/`off`), advisory `warn`, and `strict-lab` (`enforce`/`enforce`) presets; `x_sched/gates/registry.py` provides the `Gate` protocol and `GateRegistry` loadable via config (`gates`), `XK_GATES`, Python entry points (`x_sched.gates`), or programmatic registration.
- **Explicit Task lifecycle FSM and spec/status separation**: `x_sched/kernel/lifecycle.py` validates every Hub state transition via `transition_task()` (`VALID_TRANSITIONS`, `InvalidTransitionError`) and separates immutable user headers (`Task.hdr`) from mutable runtime state (`Task.status: TaskStatus`) with transparent SQLite migration.
- **Elastic compute Provider plugin interface**: `x_sched/providers/` (`Provider`, `ProviderRegistry`, `ColabProvider`, `ShellProvider`) extracts backend eligibility, expiry/urgency planning, run payload preparation, and quota-locked `acquire_cmd` / `release_cmd` lifecycle hooks out of `hub.py`.
- **Modular agent source and deterministic single-file builder**: decomposed the node agent into six modules under `x_sched/agent_src/` (`_header.py`, `telemetry.py`, `protect.py`, `code_sync.py`, `runner.py`, `core.py`) with `scripts/build_agent.py` (and `--check` parity verification) generating the standalone stdlib-only `x_sched/kernel/agent.py`.
- **Explicit Filter/Score placement pipeline**: `x_sched/kernel/solver_plugins.py` unifies `HOST_FILTERS` and `SLOT_FILTERS` across `solver.solve()` and `solver.explain()`, backed by 300-seed stdlib property-based tests (`tests/test_solver_properties.py`).
- **Offline trace-driven discrete-event simulator (`x_sched/sim/`, `x-sched sim`)**: deterministic replay of synthetic workloads and `.jsonl`/`.jsonl.gz` traces, multi-GPU gang accounting, pluggable co-location slowdown models, `--compare` parameter sweeps, and JSON/Markdown reports (`docs/simulator.md`).
- **Pluggable notification and audit hooks (`x_sched/kernel/hooks.py`)**: programmatic registration (`hooks.register(...)`), `$XK_HOOKS_MODULE` lazy loading, and optional JSONL sinks (`notify.jsonl`, `audit.jsonl`).
- **Configuration-driven site policy rules**: `privacy_hard_exclude`, `colab.red_patterns`, `restricted_compute_pools`, and agent `protected_processes` with unit coverage in `tests/test_config_rules.py`, `tests/test_hooks.py`, and `tests/test_plan_specs.py`.
- **Reference documentation and MkDocs site config**: added `docs/concepts.md`, `docs/job-headers.md`, `docs/api.md`, `docs/cost-model.md`, `docs/simulator.md`, and `mkdocs.yml`, and rewrote `README.md`, `README.zh.md`, `docs/architecture.md`, `docs/configuration.md`, and `docs/operations.md` with measured benchmarks.
- **Open-source community, CI, and release tooling**: `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, GitHub issue/PR templates, optional-dependencies CI job (`optional-deps`), `.github/workflows/release.yml`, `scripts/release/check_release.py`, and `scripts/release/export_public.sh`.

### Changed

- Decomposed Hub subsystems into focused modules: `hub_breaker.py` (`FamilyBreaker`), `hub_drive.py` (`DriveLeaseCoordinator`), `hub_array.py` (`HubArrayMixin`), `hub_metrics.py` (`HubMetricsMixin`), and `hub_http.py`.
- Changed default cluster initialization (`x-sched init`) to `policy_profile: "default"` (permissive out of the box), with `--policy-profile strict-lab` or `--policy-profile warn` as opt-in governance modes.
- Standardized internal imports across `x_sched/` to package-relative imports and updated `tests/` to package imports (`from x_sched...`), eliminating `sys.path.insert` path manipulation.
- Standardized Python source code, docstrings, logs, error messages, test names, and fixtures to English with neutral example identifiers (`gpu-node-a`, `line-a`), keeping all Chinese strings isolated to `README.zh.md` and panel i18n resources (`x_sched/panel/i18n.json`, `i18n-runtime.js`).
- Renamed ticket-numbered test modules to behavior-oriented names (including `test_checkpoint_contract_and_why.py`, `test_high_sm_spread.py`, `test_pool_normalization.py`, `test_output_verification_and_transfer.py`, `test_outputs_home_sync_and_accounting.py`, `test_quota_release_drain_and_transfer.py`, `test_relay_oom_breaker_and_staging.py`, and `test_remote_timeout_and_zombie_scan.py`).
- Made `perf_gate` active immediately when enabled without hardcoded rollout timestamps.
- Switched `pyproject.toml` to dynamic version sourcing from `x_sched.__version__` (`3.0.0`).

### Fixed

- Hardened container/co-located GPU busy sampling (`unknown_foreign_pid` / `unknown_colocated` instead of stale `0.0`), shared-card external VRAM attribution (`ext_known` + `torch_mem` preference + `vram_unattributed` filtering), `measured_estimates_exempt` header propagation, coarse cross-size VRAM guard, and per-pool remote upload size caps (`direct_upload_max_bytes`).

### Removed

- Removed the legacy migration path and hardcoded internal deployment rules/defaults from the core scheduler, agent, and gates.
- Removed `tests/conftest.py` and `sys.path.insert` shims from `x_sched/kernel/__init__.py`.

## [2.2.0] - 2026-11-24

### Changed

- Visual updates for the dashboard and documentation: dark/light SVG branding, architecture diagrams, synthetic demo recordings, and refined dashboard CSS.

## [2.1.0] - 2026-11-23

### Fixed

- Relaxed solver microbenchmark timing margin for shared CI runners.

## [2.0.0] - 2026-11-23

### Added

- Microkernel GPU/CPU compute scheduler (`x_sched.kernel`), performance toolkit (`x_sched.perf_kit`), GPU waste guard and efficiency gates (`x_sched.gates`), and single-process Hub-direct bilingual web dashboard (`x_sched.panel`).
