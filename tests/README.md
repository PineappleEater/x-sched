# Tests

```bash
python scripts/check.py                # everything that CI checks, about a minute
python scripts/check.py solver         # only tests/test_solver.py
python scripts/check.py page.PageTests # only one class
```

`python -m unittest discover -s tests` and `pytest` work as well, one test after the other. No test needs a GPU, a server, an account or the
network, and none touches your own `~/.xkernel`. A few need Chrome, `rclone`, NumPy or PyTorch, and are left out without it.

## Where a test belongs

Each file covers one topic, which its first line names: `head -1 tests/test_*.py` lists them all. The name is that of the topic, such as
`test_out_of_memory.py`, and not that of a bug or a release. Each file `x_sched/perf_kit/<name>.py` has a `test_<name>.py`.

A test is called after what should happen, and checks what a user or another part of x-sched sees: the answer of the Hub, the GPU that the solver
picks, the files in the directory of a job, or the words in the terminal.

## What is there already

| File | What it offers |
|---|---|
| `support/home.py` | `new_folder(self)`, an empty directory that disappears after the test. `setUpModule` gives a whole file another home directory. |
| `support/snapshots.py` | Nodes, GPUs and jobs for the solver: `snap([gpu("a", 0)], [host("a")], [task("train", vram=8)])`. |
| `support/hubs.py` | A Hub that runs in the test. `HubCase` starts one with a node for each entry of `nodes`. `submit`, `run_att` and `round_` do the rest. `serve` lets it answer over HTTP. |
| `support/agents.py` | The agent of a node, or only as much of it as one of its methods needs. |
| `support/relay.py` | Two nodes that cannot reach each other, and the Hub that copies between them. |
| `support/cluster.py` | `ClusterCase`: a real Hub, dashboard and agent in a home directory of their own, and an `ssh` that leads to a second one. The slowest, and the closest to what a user has. |
| `support/proc.py` | The `/proc` of a Linux machine with processes of your choice. |
| `support/processes.py` | `end_processes_of(folder)` ends what a test has started there. `check.py` complains about a test that leaves something running. |
| `support/wait.py` | `wait_until(condition)`, for what another thread or process does. |
| `support/optional.py` | `np` and `torch`, or `None` where they are not installed. |
