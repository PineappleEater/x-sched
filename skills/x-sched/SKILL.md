---
name: x-sched
description: Agent-native GPU/CPU experiment scheduling, session attribution, monitoring, and troubleshooting on `x-sched` (MCP tools + structured CLI). Use whenever submitting training/evaluation/CPU jobs, sweeping hyperparameters, checking cluster capacity, inspecting logs, diagnosing pending runs, or yielding shared GPUs to colleagues. Always pair with `x-sched-perf` before submitting non-trivial GPU or multi-benchmark eval jobs.
---

# `x-sched` — Agent-Native GPU/CPU Experiment Scheduling

Submit all GPU workloads and multi-core/long CPU jobs through `x-sched` (MCP tools first, or `x-sched run` / `xctl submit`) — never bypass the pool with raw `ssh <node> python train.py`. Never kill external colleagues' processes on shared servers, and never hardcode `CUDA_VISIBLE_DEVICES` inside job scripts (`agent.py` injects `CUDA_VISIBLE_DEVICES`, `$XP_GPUS`, `$XP_CPU`, `$XP_WORK`, and `$XP_LOCAL_HOST` automatically).

---

## 1. Mandatory Agent & Session Identity (Zero Anonymous / Manual Drift)

Every job submitted by an AI coding agent MUST carry both the **agent name** (`Antigravity`, `Codex`, `Claude Code`, `OpenCode`, `Cursor`, `Gemini CLI`, `Windsurf`, `Kimi`, etc.) and the **exact conversation/session ID** so the dashboard renders the agent badge and reveals the full session ID on mouse hover.

- **Local MCP (`run_job`)**: pass `agent` and `session_id` (or `issuer="<agent>:<session_id>"`) whenever known.
- **Local CLI (`x-sched run` / `xctl submit`)**: `x-sched` auto-detects native agent env vars (`XSCHED_SESSION_KEY`, `LC_XSCHED_SESSION`, `XSCHED_AGENT` + `XSCHED_SESSION`, `ANTIGRAVITY_CONVERSATION_ID`, `MIRASIM_SESSION_KEY`, `CLAUDE_CODE_SESSION_ID`/`CLAUDECODE`, `CODEX_THREAD_ID`/`CODEX_SESSION_ID`, `OPENCODE_SESSION_ID`/`OPENCODE`, `CURSOR_SESSION_ID`/`CURSOR_TRACE_ID`, `GEMINI_SESSION_ID`).
- **Over SSH or stripped subshells (CRITICAL)**: `ssh` drops custom local session env vars by default, causing remote `xctl submit` to fall back to `Manual`. Use either zero-root automatic SSH forwarding (`SendEnv LC_XSCHED_SESSION` in `~/.ssh/config` + exporting `LC_XSCHED_SESSION="<agent>:<session_id>"` in `~/.zshenv` — accepted by standard OpenSSH `AcceptEnv LANG LC_*`) or stamp identity explicitly:
  ```bash
  # Option A: CLI flags
  x-sched run --agent antigravity --session "$SESSION_ID" --gpu 16G -- python train.py
  xctl submit --name exp1 --issuer "codex:$CODEX_THREAD_ID" --gpu-gib 16 --cmd "python train.py"

  # Option B: Script header (immutable, survives SSH & retries)
  # issuer_session=claude:<session-uuid>

  # Option C: Portable env var
  XSCHED_SESSION_KEY="opencode:$OPENCODE_SESSION_ID" x-sched run --gpu 12G -- python eval.py
  ```
- **Supported canonical prefixes**: `antigravity:<id>`, `codex:<id>`, `claude:<id>` (`Claude Code`), `opencode:<id>` (`OpenCode`), `cursor:<id>`, `gemini:<id>` (`Gemini CLI`), `windsurf:<id>`, `kimi:<id>`.

---

## 2. Prefer MCP Tools Over Shell Scraping

When the `x-sched` MCP server is connected (`x-sched install-agent --claude --codex --cursor --opencode --antigravity`), call these structured tools directly:

| Tool | Purpose |
|---|---|
| `cluster_status` | Live nodes, GPUs, free/booked VRAM, queue summary |
| `run_job` | Submit `cmd` or `script_path` with `workdir`, `code`, `env`, `gpu_gib`, `gpus`, `cpu_only`, `cpu`, `ram_gib`, `after`, `retries`, `line`, `headers`, `agent`, `session_id` |
| `list_jobs` | Running, pending, and recent jobs with receipts + session attribution |
| `why_job` | Exact filter/blocker reason for pending runs + latest attempt/receipt |
| `job_logs` | Tail stdout/stderr logs for local or remote SSH jobs |
| `cancel_job` | Cancel one or more jobs cleanly |
| `add_node` | Probe an SSH server's hardware and join it to the pool |
| `set_gpu_access` | Switch a shared GPU between `on`, `lent` (non-evicting yield), and `off` |

## 3. Zero-Friction CLI Equivalents (JSON-First for Agents)

`x-sched` auto-discovers `~/.xkernel/xctl.json` across terminals (no `source env.sh` needed). Append `--json` when parsing outputs programmatically:

```bash
x-sched status --json
x-sched run --gpu 16G --line myproj --agent codex --session "$SID" -- python train.py
x-sched run --gpu 20G --gpus 2 -- torchrun --nproc_per_node=$XP_GPUS train.py
x-sched run --cpu-only --cpu 16 -- python preprocess.py
x-sched run --sweep "configs/*.yaml" --dry-run -- python train.py --config "{config}"
x-sched ps --json
x-sched why <job-name> --json
x-sched logs <job-name> -n 100
x-sched cancel <job-name>
```

**Environment variables**: a job gets none of your shell, except for the active virtual or conda environment, and on the machine of the Hub old values from the time of `x-sched up`. Pass what it needs with `--env NAME` or `--env NAME=VALUE` (`env: ["NAME"]` in `run_job`). Give only the name of a secret such as `WANDB_API_KEY`, so that its value stays out of the command and the conversation.

**Headers**: what a script says in lines `# name=value` can also be said with `--header name=value` (`headers: {"name": "value"}` in `run_job`), such as `kind=eval` or `est_h=2`. Some clusters reject jobs without certain headers. The answer then names all that is missing. Give true values, and ask the user if you do not know them.

**Where a job runs**: in the current directory and environment (`-C DIR`, or `workdir` in `run_job`, names another directory), on a node that has the directory. Files are not copied. Check the `Runs in:` line or the `runs_in` field of the result. If a job fails with `has no directory`, copy the project to a node, or repeat the command with `--code .` (`code: ["."]` in `run_job`) to send the project with the job. On other nodes it then runs in its own directory of the workspace (`~/workspace/...`), and what it writes stays there: `why_job` shows the directory as `latest_attempt.directory`. For a copy on another machine, submit a `.sh` script with `# outputs=DIRECTORY` and `# home=NODE` (headers in a Python script have no effect), and give each job a directory of its own. If the job's `notes` (in `why_job` and `job_logs`) say that files on the node differ from your copy, the job is running another version of the code: tell the user.

---

## 4. Job Submission Requirements (Agent Contract)

Before calling `run_job` or `x-sched run` / `xctl submit`, satisfy all six rules:

1. **Performance preflight (`x-sched-perf`)**: for any GPU training, multi-benchmark evaluation, or heavy CPU job (`>15 min` or `>=15 GPU-h`), read and apply **`x-sched-perf`** (8-point Train+Eval optimization checklist, Zero-Sync Guard, KV-cache, sharded eval, `x_sched.perf_kit`, and receipts).
2. **Stay portable — omit node/pool pins by default**: let the solver place jobs across all eligible nodes and elastic cloud pools. Only pass `--node`/`--pool` (with `# pin_reason=`) for genuine physical constraints (e.g., restricted local-only data, strict hardware-matched timing, or local checkpoint resume).
3. **Right-size resources from measurements**:
   - Request `--gpu` at `1.2 × measured_peak_vram` (never guess 40 GiB for a 6 GiB model, and never under-declare and cause co-location OOM).
   - Pure CPU stages MUST declare `--cpu-only` / `--gpu-gib 0` and read `$XP_CPU` inside the script (never occupy a GPU slot for preprocessing or aggregation).
   - When changing batch size, sequence length, model size, or KV budget, change the job family prefix so old low-VRAM receipts do not shrink the new reservation.
4. **Declare real DAGs, never fake serial chains**: connect dependent stages (`train -> eval -> merge`) with `--after`; submit independent seeds/folds/shards in parallel (`--sweep` or `xctl submit --array N`).
5. **Local-loopback & env hygiene**: for local `llm-serve` HTTP servers (e.g. vLLM), bind/connect `${XP_LOCAL_HOST:-127.0.0.1}` (avoids WSL2 mirrored-networking `127.0.0.1` loopback RST); respect `$XP_CPU`, `$XP_GPUS`, and `$XP_WORK`.
6. **Monitor without busy-polling**: never run shell `sleep` polling loops. Use `--wait` for short smoke checks (`<5 min`), or check `list_jobs` / `why_job` / `job_logs` on wakeup/events. A job runs once: when it fails, read `why_job` and `job_logs`, fix the cause, and submit it again. Pass `--retries N` (`retries` in `run_job`) only if the script continues from its checkpoint or may safely start over.

---

## 5. Shared-Server Etiquette & Multi-Skill Map

- **Yield without killing**: when a teammate needs a GPU on a shared host, call `set_gpu_access(host, gpu_index, state="lent", note="teammate deadline")` (or `xctl gpu-access <host> <idx> lent`). Active jobs finish cleanly while new placements avoid that card.
- **Related bundled skills**:
  - **`x-sched-perf`** — 8-point Train+Eval compute optimization checklist, `x_sched.perf_kit` primitives, `perf_gate` receipts, and low-GPU-busy triage.
  - **`x-sched-deploy`** — Zero-root Hub/Panel/Agent setup, SSH node onboarding, and `install-agent` wiring for Claude Code, Codex, Cursor, OpenCode, and Antigravity.
