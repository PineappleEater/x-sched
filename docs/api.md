# Hub HTTP API Reference

The Hub serves a JSON HTTP/1.1 API (`x_sched/kernel/hub_http.py`), listening on `127.0.0.1:18800` by default.

## Authentication (HMAC-SHA256)

Every endpoint except the loopback-only read probes (`/v1/health` and loopback `GET /v1/drive/leases`) requires three request headers signed with a shared secret key file (`hub.json -> keys[<principal>]`):

- `X-XK-Id`: Principal identifier (for example `admin`, `panel`, or a compute host name such as `gpu01`).
- `X-XK-Ts`: Unix timestamp in seconds (`repr(time.time())`). Requests with clock skew exceeding `max_skew_s` (default `300` seconds) are rejected with `401`.
- `X-XK-Sig`: Lowercase hex `HMAC-SHA256(key, payload)` where `payload` is:

```text
<METHOD>\n<PATH_WITH_QUERY>\n<X-XK-Ts>\n<SHA256_HEX(RAW_BODY)>
```

The Hub signs every reply to an authenticated request in `X-XK-Reply-Sig`: lowercase hex `HMAC-SHA256(key, payload)` with the caller's key, where `payload` is:

```text
reply\n<X-XK-Sig of the request>\n<HTTP status>\n<SHA256_HEX(RAW_BODY)>
```

Clients must check it before using a reply. Any local account can listen on the Hub's port while the Hub or its SSH tunnel is down, and an agent runs what its Hub tells it to. The bundled agent, CLI, MCP server and dashboard reject replies without a valid signature.

The names in `hub.json -> admins` (default `["admin", "panel"]`) may make every request. A node may poll and report telemetry for itself, take and report the items of a job, use the write leases for cloud storage, fetch code, and read everything else. It may not change jobs, the policy or artifacts (`403`).

An error has the reason in `error`. Its status is `400` if the request makes no sense, `401` without a valid signature, `403` if the caller may not do this, and `404` if there is no such address, or no job for `GET /v1/task/NAME`. Other requests about an unknown job answer `400`, and `GET /v1/why/NAME` answers `200` with an `error`. The body of a request has to be a JSON object.

---

## Health and Observability

### `GET /v1/health`

Loopback-only (`127.0.0.1` or `::1`), no HMAC headers required. Verifies Hub main-loop liveness.

- Returns `200` when `loop_age_s <= max(30, 5 * round_s)`, else `503`.
- Response fields:
  ```json
  {
    "ok": true,
    "loop_age_s": 0.42,
    "max_age_s": 30.0,
    "pid": 12345,
    "agent_sha": "a1b2c3...",
    "hosts": 3,
    "running_total": 5,
    "running_by_host": {"workstation": 1, "gpu01": 4}
  }
  ```

### `GET /v1/snapshot`

Returns the latest published Hub view (read-only cache updated after each solver round): hosts, slots, tasks, active attempts, queue explanations, alerts, `fam_eta`, `solve_ms`, `decisions`, and `waste`.

`alerts` has the notifications of the last 24 hours, the newest first and at most 100: `id`, `ts`, `kind`, `level` (`info`, `warn` or `crit`), `msg`, `line` and `host`.

### `GET /v1/metrics`

Returns runtime scheduler metrics including rolling shadow-solver comparison counters (`x_sched/kernel/hub_metrics.py`):

```json
{
  "ts": 1733700000.123,
  "solve_ms": 1.42,
  "decisions": 3,
  "solver_shadow": {
    "enabled": true,
    "active_scoring": "legacy",
    "shadow_scoring": "cost",
    "rounds": 1200,
    "diff_rounds": 44,
    "error_rounds": 0,
    "diff_rate": 0.0367,
    "active_ms_sum": 1656.0,
    "shadow_ms_sum": 1692.0,
    "active_ms_avg": 1.38,
    "shadow_ms_avg": 1.41,
    "recent_diffs": []
  },
  "waste": {}
}
```

### `GET /v1/why/<task>[?unpin=1]`

Runs `solver.explain()` on the current `Snapshot` plus Hub-side metadata (waiting dependencies, sync waits, artifact replica pools, VRAM escalation/calibration notes, auto-excluded hosts, portable/dispatch blocks, anti-starvation slot reservations, and Colab auto-eligibility reasons). Passing `?unpin=1` evaluates which currently idle hosts would fit the task if its pool/host pins were removed.

### `GET /v1/task/<task>`

Returns `{task, items, attempts, output_locations}` for a single task (`404` if unknown/archived).

### `GET /v1/attempts[?since=<unix_ts>]`

Returns all active attempts (`starting` / `running`) plus attempts finished at or after `since`.

### `GET /v1/telemetry`

Returns `{now, hosts}` with latest per-host telemetry payloads reported by agents.

### `GET /v1/eta[?family=<prefix>]`

Returns per-family runtime and queue ETA summaries from the latest view.

### `GET /v1/advice`

Returns Hub-generated efficiency and scheduling advice (idle pools, pin bottlenecks, calibration summaries).

---

## Job Lifecycle and Queue Mutations (Admin Only)

All admin `POST` endpoints accept an optional top-level `"actor"` string recorded in Hub audit logs.

### `POST /v1/submit`

Submits one or more task specifications.

Request body:

```json
{
  "actor": "alice",
  "tasks": [
    {
      "name": "train-vit-s0",
      "script": "#!/usr/bin/env bash\n# gpu_gib=16\n# gpus=2\n# cpu=8\npython3 train.py\n",
      "header": {"line": "vision", "kind": "train-large"}
    }
  ]
}
```

Response: `{"accepted": ["train-vit-s0"], "rejected": {}, "warnings": {}}`.

- Task names must match `[\w.@+-]{1,160}`.
- The Hub checks the reasons of pins, as the active `policy_profile` says. The performance gate and gates of your own are asked by the commands and the MCP server before they send a job. A program that posts here itself has to ask them itself.

### `POST /v1/cancel`

Cancels a task and pushes `kill` commands to any live attempts.

- Request: `{"task": "<task_id>", "actor": "alice"}`
- Response: `{"task": "<task_id>", "state": "cancelled"}` (returns existing state if already terminal).

### `POST /v1/retry`

Re-queues a task from `failed`, `cancelled`, `outputs_missing`, or `done` (when post-sync outputs are marked `outputs_missing`). A `pending` task is accepted if nodes have been ruled out for it, for example because a module was missing there. Resets retry counters, clears host auto-exclusions, restores `pools0`, and resets unfinished TaskArray items to `todo`.

- Request: `{"task": "<task_id>", "actor": "alice"}`
- Response: `{"task": "<task_id>", "state": "pending", ...}`. A `note` says so if the task runs code that was sent with it, and not the files as they are now.

### `POST /v1/update`

Updates mutable fields (`priority`, `max_workers`, `max_retries`, `gpu_gib`, `host_mem_gib`, `pools`, `prefer`, etc.) on a non-terminal task.

- Request: `{"task": "<task_id>", "fields": {"priority": 2}}`
- Response: `{"task": "<task_id>", "state": "...", "updated": true}`

### `POST /v1/family`

Inspects or mutates per-family circuit-breaker holds and Colab failure blocks.

- Request: `{"family": "<family>", "action": "list|hold|resume|colab-reset", "reason": "...", "kind": "perf|manual"}`
- Response: current holds (`{"holds": {...}}`) or reset status.

---

## Policy, Staging, and Portability

Every key may read the policy and fetch code. Only admins may change something.

### `GET /v1/policy` and `POST /v1/policy`

- `GET /v1/policy` returns the active `policy.json` document (card `gpu_access`, `line_weights`, `machines`, `revision`, and `colab` settings).
- `POST /v1/policy` applies atomic policy updates and persists `policy.json`:
  - `{"patch": {"cards": {"gpu01/0": {"state": "lent", "note": "colleague"}}, "lines": {"vision": {"weight": 2.0}}}}`
  - `{"line_weights": {"vision": 2.0}}`
  - `{"max_cards": {"gpu01": 4}, "max_cards_meta": {"gpu01": {"owner": "alice", "reason": "...", "expires": "2026-12-20T00:00:00Z"}}}`

### `POST /v1/stage`

Manages artifact registration, cross-pool staging, and unregistration:

- Register: `{"register": {"id": "imagenet-v1", "path": "/data/imagenet", "pool": "pool:a800", "privacy_tier": "normal"}}`
- Copy: `{"copy": {"id": "imagenet-v1", "src": "pool:a800", "dst": "pool:h200"}}`
- Unregister: `{"unregister": {"id": "imagenet-v1", "pool": "pool:h200"}}` (refuses removing the last replica used by active tasks).

### `POST /v1/portable`

Controls portable execution features:

- `{"rollout": "all"}` or `{"rollout": ["prefix-"]}` — enable portable unpinning for matching prefixes.
- `{"revert": "<prefix>"}` — revert portable unpinning.
- `{"env_register": {"tag": "torch24", "pool": "pool:a800", "path": "/opt/envs/torch24", "sha": "..."}}`
- `{"env_build": {"tag": "torch24", "pool": "pool:h200"}}`
- `{"register_work": [{"aid": "work-static:vision:ckpt", "rels": [...], "sealed": false}]}`
- `{"backfill": "<pool>"}` — trigger output sync backfill.

### `POST /v1/code` and `GET /v1/code/<sha256>`

- `POST /v1/code` (admin): uploads base64-encoded gzipped tarball `{"sha": "<64-hex>", "data": "<b64>"}`.
- `GET /v1/code/<sha256>` (any authenticated principal): downloads raw `.tgz` bytes for agent launch.

---

## TaskArray Item Leasing

### `GET /v1/items/<task>?worker=<attempt_id>`

Leases the next `todo` item index to an active worker attempt.

- Response when an item is available: `{"item": 17}`
- Response when empty or draining: `{"item": null, "drain": false}` (or `drain: true` when the worker should exit).

### `POST /v1/items/<task>/<index>`

Reports completion of a leased item.

- Request: `{"worker": "<attempt_id>", "rc": 0, "elapsed": 4.2}`
- Response: `{"item": 17, "state": "done"}` (non-zero `rc` retries up to `max_retries` before marking `failed`).

---

## Cloud Storage Write-Lease Coordination

### `GET /v1/drive/leases`

Returns active write leases and global/per-host rate-limit backoff state (`x_sched/kernel/hub_drive.py`). Allowed without HMAC on loopback (`127.0.0.1` / `::1`) or with HMAC from any authenticated principal.

```json
{
  "ok": true,
  "max_slots": 2,
  "used": 1,
  "holders": [
    {"id": "lease-1", "holder": "relay:pool:a800", "line": "vision", "host": "gpu01", "what": "sync", "age_s": 12.4, "ttl_s": 587.6}
  ],
  "backoff_until": 0.0,
  "backoff_remaining_s": 0.0,
  "host_backoffs": {}
}
```

### `POST /v1/drive/lease`

Acquires, renews, releases, or triggers rate-limit backoff on cloud storage write slots:

- `{"action": "acquire", "holder": "...", "host": "gpu01", "line": "vision", "what": "archive", "ttl_s": 600}`
- `{"action": "release", "id": "<lease_id>"}`
- `{"action": "backoff", "scope": "global|host", "host": "gpu01", "reason": "429 rate limit", "wait_s": 600}`
- `{"action": "status"}`

---

## Agent Protocol Endpoints

### `POST /v1/poll`

Host long-poll heartbeat (`who == host` or admin). Reports slot telemetry, active attempt states, and disk/RAM/NAS health; blocks up to `min(wait, 25.0)` seconds until commands arrive.

- Response: `{"cmds": [...], "agent_sha": "<sha256>", "policy_overrides": {...}, "now": 1733700000.0}`

### `POST /v1/telemetry`

Pushes 1-second fast GPU/CPU telemetry frames from a host (`who == host` or admin).

### `GET /v1/agent`

Serves the standalone `x_sched/kernel/agent.py` source file (MIME `text/x-python`) used by agents for SHA-verified self-updates.
