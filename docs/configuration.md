# Configuration Reference

All cluster-specific topology, hostnames, SSH aliases, HMAC keys, and policies live **outside this repository** (for example in `~/.xkernel/`).

## 1. `hub.json`

| Key | Type | Default | Description |
|---|---|---|---|
| `listen` | `str \| list[str]` | `"127.0.0.1:18800"` | Bind address(es) for the Hub HTTP server. |
| `db` | `str` | `"xkernel.db"` | Path to SQLite WAL state database. |
| `archive_dir` | `str` | `""` | Directory for rotated JSONL attempt/event archives. |
| `policy_path` | `str` | `None` | Path to live `policy.json` (`gpu_access`, `line_weights`, `machines`). |
| `keys` | `dict[str, str]` | required | Principal ID → path to HMAC key file (`0600`). |
| `admins` | `list[str]` | `["admin"]` | Principals authorized for submit/cancel/policy/family mutations. |
| `pools_of_host` | `dict[str, str \| list]` | `{}` | Host → storage pool(s), e.g. `{"gpu-node-a": "pool:a800"}`. |
| `host_aliases` | `dict[str, str]` | `{}` | Optional Hub host → policy/panel display name mapping. |
| `control_host` | `str` | `"hub"` | Host name used for control-plane alerts. |
| `colab_relay_pool` | `str` | `"pool:hub"` | Pool that stages code/inputs for elastic cloud/Colab nodes. |
| `line_home` | `dict[str, str]` | `{}` | Project line → home storage pool for portable output sync. |
| `pin_soften` | `dict` | `{}` | Enable smart softening: `{"enabled": true, "debug_max_24h": 2, "debug_max_est_s": 3600, "vram_min_gib": 22.0, "hw_fairness_group": true}`. |
| `solver` | `dict` | `{}` | Override solver parameters: `scoring` (`"legacy"` \| `"cost"`), `over_baseline_s`, `open_card_s`, `empty_opp_weight`, `big_card_opp_s`, `avoid_slot_s`, `prefer_mismatch_frac`, `shared_host_frac`, `prime_hosts`, `host_baseline`, `cpu_control_hosts`, `cpu_low_ram_gib`, `big_card_gib`, `foreign_util_penalty`, etc. |
| `solver_shadow` | `str` | `""` | Optional alternate scoring mode (`"cost"` or `"legacy"`) evaluated in shadow each round without affecting live dispatch; diffs log `SOLVER_SHADOW_DIFF` and counters are exposed at `GET /v1/metrics`. |
| `slot_overrides` | `dict` | `{}` | Per-slot caps, e.g. `{"gpu-node-b/4": {"vram": 20, "resumable_only": true}}`. |

## 2. `agent.json`

| Key | Type | Default | Description |
|---|---|---|---|
| `host`, `id` | `str` | required | Node identity matching Hub `keys`. |
| `hub` | `str` | required | Hub HTTP URL (typically localhost via SSH reverse tunnel). |
| `key_file` | `str` | required | Path to node HMAC key file. |
| `root`, `work` | `str` | required | Agent state directory and job workspace root (`$XP_WORK`). |
| `pool` | `str` | required | Local storage pool ID. |
| `slot_mode` | `str` | `"owned"` | `"owned"`, `"shared"`, or `"reserve"`. |
| `gpu_source` | `str` | `"nvidia-smi:"` | Telemetry source (`"nvidia-smi:"`, `"statusfile:/path"`, or `""` for virtual reserve hosts). |
| `telemetry_statusfile` | `str` | `""` | Optional read-only GPU telemetry JSON (reports util/VRAM without altering `acquirable` state). |
| `disk_path`, `disk_min_gb` | `str`, `float` | `"/"`, `20` | Primary disk floor; pauses new jobs when free space drops below threshold. |
| `extra_disk_floors` | `dict[str, float]` | `{}` | Additional mount floors, e.g. `{"/home": 30}` when `disk_path` is `"/data"`. |
| `auto_update` | `bool` | `true` | Automatically pull updated `agent.py` from Hub when `agent_sha` changes (never interrupts running jobs). |

## 3. `dashboard.json` (Optional Panel Config)

Passed via `--dash-config` to `x-sched panel`: defines `order` (machine card order), `machines` (display labels, GPU counts, subtitles), and `lines` (`id`, `name`, `dark`, `light`, `prefixes`). Bundled `i18n.json` is merged automatically when `i18n` is omitted.

See [`examples/single-machine/`](../examples/single-machine/) and [`examples/multi-node-lab/`](../examples/multi-node-lab/) for complete templates.
