"""Zero-dependency synthetic research lab backend for `compute-scheduler demo` / `panel --demo`.

Produces a realistic 4-node heterogeneous lab cluster (workstation RTX 5090, 8x A800 server,
2x H200 server, and on-demand cloud L4/A100 pool) with animated live GPU/CPU telemetry,
multi-line jobs, queue dependencies, alerts, historical trends/Gantt data, and interactive
in-memory policy editing — no hardware, SSH, or credentials required.
"""
from __future__ import annotations

import copy
import math
import time


def demo_dash_config(i18n):
    return {
        "version": 2,
        "order": ["workstation", "gpu-node-a", "gpu-node-b", "cloud-pool"],
        "roles": {
            "local": "workstation",
            "shared_queue": "gpu-node-a",
            "booked_large": "gpu-node-b",
            "ephemeral": "cloud-pool",
        },
        "lines": [
            {"id": "vision", "name": "Vision", "dark": "#3987e5", "light": "#2a78d6", "prefixes": ["vis-", "vit-"]},
            {"id": "nlp", "name": "NLP & Agents", "dark": "#d95926", "light": "#eb6834", "prefixes": ["llm-", "sft-"]},
            {"id": "bio", "name": "Bio-Sensing", "dark": "#199e70", "light": "#1baf7a", "prefixes": ["bio-", "ecg-"]},
            {"id": "systems", "name": "Systems", "dark": "#c98500", "light": "#eda100", "prefixes": ["sys-", "bench-"]},
            {"id": "other", "name": "Other", "dark": "#8a8f99", "light": "#6b7280", "prefixes": []},
        ],
        "machines": {
            "workstation": {
                "name": "Lab Workstation",
                "label": "Lab Workstation (Local)",
                "subtitle": "1× RTX 5090 32G · 32 cores · 128 GB RAM",
                "gpu_count": 1,
                "allowed_gpus": ["0"],
                "cpu_total": 32,
                "own_whole": True,
            },
            "gpu-node-a": {
                "name": "Shared A800 Node",
                "label": "Shared A800 Cluster",
                "subtitle": "8× A800 80G · 128 cores · 1 TB RAM",
                "gpu_count": 8,
                "allowed_gpus": ["0", "1", "2", "3", "4", "5", "6", "7"],
                "cpu_total": 128,
                "own_whole": False,
            },
            "gpu-node-b": {
                "name": "H200 Compute Node",
                "label": "H200 Large-VRAM Node",
                "subtitle": "2× H200 141G · 96 cores · 512 GB RAM",
                "gpu_count": 2,
                "allowed_gpus": ["0", "1"],
                "cpu_total": 96,
                "own_whole": False,
            },
            "cloud-pool": {
                "name": "On-Demand Cloud",
                "label": "Elastic Cloud GPUs",
                "subtitle": "2× L4 24G + 1× A100 40G (auto-acquire)",
                "gpu_count": 3,
                "allowed_gpus": ["0", "1", "2"],
                "cpu_total": 32,
                "own_whole": True,
            },
        },
        "i18n": i18n,
    }


def demo_policy_template(cfg):
    ga, pmach, params, presets = {}, {}, {}, {}
    role_of = {v: k for k, v in (cfg.get("roles") or {}).items()}
    bases = {"workstation": 1, "gpu-node-a": 4, "gpu-node-b": 2, "cloud-pool": 2}
    notes = {
        "workstation": "Owned · Local RTX 5090 workstation",
        "gpu-node-a": "Shared · 8× A800 (4 base cards, yield excess above 75%)",
        "gpu-node-b": "Shared · 2× H200 141G (large-VRAM priority)",
        "cloud-pool": "Elastic · On-demand L4 / A100 cloud GPUs",
    }
    caps = {"workstation": 30, "gpu-node-a": 78, "gpu-node-b": 138, "cloud-pool": 22}
    for m, mc in (cfg.get("machines") or {}).items():
        n = int(mc.get("gpu_count", 1))
        g_acc = {str(i): {"state": "use", "note": "", "since": None, "by": "demo"} for i in range(n)}
        if m == "gpu-node-a" and n >= 8:
            g_acc["7"] = {"state": "lent", "note": "Shared with teammate until 22:00", "since": None, "by": "demo"}
        g_prio = {str(i): 5 for i in range(n)}
        if m != "cloud-pool":
            ga[m] = g_acc
        mode = "激进" if m == "workstation" else "正常"
        pmach[m] = {"mode": mode, "gpu_priority": g_prio, "max_cards": None, "note": notes.get(m, ""), "base_cards": bases.get(m, 1)}
        params[m] = {
            "mode": mode, "role": role_of.get(m, "shared_queue"), "gpu_cap_gib": caps.get(m, 24),
            "gpu_margin_gib": 0.5, "near_empty": True, "idle_mem_gib": 2, "idle_util_pct": 10,
            "idle_seconds": 600, "cpu_cap": mc.get("cpu_total", 32), "cpu_hard_max": mc.get("cpu_total", 32),
            "cpu_base": min(16, mc.get("cpu_total", 32)), "cpu_margin": 2, "cpu_absolute_cap": mc.get("cpu_total", 32),
            "start_gap_s": 3, "stack_max": 0, "max_cards": None, "excess_resumable_only": True,
            "stack_ours": True, "share_util_pct": 50 if m != "workstation" else 80,
            "gpu_priority": g_prio, "gpu_access": g_acc, "exclusive_allowed": True,
            "base_cards": bases.get(m, 1), "yield_mem_frac": 0.75 if m == "gpu-node-a" else None,
            "note": notes.get(m, ""),
        }
        presets[m] = {"收敛": {"share_util_pct": 30}, "正常": {"share_util_pct": 50}, "激进": {"share_util_pct": 80}}
    return {
        "policy": {
            "revision": 12,
            "updated": time.strftime("%F %T"),
            "gpu_access": ga,
            "line_weights": {"vision": 1.0, "nlp": 1.2, "bio": 1.0, "systems": 0.8},
            "machines": pmach,
            "yield_mem_frac": 0.75,
        },
        "parameters": params,
        "presets": presets,
        "booking": {"account_cards": 6, "max_hours": 8},
        "locked": [
            {"label": "Sealed datasets", "value": "never leave host"},
            {"label": "Host OOM guard", "value": "sacrifices CPU jobs before GPU runs"},
        ],
        "sources": [{"label": "Live Policy", "path": "demo://in-memory-policy.json"}],
        "enabled": True,
    }


class DemoHub:
    """In-memory synthetic Hub implementing the exact Hub GET/POST contract used by panel/server.py."""

    url = "demo://synthetic-lab"

    def __init__(self, t0=None):
        self.t0 = t0 or time.time()
        self.policy = {
            "revision": 12,
            "updated": time.strftime("%F %T"),
            "gpu_access": {
                "workstation": {"0": {"state": "use", "note": "", "by": "demo"}},
                "gpu-node-a": {
                    **{str(i): {"state": "use", "note": "", "by": "demo"} for i in range(7)},
                    "7": {"state": "lent", "note": "Shared with teammate until 22:00", "by": "demo"},
                },
                "gpu-node-b": {
                    "0": {"state": "use", "note": "", "by": "demo"},
                    "1": {"state": "use", "note": "", "by": "demo"},
                },
            },
            "line_weights": {"vision": 1.0, "nlp": 1.2, "bio": 1.0, "systems": 0.8},
            "paid": {"balance_cu": 284.5},
        }
        self._wave = 0

    def _slots(self):
        ga = self.policy.get("gpu_access") or {}
        def eff(h, i, default="up"):
            st = ((ga.get(h) or {}).get(str(i)) or {}).get("state", "use")
            return default if st == "use" else "down"

        slots = {
            "workstation/0": dict(host="workstation", index="0", tier="32g", vram=30.0, state=eff("workstation", 0), idle_since=None),
            "workstation/cpu": dict(host="workstation", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "gpu-node-a/cpu": dict(host="gpu-node-a", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "gpu-node-b/0": dict(host="gpu-node-b", index="0", tier="141g", vram=138.0, state=eff("gpu-node-b", 0), idle_since=None),
            "gpu-node-b/1": dict(host="gpu-node-b", index="1", tier="141g", vram=138.0, state=eff("gpu-node-b", 1), idle_since=self.t0 - 1800),
            "gpu-node-b/cpu": dict(host="gpu-node-b", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "cloud-pool/0": dict(host="cloud-pool", index="0", tier="l4", vram=22.0, state="up", util=0.81, used_gib=14.6, idle_since=None),
            "cloud-pool/1": dict(host="cloud-pool", index="1", tier="l4", vram=22.0, state="acquirable", idle_since=self.t0 - 3600),
            "cloud-pool/2": dict(host="cloud-pool", index="2", tier="a100", vram=38.0, state="acquirable", idle_since=self.t0 - 3600),
        }
        for i in range(8):
            slots[f"gpu-node-a/{i}"] = dict(
                host="gpu-node-a", index=str(i), tier="80g", vram=78.0,
                state=eff("gpu-node-a", i), idle_since=(self.t0 - 2100 if i == 6 else None),
            )
        return slots

    def _snapshot(self, now):
        dt = max(0.0, now - self.t0)
        p_done = lambda base, tot, rate: min(tot, int(base + dt * rate))
        tasks = {
            "vis-vit-large-f0": dict(state="running", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 2400, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[]),
            "vis-vit-large-f1": dict(state="running", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 2350, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[]),
            "vis-vit-large-f2": dict(state="running", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 2200, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[]),
            "nlp-qwen14b-sft-seed1": dict(state="running", line="nlp", priority=2, gpu_gib=96.0, cpu=12, submit_ts=now - 3100, est_s=5400, family="nlp-qwen14b-sft", card="agent-sft", ram_gib=64.0, after=[]),
            "nlp-eval-val-v4": dict(state="running", line="nlp", priority=4, gpu_gib=18.0, cpu=6, submit_ts=now - 900, est_s=1800, family="nlp-eval-val", card="agent-sft", ram_gib=24.0, after=[]),
            "bio-ecg-packed-k12": dict(state="running", line="bio", priority=3, gpu_gib=36.0, cpu=8, submit_ts=now - 1700, est_s=2700, family="bio-ecg-packed", card="bio-pretrain", ram_gib=28.0, after=[]),
            "bio-wavelet-decode": dict(state="running", line="bio", priority=5, gpu_gib=0.0, cpu=16, submit_ts=now - 840, est_s=1500, family="bio-wavelet-decode", card="bio-pretrain", ram_gib=40.0, after=[]),
            "sys-triton-bench-f0": dict(state="running", line="systems", priority=4, gpu_gib=14.0, cpu=4, submit_ts=now - 1100, est_s=1800, family="sys-triton-bench", card="kernel-perf", ram_gib=16.0, after=[]),
            "vis-vit-large-f3": dict(state="pending", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 600, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[], why="waiting for balanced tier slot"),
            "nlp-qwen14b-eval-agg": dict(state="pending", line="nlp", priority=2, gpu_gib=20.0, cpu=6, submit_ts=now - 1200, est_s=900, family="nlp-qwen14b-eval", card="agent-sft", ram_gib=24.0, after=["nlp-qwen14b-sft-seed1"]),
            "bio-ecg-summary": dict(state="pending", line="bio", priority=5, gpu_gib=0.0, cpu=8, submit_ts=now - 700, est_s=600, family="bio-ecg-summary", card="bio-pretrain", ram_gib=16.0, after=["bio-ecg-packed-k12", "bio-wavelet-decode"]),
        }
        attempts = {
            "nlp-eval-val-v4~1": dict(task="nlp-eval-val-v4", host="workstation", slot="workstation/0", state="running", started_ts=now - 880, dispatched_ts=now - 900, booked=dict(vram=18.2, ram=20.0, cpu=6.0), goodput=dict(eff=0.94, mfu=0.41, n=1)),
            "vis-vit-large-f0~1": dict(task="vis-vit-large-f0", host="gpu-node-a", slot="gpu-node-a/0", state="running", started_ts=now - 2380, dispatched_ts=now - 2400, booked=dict(vram=24.5, ram=28.0, cpu=8.0), goodput=dict(eff=0.97, mfu=0.48, n=1)),
            "vis-vit-large-f1~1": dict(task="vis-vit-large-f1", host="gpu-node-a", slot="gpu-node-a/1", state="running", started_ts=now - 2330, dispatched_ts=now - 2350, booked=dict(vram=24.1, ram=27.5, cpu=8.0), goodput=dict(eff=0.96, mfu=0.47, n=1)),
            "vis-vit-large-f2~1": dict(task="vis-vit-large-f2", host="gpu-node-a", slot="gpu-node-a/2", state="running", started_ts=now - 2180, dispatched_ts=now - 2200, booked=dict(vram=24.3, ram=28.1, cpu=8.0), goodput=dict(eff=0.95, mfu=0.47, n=1)),
            "bio-ecg-packed-k12~1": dict(task="bio-ecg-packed-k12", host="gpu-node-a", slot="gpu-node-a/3", state="running", started_ts=now - 1680, dispatched_ts=now - 1700, booked=dict(vram=36.8, ram=24.0, cpu=8.0), goodput=dict(eff=0.99, mfu=0.52, n=1)),
            "bio-wavelet-decode~1": dict(task="bio-wavelet-decode", host="gpu-node-a", slot="gpu-node-a/cpu", state="running", started_ts=now - 820, dispatched_ts=now - 840, booked=dict(vram=0.0, ram=34.0, cpu=16.0)),
            "nlp-qwen14b-sft-seed1~1": dict(task="nlp-qwen14b-sft-seed1", host="gpu-node-b", slot="gpu-node-b/0", state="running", started_ts=now - 3080, dispatched_ts=now - 3100, booked=dict(vram=94.6, ram=52.0, cpu=12.0), goodput=dict(eff=0.98, mfu=0.55, n=1)),
            "sys-triton-bench-f0~1": dict(task="sys-triton-bench-f0", host="cloud-pool", slot="cloud-pool/0", state="running", started_ts=now - 1080, dispatched_ts=now - 1100, booked=dict(vram=14.6, ram=12.0, cpu=4.0), goodput=dict(eff=0.92, n=1)),
        }
        hosts = {
            "workstation": dict(pool="pool:local", last=now - 1.2, stale=False, paused=False, caps=["bwrap"], ram=128.0, load1m=6.4),
            "gpu-node-a": dict(pool="pool:a800", last=now - 0.8, stale=False, paused=False, caps=["bwrap"], ram=1024.0, load1m=38.2),
            "gpu-node-b": dict(pool="pool:h200", last=now - 1.1, stale=False, paused=False, caps=["bwrap"], ram=512.0, load1m=14.6),
            "cloud-pool": dict(pool="pool:drive", last=now - 2.0, stale=False, paused=False, caps=["colab"], ram=0.0, load1m=3.1),
        }
        alerts = [
            dict(id="demo-h200-idle", kind="idle_hint", line="nlp", host="gpu-node-b", level="info", ts=now - 900,
                 msg="gpu-node-b/1 (H200 141G) has been idle for 30m — ready for large-VRAM training or multi-seed fan-out."),
        ]
        progress = {
            "nlp-eval-val-v4": dict(done=p_done(620, 1000, 0.4), total=1000, stage="eval", ts=now, t0=now - 880),
            "vis-vit-large-f0": dict(done=p_done(1420, 2000, 0.5), total=2000, stage="epoch 14/20", ts=now, t0=now - 2380),
            "vis-vit-large-f1": dict(done=p_done(1380, 2000, 0.5), total=2000, stage="epoch 13/20", ts=now, t0=now - 2330),
            "vis-vit-large-f2": dict(done=p_done(1290, 2000, 0.5), total=2000, stage="epoch 12/20", ts=now, t0=now - 2180),
            "bio-ecg-packed-k12": dict(done=p_done(810, 1200, 0.4), total=1200, stage="packed 12 runs", ts=now, t0=now - 1680),
            "nlp-qwen14b-sft-seed1": dict(done=p_done(1640, 2400, 0.45), total=2400, stage="sft step", ts=now, t0=now - 3080),
        }
        return dict(
            ts=now, solve_ms=0.142, decisions=0, tasks=tasks, attempts=attempts,
            hosts=hosts, slots=self._slots(), alerts=alerts, policy_revision=self.policy["revision"],
            waste=dict(
                t0=now - 43200, t1=now, refs=6,
                total=dict(gpu_h=118.4, fail_h=0.6, cancel_h=0.4, stack_h=0.3, waste_h=1.3, stacked_h=4.2, stack_cov_h=4.2),
                families=[
                    dict(family="vis-vit-large", line="vision", attempts=5, gpu_h=44.2, fail_h=0.4, cancel_h=0.0, stack_h=0.1, waste_h=0.5, eff=0.96, mfu=0.48),
                    dict(family="nlp-qwen14b-sft", line="nlp", attempts=3, gpu_h=48.6, fail_h=0.2, cancel_h=0.4, stack_h=0.0, waste_h=0.6, eff=0.98, mfu=0.55),
                    dict(family="bio-ecg-packed", line="bio", attempts=4, gpu_h=25.6, fail_h=0.0, cancel_h=0.0, stack_h=0.2, waste_h=0.2, eff=0.99, mfu=0.52),
                ],
            ),
            _progress=progress,
        )

    def _telemetry(self, now):
        w = math.sin(now / 19.0) * 4.0
        w2 = math.cos(now / 27.0) * 5.0
        snap = self._snapshot(now)
        prog = snap["_progress"]
        return {
            "workstation": {
                "ts": now, "own_whole": True, "cpu_busy_pct": round(28.0 + w, 1), "cpu_cores": 32,
                "cpu_own_cores": 5.8, "load1": round(6.2 + w * 0.2, 2), "mem_total_gb": 128.0, "mem_avail_gb": 84.5,
                "progress": {"nlp-eval-val-v4": prog["nlp-eval-val-v4"]},
                "gpus": [{"i": "0", "name": "NVIDIA GeForce RTX 5090", "used": 18640, "total": 32607, "util": round(84 + w, 1), "temp": 64}],
            },
            "gpu-node-a": {
                "ts": now, "own_whole": False, "cpu_busy_pct": round(42.0 + w2, 1), "cpu_cores": 128,
                "cpu_own_cores": 46.5, "load1": round(38.0 + w2, 2), "mem_total_gb": 1024.0, "mem_avail_gb": 612.0,
                "progress": {k: prog[k] for k in ("vis-vit-large-f0", "vis-vit-large-f1", "vis-vit-large-f2", "bio-ecg-packed-k12")},
                "gproc": {
                    "0": {"exact": True, "own_mib": 25100}, "1": {"exact": True, "own_mib": 24700},
                    "2": {"exact": True, "own_mib": 24900}, "3": {"exact": True, "own_mib": 37600},
                    "4": {"exact": True, "own_mib": 0}, "5": {"exact": True, "own_mib": 0},
                    "6": {"exact": True, "own_mib": 0}, "7": {"exact": True, "own_mib": 0},
                },
                "gpus": [
                    {"i": "0", "name": "NVIDIA A800-SXM4-80GB", "used": 25100, "total": 81920, "util": round(91 + w * 0.5, 1), "temp": 62},
                    {"i": "1", "name": "NVIDIA A800-SXM4-80GB", "used": 24700, "total": 81920, "util": round(89 + w2 * 0.5, 1), "temp": 61},
                    {"i": "2", "name": "NVIDIA A800-SXM4-80GB", "used": 24900, "total": 81920, "util": round(92 - w * 0.4, 1), "temp": 63},
                    {"i": "3", "name": "NVIDIA A800-SXM4-80GB", "used": 37600, "total": 81920, "util": round(95 + w * 0.3, 1), "temp": 66},
                    {"i": "4", "name": "NVIDIA A800-SXM4-80GB", "used": 44200, "total": 81920, "util": round(76 + w2, 1), "temp": 59},
                    {"i": "5", "name": "NVIDIA A800-SXM4-80GB", "used": 38900, "total": 81920, "util": round(68 - w, 1), "temp": 56},
                    {"i": "6", "name": "NVIDIA A800-SXM4-80GB", "used": 420, "total": 81920, "util": 0.0, "temp": 34},
                    {"i": "7", "name": "NVIDIA A800-SXM4-80GB", "used": 61200, "total": 81920, "util": 88.0, "temp": 65},
                ],
            },
            "gpu-node-b": {
                "ts": now, "own_whole": False, "cpu_busy_pct": round(24.0 + w * 0.5, 1), "cpu_cores": 96,
                "cpu_own_cores": 12.2, "load1": round(14.5 + w * 0.3, 2), "mem_total_gb": 512.0, "mem_avail_gb": 398.0,
                "progress": {"nlp-qwen14b-sft-seed1": prog["nlp-qwen14b-sft-seed1"]},
                "gproc": {"0": {"exact": True, "own_mib": 96870}, "1": {"exact": True, "own_mib": 0}},
                "gpus": [
                    {"i": "0", "name": "NVIDIA H200 NVL", "used": 96870, "total": 143771, "util": round(96 + w * 0.3, 1), "temp": 67},
                    {"i": "1", "name": "NVIDIA H200 NVL", "used": 512, "total": 143771, "util": 0.0, "temp": 33},
                ],
            },
            "cloud-pool": {
                "ts": now, "own_whole": True, "cpu_busy_pct": 22.0, "cpu_cores": 32,
                "mem_total_gb": 64.0, "mem_avail_gb": 48.0,
                "gpus": [{"i": "0", "name": "Colab-L4", "used": 14950, "total": 23040, "util": round(81 + w2 * 0.6, 1), "temp": 55}],
            },
        }

    def get(self, path, timeout=20.0):
        now = time.time()
        if path == "/v1/snapshot":
            s = self._snapshot(now)
            s.pop("_progress", None)
            return s
        if path == "/v1/telemetry":
            return {"now": now, "hosts": self._telemetry(now)}
        if path == "/v1/policy":
            return copy.deepcopy(self.policy)
        return {}

    def post(self, path, obj):
        if path != "/v1/policy":
            return 404, {"error": "demo only supports /v1/policy"}
        patch = (obj or {}).get("patch") or {}
        if isinstance(patch.get("lines"), dict):
            for k, v in patch["lines"].items():
                if isinstance(v, dict) and "weight" in v:
                    self.policy.setdefault("line_weights", {})[k] = float(v["weight"])
        if isinstance(patch.get("cards"), dict):
            for sid, c in patch["cards"].items():
                if "/" in sid and isinstance(c, dict):
                    h, idx = sid.split("/", 1)
                    st = {"lend": "lent"}.get(c.get("state"), c.get("state", "use"))
                    self.policy.setdefault("gpu_access", {}).setdefault(h, {})[str(idx)] = {
                        "state": st, "note": str(c.get("note") or ""), "since": time.strftime("%F %T"), "by": "demo-user",
                    }
        self.policy["revision"] = int(self.policy.get("revision", 0)) + 1
        self.policy["updated"] = time.strftime("%F %T")
        return 200, {"revision": self.policy["revision"]}


def seed_demo_history(st, minutes=360):
    """Pre-fill realistic historical frames & KPI rows so Trends and Timeline render rich curves immediately."""
    now = time.time()
    hub = st.hub
    st.policy = hub.get("/v1/policy")
    base_snap = hub.get("/v1/snapshot")
    base_tele = hub.get("/v1/telemetry")["hosts"]
    # Seed 6 hours of 1-minute history + 30 minutes of 10-second ring buffer
    with st.hist.lock:
        for m in range(minutes, 0, -1):
            t = int((now - m * 60) // 60) * 60
            tele = hub._telemetry(t)
            live, frames = st.ad.machines(base_snap, tele, st.policy, t)
            for h, fr in frames.items():
                fr = dict(fr, ts=t)
                st.hist.db.execute("INSERT OR REPLACE INTO frame VALUES (?,?,?)", (h, t, __import__("json").dumps(fr, ensure_ascii=False)))
            kpi = {
                "alerts": 1, "available_cards": 10, "available_gib": 954.0, "backfill": 0,
                "colab_total_gib": 22.5, "colab_used_gib": 14.6, "coverage": 4, "idle_cards": 2,
                "notified": 0, "own_cards": 6, "own_gib": round(226.0 + 18.0 * math.sin(m / 18.0), 1),
                "placeable_gib": 420.0, "pool_mem_pct": round(52.0 + 6.0 * math.cos(m / 24.0), 1),
                "pool_util": round(71.0 + 9.0 * math.sin(m / 15.0), 1), "queued": 3, "running": 8,
                "total_cards": 11, "waiting_dep": 2,
            }
            st.hist.db.execute("INSERT OR REPLACE INTO kpi VALUES (?,?)", (t, __import__("json").dumps(kpi)))
        # Seed rich historical completed jobs over the last 18 hours so 24h Gantt Timeline shines
        hist_jobs = [
            ("workstation", "0", 16.5, 13.0, "nlp-eval-val-v2", "nlp", 16.0, 6),
            ("workstation", "0", 11.5, 8.2, "sys-kernel-bench-r3", "systems", 14.0, 4),
            ("workstation", "0", 6.5, 2.5, "nlp-eval-val-v3", "nlp", 18.0, 6),
            ("gpu-node-a", "0", 18.0, 11.0, "vis-pretrain-s0", "vision", 42.0, 8),
            ("gpu-node-a", "0", 10.5, 4.0, "vis-finetune-f0", "vision", 28.0, 8),
            ("gpu-node-a", "1", 17.5, 10.2, "vis-pretrain-s1", "vision", 42.0, 8),
            ("gpu-node-a", "1", 9.8, 3.6, "vis-finetune-f1", "vision", 28.0, 8),
            ("gpu-node-a", "2", 16.0, 9.0, "bio-ecg-sweep-k16", "bio", 32.0, 8),
            ("gpu-node-a", "2", 8.5, 3.2, "vis-finetune-f2", "vision", 28.0, 8),
            ("gpu-node-a", "3", 15.0, 7.5, "bio-ppg-pretrain", "bio", 36.0, 8),
            ("gpu-node-a", "3", 6.8, 2.0, "bio-ecg-eval-v2", "bio", 22.0, 8),
            ("gpu-node-b", "0", 17.0, 9.5, "nlp-qwen14b-sft-seed0", "nlp", 92.0, 12),
            ("gpu-node-b", "0", 8.8, 3.4, "nlp-qwen14b-dpo-r1", "nlp", 98.0, 12),
            ("gpu-node-b", "1", 14.0, 6.2, "nlp-qwen32b-eval-v1", "nlp", 112.0, 12),
        ]
        for idx, (h, g, h0, h1, name, line, vram, cpu) in enumerate(hist_jobs):
            t_start, t_end = now - h0 * 3600, now - h1 * 3600
            doc = dict(name=name, attempt=f"{name}~1", gpu=g, gib=vram, gpu_gib=vram, cpu=cpu, line=line,
                       card=f"{line}-exp", t0=t_start, est_h=round(h0 - h1, 1), state="done")
            st.hist.db.execute("INSERT OR REPLACE INTO job VALUES (?,?,?,?,?,?)",
                               (f"{name}~1", h, g, t_start, t_end, __import__("json").dumps(doc)))
        st.hist.db.commit()
    for s in range(180, 0, -1):
        t = now - s * 10
        tele = hub._telemetry(t)
        _, frames = st.ad.machines(base_snap, tele, st.policy, t)
        for h, fr in frames.items():
            st.hist.ring[h].append(dict(fr, ts=t))
    st.set(base_snap, base_tele)
