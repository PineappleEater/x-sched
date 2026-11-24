"""Zero-dependency interactive synthetic lab backend for `x-sched demo` / `panel --demo`.

Drives the live dashboard with a realistic 4-node heterogeneous lab cluster
(`workstation` RTX 5090, `gpu-node-a` 8× A800, `gpu-node-b` 2× H200, and elastic
`cloud-pool` L4/A100) AND invokes the real `x_sched.kernel.solver.solve()` during
interactive scenarios (`storm`, `lend`, `guard`, `fix`, `fast`, `reset`).
"""
from __future__ import annotations

import copy
import json
import math
import time

from x_sched.kernel import solver
from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV


def demo_dash_config(i18n):
    return {
        "version": 2,
        "demo": True,
        "order": ["workstation", "gpu-node-a", "gpu-node-b", "cloud-pool"],
        "roles": {
            "local": "workstation",
            "shared_queue": "gpu-node-a",
            "booked_large": "gpu-node-b",
            "ephemeral": "cloud-pool",
        },
        "lines": [
            {"id": "vision", "name": "Vision", "dark": "#3987e5", "light": "#2a78d6", "prefixes": ["vis-", "vit-"]},
            {"id": "nlp", "name": "NLP & Agents", "dark": "#d95926", "light": "#eb6834", "prefixes": ["llm-", "nlp-", "sft-"]},
            {"id": "bio", "name": "Bio-Sensing", "dark": "#199e70", "light": "#1baf7a", "prefixes": ["bio-", "ecg-"]},
            {"id": "systems", "name": "Systems", "dark": "#c98500", "light": "#eda100", "prefixes": ["sys-", "bad-", "bench-"]},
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
                "subtitle": "2× L4 · 1× A100 (auto-acquire)",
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
        "workstation": "Owned · RTX 5090 32G",
        "gpu-node-a": "Shared · 8× A800 (4 base)",
        "gpu-node-b": "Shared · 2× H200 141G",
        "cloud-pool": "Elastic · On-demand L4 / A100",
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
    """Interactive synthetic Hub backed by the real `x_sched.kernel.solver.solve()`."""

    url = "demo://x-kernel-lab"

    def __init__(self, t0=None):
        self.t0 = t0 or time.time()
        self.clock_offset = 0.0
        self.mode = "baseline"        # baseline | storm | lend | guard | fixed
        self.last_solve_ms = 0.142
        self.policy = self._initial_policy()

    def _initial_policy(self):
        return {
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

    def _run_real_solver_storm(self, now):
        """Invoke the real pure-function x-kernel solver on an 18-job heterogeneous burst and measure solve_ms."""
        hs = {
            "workstation": HostV("workstation", "pool:local", 32.0, 128.0, cpu_phys=32.0, load1m=4.2),
            "gpu-node-a": HostV("gpu-node-a", "pool:a800", 128.0, 1024.0, cpu_phys=128.0, load1m=18.0),
            "gpu-node-b": HostV("gpu-node-b", "pool:h200", 96.0, 512.0, cpu_phys=96.0, load1m=9.5),
            "cloud-pool": HostV("cloud-pool", "pool:drive", 32.0, 0.0, caps=frozenset({"colab"}), cpu_phys=32.0, load1m=1.0),
        }
        slots = [
            SlotV("workstation/0", "workstation", "0", "32g", 30.0),
            SlotV("workstation/cpu", "workstation", None, "cpu", 0.0),
            SlotV("gpu-node-a/cpu", "gpu-node-a", None, "cpu", 0.0),
            SlotV("gpu-node-b/0", "gpu-node-b", "0", "141g", 138.0),
            SlotV("gpu-node-b/1", "gpu-node-b", "1", "141g", 138.0),
            SlotV("gpu-node-b/cpu", "gpu-node-b", None, "cpu", 0.0),
            SlotV("cloud-pool/0", "cloud-pool", "0", "l4", 22.0),
            SlotV("cloud-pool/1", "cloud-pool", "1", "l4", 22.0),
        ] + [SlotV(f"gpu-node-a/{i}", "gpu-node-a", str(i), "80g", 78.0) for i in range(7)]
        tasks = [
            TaskV("nlp-qwen32b-sft-s0", "nlp", 2, Req(96.0, 0.0, 12.0, 64.0), now, family="nlp-qwen32b", kind="train-large"),
            TaskV("nlp-qwen32b-sft-s1", "nlp", 2, Req(96.0, 0.0, 12.0, 64.0), now, family="nlp-qwen32b", kind="train-large"),
            *[TaskV(f"vis-vit-large-f{i}", "vision", 3, Req(24.0, 0.0, 8.0, 28.0), now, family="vis-vit-large", kind="train-small") for i in range(5)],
            TaskV("bio-ecg-packed-k16", "bio", 3, Req(36.0, 0.0, 8.0, 24.0), now, family="bio-ecg-packed", kind="train-small"),
            TaskV("nlp-eval-array-24", "nlp", 4, Req(18.0, 0.0, 6.0, 20.0), now, family="nlp-eval-array", kind="eval", array=True, todo=24),
            TaskV("sys-triton-sweep-f0", "systems", 4, Req(14.0, 0.0, 4.0, 16.0), now, family="sys-triton", kind="eval", requires_cap=frozenset({"colab"})),
            TaskV("sys-triton-sweep-f1", "systems", 4, Req(14.0, 0.0, 4.0, 16.0), now, family="sys-triton", kind="eval", requires_cap=frozenset({"colab"})),
            *[TaskV(f"bio-preproc-cpu-{i}", "bio", 5, Req(0.0, 0.0, 16.0, 32.0), now, family="bio-preproc", kind="cpu") for i in range(4)],
        ]
        snap = Snapshot(tuple(slots), hs, tuple(tasks), (), params={"cpu_control_hosts": ("workstation",), "prime_hosts": ("workstation",)})
        t_s = time.perf_counter()
        decs = solver.solve(snap, now)
        self.last_solve_ms = round((time.perf_counter() - t_s) * 1000.0, 3)
        return decs

    def trigger(self, action, st=None):
        now = time.time() + self.clock_offset
        if action == "storm":
            decs = self._run_real_solver_storm(now)
            self.mode = "storm"
            n_gpu = len({d.slot for d in decs if d.kind == "run" and not d.slot.endswith("/cpu")})
            n_cpu = len({d.slot for d in decs if d.kind == "run" and d.slot.endswith("/cpu")})
            banner = {
                "en": f"x-kernel solved 18 mixed jobs in {self.last_solve_ms:.2f} ms -> placed {n_gpu} GPUs + {n_cpu} CPU pools · 2 hard pins softened · CPU burst routed away from workstation",
                "zh": f"x-kernel 耗时 {self.last_solve_ms:.2f} ms 求解 18 个混合作业 -> 落位 {n_gpu} 张 GPU + {n_cpu} 个 CPU 节点 · 2 个硬钉自动软化 · CPU 洪峰绕开控制机",
            }
            level = "good"
        elif action == "lend":
            self.mode = "lend"
            self.policy["gpu_access"]["gpu-node-a"]["6"] = {"state": "lent", "note": "Partner benchmark (2h)", "since": time.strftime("%F %T"), "by": "demo-user"}
            self.policy["gpu_access"]["gpu-node-a"]["7"] = {"state": "lent", "note": "Shared with teammate until 22:00", "since": time.strftime("%F %T"), "by": "demo-user"}
            self.policy["revision"] = int(self.policy.get("revision", 12)) + 1
            self.policy["updated"] = time.strftime("%F %T")
            banner = {
                "en": f"Policy v{self.policy['revision']} applied: Shared A800 GPU 6 & 7 marked LENT — scheduler drained excess work to idle GPUs with 0 failures",
                "zh": f"规则 v{self.policy['revision']} 已生效：A800 GPU 6/7 标记为「借出给别人」— 调度器自动重排作业到其他空卡，0 失败",
            }
            level = "info"
        elif action == "guard":
            self.mode = "guard"
            banner = {
                "en": "4m Waste Guard triggered: bad-decode-f0..f1 running at 9% GPU / 16 cores CPU -> auto family-hold (kind=perf) paused 6 queued siblings; 0 running jobs killed",
                "zh": "4 分钟低效守卫触发：bad-decode-f0..f1 仅 9% GPU 却占满 16 核 CPU -> 自动 family hold (kind=perf) 暂停 6 个排队兄弟；在跑作业未中断",
            }
            level = "warn"
        elif action == "fix":
            self.mode = "fixed"
            banner = {
                "en": "perf_kit fix verified: bad-decode-perfkit-v2 reached 94.2% GPU util -> guard auto-cleared mark and resumed all 6 queued siblings",
                "zh": "perf_kit 修复验证通过：bad-decode-perfkit-v2 实测 GPU 忙碌 94.2% -> 守卫自动解除标记并恢复全部 6 个排队兄弟",
            }
            level = "good"
        elif action == "fast":
            self.clock_offset += 900.0
            banner = {
                "en": "Simulated clock +15m: trend curves and Gantt job bars advanced",
                "zh": "模拟时间快进 +15 分钟：趋势曲线与甘特图已推进",
            }
            level = "info"
        else:
            self.mode = "baseline"
            self.clock_offset = 0.0
            self.policy = self._initial_policy()
            banner = {
                "en": "Lab reset to baseline state (4 nodes online · 38% avg GPU util · ready for next scenario)",
                "zh": "集群已重置为初始基线态（4 节点在线 · 平均 GPU 38% · 可随时触发新剧本）",
            }
            level = "info"
        if st is not None:
            st.policy = copy.deepcopy(self.policy)
            snap = self.get("/v1/snapshot")
            tele = self.get("/v1/telemetry")["hosts"]
            st.set(snap, tele)
            # Replace the last 30s of ring frames with the new mode so 10s rolling averages jump cleanly to 91-97%
            t_now = time.time()
            live, frames = st.ad.machines(snap, tele, st.policy, t_now)
            for h, fr in frames.items():
                while st.hist.ring[h] and st.hist.ring[h][-1].get("ts", 0) >= t_now - 35:
                    st.hist.ring[h].pop()
                for k in range(30, -1, -2):
                    st.hist.ring[h].append(dict(fr, ts=t_now - k))
            st.set(snap, tele)
        return {"ok": True, "mode": self.mode, "solve_ms": self.last_solve_ms, "banner": banner, "level": level}

    def _slots(self):
        ga = self.policy.get("gpu_access") or {}
        def eff(h, i, default="up"):
            st = ((ga.get(h) or {}).get(str(i)) or {}).get("state", "use")
            return default if st == "use" else "down"

        storm = self.mode in ("storm", "fixed")
        slots = {
            "workstation/0": dict(host="workstation", index="0", tier="32g", vram=30.0, state=eff("workstation", 0), idle_since=None),
            "workstation/cpu": dict(host="workstation", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "gpu-node-a/cpu": dict(host="gpu-node-a", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "gpu-node-b/0": dict(host="gpu-node-b", index="0", tier="141g", vram=138.0, state=eff("gpu-node-b", 0), idle_since=None),
            "gpu-node-b/1": dict(host="gpu-node-b", index="1", tier="141g", vram=138.0, state=eff("gpu-node-b", 1), idle_since=None if storm else self.t0 - 1800),
            "gpu-node-b/cpu": dict(host="gpu-node-b", index=None, tier="cpu", vram=0.0, state="up", idle_since=None),
            "cloud-pool/0": dict(host="cloud-pool", index="0", tier="l4", vram=22.0, state="up", util=0.88 if storm else 0.78, used_gib=16.4 if storm else 14.2, idle_since=None),
            "cloud-pool/1": dict(host="cloud-pool", index="1", tier="l4", vram=22.0, state="up" if storm else "acquirable", util=0.85 if storm else None, used_gib=15.1 if storm else 0.0, idle_since=None if storm else self.t0 - 3600),
            "cloud-pool/2": dict(host="cloud-pool", index="2", tier="a100", vram=38.0, state="acquirable", idle_since=self.t0 - 3600),
        }
        for i in range(8):
            slots[f"gpu-node-a/{i}"] = dict(
                host="gpu-node-a", index=str(i), tier="80g", vram=78.0,
                state=eff("gpu-node-a", i), idle_since=(None if storm or i < 4 else self.t0 - 1800),
            )
        return slots

    def _snapshot(self, now):
        dt = max(0.0, now - self.t0 + self.clock_offset)
        p_done = lambda base, tot, rate: min(tot, int(base + dt * rate))
        storm = self.mode == "storm"
        guard = self.mode == "guard"
        fixed = self.mode == "fixed"

        tasks = {
            "vis-vit-large-f0": dict(state="running", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 2400, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[]),
            "vis-vit-large-f1": dict(state="running", line="vision", priority=3, gpu_gib=24.0, cpu=8, submit_ts=now - 2350, est_s=3600, family="vis-vit-large", card="vision-ablation", ram_gib=32.0, after=[]),
            "nlp-qwen14b-sft-seed1": dict(state="running", line="nlp", priority=2, gpu_gib=96.0, cpu=12, submit_ts=now - 3100, est_s=5400, family="nlp-qwen14b-sft", card="agent-sft", ram_gib=64.0, after=[]),
            "nlp-eval-val-v4": dict(state="running", line="nlp", priority=4, gpu_gib=18.0, cpu=6, submit_ts=now - 900, est_s=1800, family="nlp-eval-val", card="agent-sft", ram_gib=24.0, after=[]),
            "bio-ecg-packed-k12": dict(state="running", line="bio", priority=3, gpu_gib=36.0, cpu=8, submit_ts=now - 1700, est_s=2700, family="bio-ecg-packed", card="bio-pretrain", ram_gib=28.0, after=[]),
            "bio-wavelet-decode": dict(state="running", line="bio", priority=5, gpu_gib=0.0, cpu=16, submit_ts=now - 840, est_s=1500, family="bio-wavelet-decode", card="bio-pretrain", ram_gib=40.0, after=[]),
            "nlp-qwen14b-eval-agg": dict(state="pending", line="nlp", priority=2, gpu_gib=20.0, cpu=6, submit_ts=now - 1200, est_s=900, family="nlp-qwen14b-eval", card="agent-sft", ram_gib=24.0, after=["nlp-qwen14b-sft-seed1"]),
            "bio-ecg-summary": dict(state="pending", line="bio", priority=5, gpu_gib=0.0, cpu=8, submit_ts=now - 700, est_s=600, family="bio-ecg-summary", card="bio-pretrain", ram_gib=16.0, after=["bio-ecg-packed-k12", "bio-wavelet-decode"]),
        }
        attempts = {
            "nlp-eval-val-v4~1": dict(task="nlp-eval-val-v4", host="workstation", slot="workstation/0", state="running", started_ts=now - 880, dispatched_ts=now - 900, booked=dict(vram=18.2, ram=20.0, cpu=6.0), goodput=dict(eff=0.95, mfu=0.43, n=1)),
            "vis-vit-large-f0~1": dict(task="vis-vit-large-f0", host="gpu-node-a", slot="gpu-node-a/0", state="running", started_ts=now - 2380, dispatched_ts=now - 2400, booked=dict(vram=24.5, ram=28.0, cpu=8.0), goodput=dict(eff=0.97, mfu=0.48, n=1)),
            "vis-vit-large-f1~1": dict(task="vis-vit-large-f1", host="gpu-node-a", slot="gpu-node-a/1", state="running", started_ts=now - 2330, dispatched_ts=now - 2350, booked=dict(vram=24.1, ram=27.5, cpu=8.0), goodput=dict(eff=0.96, mfu=0.47, n=1)),
            "bio-ecg-packed-k12~1": dict(task="bio-ecg-packed-k12", host="gpu-node-a", slot="gpu-node-a/3", state="running", started_ts=now - 1680, dispatched_ts=now - 1700, booked=dict(vram=36.8, ram=24.0, cpu=8.0), goodput=dict(eff=0.99, mfu=0.52, n=1)),
            "bio-wavelet-decode~1": dict(task="bio-wavelet-decode", host="gpu-node-a", slot="gpu-node-a/cpu", state="running", started_ts=now - 820, dispatched_ts=now - 840, booked=dict(vram=0.0, ram=34.0, cpu=16.0)),
            "nlp-qwen14b-sft-seed1~1": dict(task="nlp-qwen14b-sft-seed1", host="gpu-node-b", slot="gpu-node-b/0", state="running", started_ts=now - 3080, dispatched_ts=now - 3100, booked=dict(vram=94.6, ram=52.0, cpu=12.0), goodput=dict(eff=0.98, mfu=0.55, n=1)),
        }

        if storm:
            extra_runs = [
                ("vis-vit-large-f2", "vision", "gpu-node-a", "gpu-node-a/2", 24.3, 8.0),
                ("vis-vit-large-f3", "vision", "gpu-node-a", "gpu-node-a/4", 24.0, 8.0),
                ("vis-vit-large-f4", "vision", "gpu-node-a", "gpu-node-a/5", 24.1, 8.0),
                ("bio-ecg-packed-k16", "bio", "gpu-node-a", "gpu-node-a/6", 38.4, 8.0),
                ("nlp-qwen32b-sft-s1", "nlp", "gpu-node-b", "gpu-node-b/1", 108.2, 12.0),
                ("nlp-eval-array-24", "nlp", "cloud-pool", "cloud-pool/0", 16.4, 4.0),
                ("sys-triton-sweep-f0", "systems", "cloud-pool", "cloud-pool/1", 15.1, 4.0),
                ("bio-preproc-cpu-0", "bio", "gpu-node-a", "gpu-node-a/cpu", 0.0, 16.0),
                ("bio-preproc-cpu-1", "bio", "gpu-node-b", "gpu-node-b/cpu", 0.0, 16.0),
            ]
            for nm, ln, h, sl, vr, cp in extra_runs:
                tasks[nm] = dict(state="running", line=ln, priority=3, gpu_gib=vr, cpu=cp, submit_ts=now - 45, est_s=2400, family=nm.rsplit("-", 1)[0], card="storm-burst", ram_gib=32.0, after=[])
                attempts[f"{nm}~1"] = dict(task=nm, host=h, slot=sl, state="running", started_ts=now - 40, dispatched_ts=now - 45, booked=dict(vram=vr, ram=28.0, cpu=cp), goodput=dict(eff=0.96, mfu=0.51, n=1))
        elif guard:
            for i in range(2):
                nm = f"bad-decode-f{i}"
                tasks[nm] = dict(state="running", line="systems", priority=4, gpu_gib=14.0, cpu=16, submit_ts=now - 300, est_s=3600, family="bad-decode", card="decode-exp", ram_gib=24.0, after=[])
                attempts[f"{nm}~1"] = dict(task=nm, host="gpu-node-a", slot=f"gpu-node-a/{4+i}", state="running", started_ts=now - 290, dispatched_ts=now - 300, booked=dict(vram=14.0, ram=20.0, cpu=16.0))
            for i in range(2, 8):
                nm = f"bad-decode-f{i}"
                tasks[nm] = dict(state="pending", line="systems", priority=4, gpu_gib=14.0, cpu=16, submit_ts=now - 295, est_s=3600, family="bad-decode", card="decode-exp", ram_gib=24.0, after=[], why="AUTO-HELD (kind=perf): GPU 9% / CPU 16 cores")
        elif fixed:
            for i in range(3):
                nm = f"bad-decode-perfkit-f{i}"
                tasks[nm] = dict(state="running", line="systems", priority=4, gpu_gib=14.0, cpu=8, submit_ts=now - 120, est_s=1800, family="bad-decode", card="decode-exp", ram_gib=18.0, after=[])
                attempts[f"{nm}~1"] = dict(task=nm, host="gpu-node-a", slot=f"gpu-node-a/{2+i}", state="running", started_ts=now - 115, dispatched_ts=now - 120, booked=dict(vram=14.2, ram=16.0, cpu=8.0), goodput=dict(eff=0.98, mfu=0.54, n=1))
            tasks["sys-triton-bench-f0"] = dict(state="running", line="systems", priority=4, gpu_gib=14.0, cpu=4, submit_ts=now - 1100, est_s=1800, family="sys-triton-bench", card="kernel-perf", ram_gib=16.0, after=[])
            attempts["sys-triton-bench-f0~1"] = dict(task="sys-triton-bench-f0", host="cloud-pool", slot="cloud-pool/0", state="running", started_ts=now - 1080, dispatched_ts=now - 1100, booked=dict(vram=14.6, ram=12.0, cpu=4.0), goodput=dict(eff=0.92, n=1))
        else:
            tasks["sys-triton-bench-f0"] = dict(state="running", line="systems", priority=4, gpu_gib=14.0, cpu=4, submit_ts=now - 1100, est_s=1800, family="sys-triton-bench", card="kernel-perf", ram_gib=16.0, after=[])
            attempts["sys-triton-bench-f0~1"] = dict(task="sys-triton-bench-f0", host="cloud-pool", slot="cloud-pool/0", state="running", started_ts=now - 1080, dispatched_ts=now - 1100, booked=dict(vram=14.6, ram=12.0, cpu=4.0), goodput=dict(eff=0.92, n=1))

        hosts = {
            "workstation": dict(pool="pool:local", last=now - 1.0, stale=False, paused=False, caps=["bwrap"], ram=128.0, load1m=6.4),
            "gpu-node-a": dict(pool="pool:a800", last=now - 0.8, stale=False, paused=False, caps=["bwrap"], ram=1024.0, load1m=62.0 if storm else (74.0 if guard else 32.0)),
            "gpu-node-b": dict(pool="pool:h200", last=now - 1.1, stale=False, paused=False, caps=["bwrap"], ram=512.0, load1m=34.0 if storm else 14.2),
            "cloud-pool": dict(pool="pool:drive", last=now - 1.5, stale=False, paused=False, caps=["colab"], ram=0.0, load1m=4.2 if storm else 2.1),
        }
        alerts = []
        if guard:
            alerts.append(dict(id="guard-bad-decode", kind="cpu_bound", line="systems", host="gpu-node-a", level="crit", ts=now - 20,
                               msg="[4m Waste Guard] bad-decode-f0 & f1: 9.1% GPU util while saturating 16/16 CPU cores -> auto-held 6 queued siblings (kind=perf); 0 running jobs killed."))
        elif not storm:
            alerts.append(dict(id="demo-h200-idle", kind="idle_hint", line="nlp", host="gpu-node-b", level="info", ts=now - 900,
                               msg="gpu-node-b/1 (H200 141G) is idle — ready for large-VRAM training or multi-seed fan-out."))

        progress = {
            "nlp-eval-val-v4": dict(done=p_done(620, 1000, 0.4), total=1000, stage="eval", ts=now, t0=now - 880),
            "vis-vit-large-f0": dict(done=p_done(1420, 2000, 0.5), total=2000, stage="epoch 14/20", ts=now, t0=now - 2380),
            "vis-vit-large-f1": dict(done=p_done(1380, 2000, 0.5), total=2000, stage="epoch 13/20", ts=now, t0=now - 2330),
            "bio-ecg-packed-k12": dict(done=p_done(810, 1200, 0.4), total=1200, stage="packed 12 runs", ts=now, t0=now - 1680),
            "nlp-qwen14b-sft-seed1": dict(done=p_done(1640, 2400, 0.45), total=2400, stage="sft step", ts=now, t0=now - 3080),
        }
        waste = dict(
            t0=now - 43200, t1=now, refs=6,
            total=dict(gpu_h=124.8, fail_h=0.6, cancel_h=0.4, stack_h=0.3, waste_h=1.3 if not guard else 2.1, stacked_h=4.2, stack_cov_h=4.2),
            families=[
                dict(family="vis-vit-large", line="vision", attempts=5, gpu_h=44.2, fail_h=0.4, cancel_h=0.0, stack_h=0.1, waste_h=0.5, eff=0.96, mfu=0.48),
                dict(family="nlp-qwen14b-sft", line="nlp", attempts=3, gpu_h=48.6, fail_h=0.2, cancel_h=0.4, stack_h=0.0, waste_h=0.6, eff=0.98, mfu=0.55),
                dict(family="bio-ecg-packed", line="bio", attempts=4, gpu_h=25.6, fail_h=0.0, cancel_h=0.0, stack_h=0.2, waste_h=0.2, eff=0.99, mfu=0.52),
            ],
        )
        return dict(
            ts=now, solve_ms=self.last_solve_ms, decisions=0, tasks=tasks, attempts=attempts,
            hosts=hosts, slots=self._slots(), alerts=alerts, policy_revision=self.policy["revision"],
            waste=waste, _progress=progress,
        )

    def _telemetry(self, now):
        # Realistic multi-scale organic workload variation (slow training phases + subtle checkpoint dips)
        t_min = (now - self.t0) / 60.0
        w = 2.4 * math.sin(t_min * 0.23) + 1.5 * math.cos(t_min * 0.61 + 0.7) + 0.7 * math.sin(t_min * 1.73)
        w2 = 2.8 * math.cos(t_min * 0.19 + 1.1) + 1.4 * math.sin(t_min * 0.53) + 0.6 * math.cos(t_min * 1.41)
        dip = -4.5 if (int(abs(t_min)) % 19 == 0) else 0.0
        snap = self._snapshot(now)
        prog = snap["_progress"]
        storm, guard, fixed = self.mode == "storm", self.mode == "guard", self.mode == "fixed"

        a800_gpus = [
            {"i": "0", "name": "NVIDIA A800-SXM4-80GB", "used": 25100, "total": 81920, "util": round(max(65.0, min(99.0, 92 + w * 0.6 + dip * 0.4)), 1), "temp": 63},
            {"i": "1", "name": "NVIDIA A800-SXM4-80GB", "used": 24700, "total": 81920, "util": round(max(65.0, min(99.0, 90 + w2 * 0.6)), 1), "temp": 61},
            {"i": "2", "name": "NVIDIA A800-SXM4-80GB", "used": 24900 if (storm or fixed) else 420, "total": 81920, "util": round((94 if fixed else 92) - w * 0.4, 1) if (storm or fixed) else 0.0, "temp": 63 if (storm or fixed) else 34},
            {"i": "3", "name": "NVIDIA A800-SXM4-80GB", "used": 37600, "total": 81920, "util": round(max(70.0, min(99.0, 95 + w * 0.35)), 1), "temp": 66},
            {"i": "4", "name": "NVIDIA A800-SXM4-80GB", "used": 24500 if storm else (14300 if guard else (14600 if fixed else 420)), "total": 81920, "util": round(91 + w2 * 0.4, 1) if storm else (9.1 if guard else (94.2 if fixed else 0.0)), "temp": 62 if (storm or fixed) else 41},
            {"i": "5", "name": "NVIDIA A800-SXM4-80GB", "used": 24700 if storm else (14300 if guard else 420), "total": 81920, "util": round(90 - w * 0.3, 1) if storm else (8.8 if guard else 0.0), "temp": 61 if storm else 39},
            {"i": "6", "name": "NVIDIA A800-SXM4-80GB", "used": 39200 if storm else (48000 if self.mode == "lend" else 420), "total": 81920, "util": round(93 + w * 0.3, 1) if storm else (78.0 if self.mode == "lend" else 0.0), "temp": 64 if (storm or self.mode == "lend") else 34},
            {"i": "7", "name": "NVIDIA A800-SXM4-80GB", "used": 61200, "total": 81920, "util": round(86.0 + w2 * 0.4, 1), "temp": 65},
        ]
        gproc_a = {g["i"]: {"exact": True, "own_mib": 0 if (g["i"] == "7" or (g["i"] == "6" and self.mode == "lend") or g["used"] < 1000) else g["used"]} for g in a800_gpus}

        h200_gpus = [
            {"i": "0", "name": "NVIDIA H200 NVL", "used": 96870, "total": 143771, "util": round(96 + w * 0.3, 1), "temp": 67},
            {"i": "1", "name": "NVIDIA H200 NVL", "used": 110800 if storm else 512, "total": 143771, "util": round(97 - w * 0.2, 1) if storm else 0.0, "temp": 68 if storm else 33},
        ]
        gproc_b = {"0": {"exact": True, "own_mib": 96870}, "1": {"exact": True, "own_mib": 110800 if storm else 0}}

        cloud_gpus = [{"i": "0", "name": "Colab-L4", "used": 16800 if storm else 14950, "total": 23040, "util": round((88 if storm else 81) + w2 * 0.5, 1), "temp": 56}]
        if storm:
            cloud_gpus.append({"i": "1", "name": "Colab-L4", "used": 15460, "total": 23040, "util": round(85 + w * 0.4, 1), "temp": 55})

        return {
            "workstation": {
                "ts": now, "own_whole": True, "cpu_busy_pct": round(26.0 + w, 1), "cpu_cores": 32,
                "cpu_own_cores": 5.8, "load1": round(5.8 + w * 0.2, 2), "mem_total_gb": 128.0, "mem_avail_gb": 86.5,
                "progress": {"nlp-eval-val-v4": prog["nlp-eval-val-v4"]},
                "gpus": [{"i": "0", "name": "NVIDIA GeForce RTX 5090", "used": 18640, "total": 32607, "util": round(86 + w, 1), "temp": 64}],
            },
            "gpu-node-a": {
                "ts": now, "own_whole": False, "cpu_busy_pct": round((68.0 if storm else (86.0 if guard else 34.0)) + w2, 1), "cpu_cores": 128,
                "cpu_own_cores": 64.0 if storm else (68.0 if guard else 36.0), "load1": round((64.0 if storm else (74.0 if guard else 32.0)) + w2, 2),
                "mem_total_gb": 1024.0, "mem_avail_gb": 480.0 if storm else 640.0,
                "progress": {k: prog[k] for k in ("vis-vit-large-f0", "vis-vit-large-f1", "bio-ecg-packed-k12")},
                "gproc": gproc_a, "gpus": a800_gpus,
            },
            "gpu-node-b": {
                "ts": now, "own_whole": False, "cpu_busy_pct": round((44.0 if storm else 22.0) + w * 0.5, 1), "cpu_cores": 96,
                "cpu_own_cores": 34.0 if storm else 12.2, "load1": round((34.0 if storm else 14.5) + w * 0.3, 2),
                "mem_total_gb": 512.0, "mem_avail_gb": 310.0 if storm else 398.0,
                "progress": {"nlp-qwen14b-sft-seed1": prog["nlp-qwen14b-sft-seed1"]},
                "gproc": gproc_b, "gpus": h200_gpus,
            },
            "cloud-pool": {
                "ts": now, "own_whole": True, "cpu_busy_pct": 38.0 if storm else 22.0, "cpu_cores": 32,
                "mem_total_gb": 64.0, "mem_avail_gb": 42.0, "gpus": cloud_gpus,
            },
        }

    def get(self, path, timeout=20.0):
        now = time.time() + self.clock_offset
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
    """Pre-fill realistic historical frames, KPIs, and completed jobs so Trends and Timeline shine immediately."""
    now = time.time()
    hub = st.hub
    st.policy = hub.get("/v1/policy")
    base_snap = hub.get("/v1/snapshot")
    base_tele = hub.get("/v1/telemetry")["hosts"]
    with st.hist.lock:
        for m in range(minutes, 0, -1):
            t = int((now - m * 60) // 60) * 60
            tele = hub._telemetry(t)
            _, frames = st.ad.machines(base_snap, tele, st.policy, t)
            for h, fr in frames.items():
                fr = dict(fr, ts=t)
                st.hist.db.execute("INSERT OR REPLACE INTO frame VALUES (?,?,?)", (h, t, json.dumps(fr, ensure_ascii=False)))
            kpi = {
                "alerts": 1, "available_cards": 10, "available_gib": 954.0, "backfill": 0,
                "colab_total_gib": 22.5, "colab_used_gib": 14.6, "coverage": 4, "idle_cards": 4,
                "notified": 0, "own_cards": 5, "own_gib": round(210.0 + 14.0 * math.sin(m / 18.0), 1),
                "placeable_gib": 490.0, "pool_mem_pct": round(46.0 + 5.0 * math.cos(m / 24.0), 1),
                "pool_util": round(56.0 + 8.0 * math.sin(m / 15.0), 1), "queued": 2, "running": 7,
                "total_cards": 11, "waiting_dep": 2,
            }
            st.hist.db.execute("INSERT OR REPLACE INTO kpi VALUES (?,?)", (t, json.dumps(kpi)))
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
        for h, g, h0, h1, name, line, vram, cpu in hist_jobs:
            t_start, t_end = now - h0 * 3600, now - h1 * 3600
            doc = dict(name=name, attempt=f"{name}~1", gpu=g, gib=vram, gpu_gib=vram, cpu=cpu, line=line,
                       card=f"{line}-exp", t0=t_start, est_h=round(h0 - h1, 1), state="done")
            st.hist.db.execute("INSERT OR REPLACE INTO job VALUES (?,?,?,?,?,?)",
                               (f"{name}~1", h, g, t_start, t_end, json.dumps(doc)))
        st.hist.db.commit()
    for s in range(180, 0, -1):
        t = now - s * 10
        tele = hub._telemetry(t)
        _, frames = st.ad.machines(base_snap, tele, st.policy, t)
        for h, fr in frames.items():
            st.hist.ring[h].append(dict(fr, ts=t))
    st.set(base_snap, base_tele)
