"""Deterministic synthetic trace generator for offline scheduler evaluation.

Produces a heterogeneous multi-node cluster (`24g`, `80g`, `141g`, `cpu` tiers) with
mixed bursts of `train-large`, `train-small`, `eval`, and `cpu` tasks, `after=`
dependencies, recurring job families with measured `gpu_busy`, occasional pool pins,
and resumable filler jobs.
"""
from __future__ import annotations

import random

from ..kernel.schema import Req
from .trace import Trace, TraceAttempt, TraceHost, TraceSlot, TraceTask


def _default_cluster() -> tuple[list[TraceSlot], dict[str, TraceHost]]:
    """Build a neutral 4-host heterogeneous cluster (10 GPUs + 4 CPU slots)."""
    hosts = {
        "gpu-node-a": TraceHost("gpu-node-a", "pool:alpha", cpu=96.0, ram=512.0, cpu_phys=96.0),
        "gpu-node-b": TraceHost("gpu-node-b", "pool:beta", cpu=64.0, ram=256.0, cpu_phys=64.0),
        "gpu-node-c": TraceHost("gpu-node-c", "pool:gamma", cpu=96.0, ram=512.0, cpu_phys=96.0),
        "cpu-node-a": TraceHost("cpu-node-a", "pool:cpu", cpu=64.0, ram=256.0, cpu_phys=64.0),
    }
    slots: list[TraceSlot] = []
    for i in range(4):
        slots.append(TraceSlot(f"gpu-node-a/{i}", "gpu-node-a", "pool:alpha", "80g", 78.0, True))
    slots.append(TraceSlot("gpu-node-a/cpu", "gpu-node-a", "pool:alpha", "cpu", 0.0, False))

    for i in range(4):
        slots.append(TraceSlot(f"gpu-node-b/{i}", "gpu-node-b", "pool:beta", "24g", 22.0, True))
    slots.append(TraceSlot("gpu-node-b/cpu", "gpu-node-b", "pool:beta", "cpu", 0.0, False))

    for i in range(2):
        slots.append(TraceSlot(f"gpu-node-c/{i}", "gpu-node-c", "pool:gamma", "141g", 136.0, True))
    slots.append(TraceSlot("gpu-node-c/cpu", "gpu-node-c", "pool:gamma", "cpu", 0.0, False))

    slots.append(TraceSlot("cpu-node-a/cpu", "cpu-node-a", "pool:cpu", "cpu", 0.0, False))
    return slots, hosts


def generate_synthetic_trace(
    n_tasks: int = 200,
    *,
    seed: int = 42,
    lines: tuple[str, ...] = ("line-a", "line-b", "line-c"),
    base_ts: float = 1_700_000_000.0,
) -> Trace:
    """Generate a deterministic synthetic trace with `n_tasks` tasks.

    Workload mix:
      - Bursty arrivals separated by short quiet intervals to stress both queueing and
        idle-stretch skipping.
      - ~20% `train-large` (heavy GPU, 36–105 GiB VRAM, `gpu_busy` 0.80–0.96).
      - ~30% `train-small` (heavy GPU, 8–20 GiB VRAM, `gpu_busy` 0.55–0.88, some filler).
      - ~30% `eval` (light or medium GPU, 4–14 GiB VRAM, often chained via `after=` to
        an earlier training task).
      - ~20% `cpu` (CPU-only preprocessing/aggregation, 2–8 cores, 4–24 GiB RAM).
    """
    rng = random.Random(seed)
    slots, hosts = _default_cluster()
    tasks: list[TraceTask] = []
    attempts: list[TraceAttempt] = []

    if n_tasks <= 0:
        return Trace(slots=slots, hosts=hosts, tasks=tasks, attempts=attempts)

    train_families = ("tr-vit", "tr-llm", "tr-unet", "tr-gnn")
    eval_light_families = ("ev-probe", "ev-metrics", "ev-calib")
    eval_heavy_families = ("ev-decode", "ev-rerank")
    cpu_families = ("prep-shard", "agg-report", "pack-data")

    recent_train_by_line: dict[str, list[str]] = {ln: [] for ln in lines}
    recent_cpu_by_line: dict[str, list[str]] = {ln: [] for ln in lines}

    cur_ts = float(base_ts)
    burst_rem = 0

    for idx in range(n_tasks):
        if burst_rem <= 0:
            # Start a new arrival burst after a short quiet gap (or at t=0 for the first burst).
            if idx > 0:
                cur_ts += rng.uniform(180.0, 900.0)
            burst_rem = rng.randint(4, 14)
        else:
            cur_ts += rng.uniform(0.0, 12.0)
        burst_rem -= 1

        line = lines[idx % len(lines)] if idx < len(lines) * 3 else rng.choice(lines)
        u = rng.random()

        after: list[str] = []
        pools: tuple[str, ...] | None = None
        filler = False
        exclusive = False
        resumable = False
        priority = 5

        if u < 0.20:
            # Heavy train-large (occasionally oversized >80 GiB requiring 141g tier).
            kind = "train-large"
            fam = f"{line}-{rng.choice(train_families)}-lg"
            oversized = rng.random() < 0.25
            vram = round(rng.uniform(88.0, 118.0), 1) if oversized else round(rng.uniform(36.0, 62.0), 1)
            cpu = 8.0
            ram = round(rng.uniform(24.0, 64.0), 1)
            dur = round(rng.uniform(600.0, 2400.0), 1)
            est_s = round(dur * rng.uniform(0.85, 1.25), 1)
            gpu_busy = round(rng.uniform(0.80, 0.96), 3)
            priority = rng.choice((3, 4, 5))
            resumable = rng.random() < 0.5
            if recent_cpu_by_line[line] and rng.random() < 0.25:
                after.append(recent_cpu_by_line[line][-1])
            ref_tier = "141g" if oversized else "80g"
            ref_slot = "gpu-node-c/0" if oversized else "gpu-node-a/0"
            req = Req(vram=vram, sm=0.0, cpu=cpu, ram=ram)
        elif u < 0.50:
            # train-small (fits on 24g, 80g, or 141g).
            kind = "train-small"
            fam = f"{line}-{rng.choice(train_families)}-sm"
            vram = round(rng.uniform(8.0, 20.0), 1)
            cpu = 4.0
            ram = round(rng.uniform(8.0, 24.0), 1)
            dur = round(rng.uniform(300.0, 1400.0), 1)
            est_s = round(dur * rng.uniform(0.85, 1.3), 1)
            gpu_busy = round(rng.uniform(0.55, 0.88), 3)
            if rng.random() < 0.15:
                filler = True
                priority = 9
                resumable = True
            else:
                priority = rng.choice((4, 5, 6))
                resumable = rng.random() < 0.4
            if rng.random() < 0.10:
                pools = (rng.choice(("pool:alpha", "pool:beta")),)
            ref_tier = "80g"
            ref_slot = "gpu-node-a/0"
            req = Req(vram=vram, sm=0.0, cpu=cpu, ram=ram)
        elif u < 0.80:
            # eval: mix of proven-light and heavier decode evals; often depends on a train task.
            kind = "eval"
            light = rng.random() < 0.65
            fam = f"{line}-{rng.choice(eval_light_families if light else eval_heavy_families)}"
            vram = round(rng.uniform(4.0, 12.0), 1) if light else round(rng.uniform(10.0, 20.0), 1)
            cpu = 4.0
            ram = round(rng.uniform(6.0, 16.0), 1)
            dur = round(rng.uniform(120.0, 600.0), 1)
            est_s = round(dur * rng.uniform(0.85, 1.25), 1)
            gpu_busy = round(rng.uniform(0.14, 0.30), 3) if light else round(rng.uniform(0.52, 0.78), 3)
            priority = rng.choice((4, 5))
            if recent_train_by_line[line] and rng.random() < 0.45:
                after.append(recent_train_by_line[line][-1])
            ref_tier = "80g"
            ref_slot = "gpu-node-a/0"
            req = Req(vram=vram, sm=0.0, cpu=cpu, ram=ram)
        else:
            # CPU-only preprocessing or aggregation task.
            kind = "cpu"
            fam = f"{line}-{rng.choice(cpu_families)}"
            cpu = float(rng.choice((2, 4, 8)))
            ram = round(rng.uniform(4.0, 24.0), 1)
            dur = round(rng.uniform(90.0, 480.0), 1)
            est_s = round(dur * rng.uniform(0.85, 1.25), 1)
            gpu_busy = None
            priority = rng.choice((4, 5, 6))
            ref_tier = "cpu"
            ref_slot = "cpu-node-a/cpu"
            req = Req(vram=0.0, sm=0.0, cpu=cpu, ram=ram)

        tid = f"t{idx:04d}-{kind}"
        submit_ts = round(cur_ts, 3)
        task = TraceTask(
            id=tid,
            family=fam,
            line=line,
            kind=kind,
            req=req,
            priority=priority,
            filler=filler,
            est_s=est_s,
            submit_ts=submit_ts,
            pools=pools,
            after=tuple(after),
            items=None,
            exclusive=exclusive,
            resumable=resumable,
        )
        tasks.append(task)
        attempts.append(
            TraceAttempt(
                task=tid,
                slot=ref_slot,
                tier=ref_tier,
                started_ts=submit_ts,
                finished_ts=round(submit_ts + dur, 3),
                rc=0,
                D=req,
                gpu_busy=gpu_busy,
                state="done",
            )
        )

        if kind in ("train-large", "train-small"):
            recent_train_by_line[line].append(tid)
        elif kind == "cpu":
            recent_cpu_by_line[line].append(tid)

    return Trace(slots=slots, hosts=hosts, tasks=tasks, attempts=attempts)
