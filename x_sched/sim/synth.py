"""Deterministic synthetic trace generator for offline scheduler evaluation.

Produces a heterogeneous multi-node cluster (`24g`, `80g`, `141g`, `cpu` tiers) with
mixed bursts of `train-large`, `train-small`, `eval`, and `cpu` tasks, `after=`
dependencies, recurring job families with measured `gpu_busy`, occasional pool pins,
and resumable filler jobs.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

from ..kernel.schema import Req
from .trace import Trace, TraceAttempt, TraceHost, TraceSlot, TraceTask

_TRAIN_FAMILIES = ("tr-vit", "tr-llm", "tr-unet", "tr-gnn")
_LIGHT_EVAL_FAMILIES = ("ev-probe", "ev-metrics", "ev-calib")
_HEAVY_EVAL_FAMILIES = ("ev-decode", "ev-rerank")
_CPU_FAMILIES = ("prep-shard", "agg-report", "pack-data")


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


@dataclass(slots=True)
class _Job:
    """What one drawn task asks for, and how its past attempt went."""
    kind: str
    family: str
    req: Req
    duration_s: float
    est_s: float
    gpu_busy: float | None
    ran_on: tuple[str, str]      # slot and tier of the past attempt
    priority: int
    filler: bool = False
    resumable: bool = False
    pools: tuple[str, ...] | None = None
    after: tuple[str, ...] = ()


def _durations(rng: random.Random, shortest: float, longest: float, worst_estimate: float) -> tuple[float, float]:
    """A true run time and the user's estimate of it, which is off by a random factor."""
    duration_s = round(rng.uniform(shortest, longest), 1)
    return duration_s, round(duration_s * rng.uniform(0.85, worst_estimate), 1)


def _large_training(rng: random.Random, line: str, last_cpu: str | None) -> _Job:
    """Heavy train-large (occasionally oversized >80 GiB requiring 141g tier)."""
    family = f"{line}-{rng.choice(_TRAIN_FAMILIES)}-lg"
    oversized = rng.random() < 0.25
    vram = round(rng.uniform(88.0, 118.0), 1) if oversized else round(rng.uniform(36.0, 62.0), 1)
    ram = round(rng.uniform(24.0, 64.0), 1)
    duration_s, est_s = _durations(rng, 600.0, 2400.0, 1.25)
    gpu_busy = round(rng.uniform(0.80, 0.96), 3)
    priority = rng.choice((3, 4, 5))
    resumable = rng.random() < 0.5
    after = (last_cpu,) if last_cpu and rng.random() < 0.25 else ()
    ran_on = ("gpu-node-c/0", "141g") if oversized else ("gpu-node-a/0", "80g")
    req = Req(vram=vram, sm=0.0, cpu=8.0, ram=ram)
    return _Job("train-large", family, req, duration_s, est_s, gpu_busy, ran_on, priority, resumable=resumable, after=after)


def _small_training(rng: random.Random, line: str) -> _Job:
    """train-small (fits on 24g, 80g, or 141g); some are filler jobs."""
    family = f"{line}-{rng.choice(_TRAIN_FAMILIES)}-sm"
    vram = round(rng.uniform(8.0, 20.0), 1)
    ram = round(rng.uniform(8.0, 24.0), 1)
    duration_s, est_s = _durations(rng, 300.0, 1400.0, 1.3)
    gpu_busy = round(rng.uniform(0.55, 0.88), 3)
    filler = rng.random() < 0.15
    if filler:
        priority = 9
        resumable = True
    else:
        priority = rng.choice((4, 5, 6))
        resumable = rng.random() < 0.4
    pools = (rng.choice(("pool:alpha", "pool:beta")),) if rng.random() < 0.10 else None
    req = Req(vram=vram, sm=0.0, cpu=4.0, ram=ram)
    return _Job("train-small", family, req, duration_s, est_s, gpu_busy, ("gpu-node-a/0", "80g"), priority,
                filler=filler, resumable=resumable, pools=pools)


def _evaluation(rng: random.Random, line: str, last_train: str | None) -> _Job:
    """eval: mix of proven-light and heavier decode evals; often depends on a train task."""
    light = rng.random() < 0.65
    family = f"{line}-{rng.choice(_LIGHT_EVAL_FAMILIES if light else _HEAVY_EVAL_FAMILIES)}"
    vram = round(rng.uniform(4.0, 12.0), 1) if light else round(rng.uniform(10.0, 20.0), 1)
    ram = round(rng.uniform(6.0, 16.0), 1)
    duration_s, est_s = _durations(rng, 120.0, 600.0, 1.25)
    gpu_busy = round(rng.uniform(0.14, 0.30), 3) if light else round(rng.uniform(0.52, 0.78), 3)
    priority = rng.choice((4, 5))
    after = (last_train,) if last_train and rng.random() < 0.45 else ()
    req = Req(vram=vram, sm=0.0, cpu=4.0, ram=ram)
    return _Job("eval", family, req, duration_s, est_s, gpu_busy, ("gpu-node-a/0", "80g"), priority, after=after)


def _cpu_work(rng: random.Random, line: str) -> _Job:
    """CPU-only preprocessing or aggregation task."""
    family = f"{line}-{rng.choice(_CPU_FAMILIES)}"
    cpu = float(rng.choice((2, 4, 8)))
    ram = round(rng.uniform(4.0, 24.0), 1)
    duration_s, est_s = _durations(rng, 90.0, 480.0, 1.25)
    priority = rng.choice((4, 5, 6))
    req = Req(vram=0.0, sm=0.0, cpu=cpu, ram=ram)
    return _Job("cpu", family, req, duration_s, est_s, None, ("cpu-node-a/cpu", "cpu"), priority)


def _records(job: _Job, tid: str, line: str, submit_ts: float) -> tuple[TraceTask, TraceAttempt]:
    """The submitted task and its past attempt, which started as soon as it was submitted."""
    task = TraceTask(
        id=tid,
        family=job.family,
        line=line,
        kind=job.kind,
        req=job.req,
        priority=job.priority,
        filler=job.filler,
        est_s=job.est_s,
        submit_ts=submit_ts,
        pools=job.pools,
        after=job.after,
        resumable=job.resumable,
    )
    slot, tier = job.ran_on
    attempt = TraceAttempt(
        task=tid,
        slot=slot,
        tier=tier,
        started_ts=submit_ts,
        finished_ts=round(submit_ts + job.duration_s, 3),
        rc=0,
        D=job.req,
        gpu_busy=job.gpu_busy,
        state="done",
    )
    return task, attempt


def _arrival_times(rng: random.Random, start_ts: float) -> Iterator[float]:
    """Endless submission times: bursts of 4 to 14 tasks a few seconds apart, with minutes of quiet in between."""
    ts = start_ts
    while True:
        burst = rng.randint(4, 14)
        yield ts
        for _ in range(burst - 1):
            ts += rng.uniform(0.0, 12.0)
            yield ts
        ts += rng.uniform(180.0, 900.0)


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

    last_train: dict[str, str] = {}      # line -> id of its latest training task
    last_cpu: dict[str, str] = {}
    arrivals = _arrival_times(rng, float(base_ts))

    for idx in range(n_tasks):
        submit_ts = round(next(arrivals), 3)
        # The first three rounds take the lines in turn, so that each has work from the start.
        line = lines[idx % len(lines)] if idx < len(lines) * 3 else rng.choice(lines)
        u = rng.random()
        if u < 0.20:
            job = _large_training(rng, line, last_cpu.get(line))
        elif u < 0.50:
            job = _small_training(rng, line)
        elif u < 0.80:
            job = _evaluation(rng, line, last_train.get(line))
        else:
            job = _cpu_work(rng, line)

        tid = f"t{idx:04d}-{job.kind}"
        task, attempt = _records(job, tid, line, submit_ts)
        tasks.append(task)
        attempts.append(attempt)
        if job.kind in ("train-large", "train-small"):
            last_train[line] = tid
        elif job.kind == "cpu":
            last_cpu[line] = tid

    return Trace(slots=slots, hosts=hosts, tasks=tasks, attempts=attempts)
