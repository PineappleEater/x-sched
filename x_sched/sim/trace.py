"""Trace format loader/writer and immutable trace records for offline simulation.

Trace files are JSONL (plain `.jsonl` or gzipped `.jsonl.gz`), one JSON object per line,
with a `"type"` discriminator:
  - `"slot"`: cluster GPU/CPU slots (`slot`, `host`, `pool`, `tier`, `vram`, `gpu`)
  - `"host"` (optional): explicit host CPU/RAM/capabilities (`host`, `pool`, `cpu`, `ram`, `cpu_phys`, `caps`)
  - `"task"`: submitted tasks (`id`, `family`, `line`, `kind`, `req`, `priority`, `filler`,
    `est_s`, `submit_ts`, `pools`, `after`, `items`, `exclusive`, `resumable`)
  - `"attempt"`: historical execution attempts (`task`, `slot`, `tier`, `started_ts`,
    `finished_ts`, `rc`, `D`, `gpu_busy`)
"""
from __future__ import annotations

import gzip
import json
import statistics
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from ..kernel.schema import HostV, Req, SlotV

_LAST_S = 1e11      # the year 5138. A later time is one in milliseconds


@dataclass(frozen=True, slots=True)
class TraceSlot:
    slot: str
    host: str
    pool: str
    tier: str
    vram: float = 0.0
    gpu: bool = True
    state: str = "up"
    acquire_cost: float = 0.0
    boot_s: float = 0.0
    quota_group: str = ""
    resumable_only: bool = False
    host_cpu: float = 0.0
    host_ram: float = 0.0
    host_cpu_phys: float = 0.0
    host_caps: tuple[str, ...] = ()

    @property
    def index(self) -> str | None:
        if not self.gpu or self.tier == "cpu" or self.slot.endswith("/cpu"):
            return None
        return self.slot.split("/", 1)[1] if "/" in self.slot else self.slot

    def to_slot_v(self) -> SlotV:
        return SlotV(
            id=self.slot,
            host=self.host,
            index=self.index,
            tier=self.tier,
            vram=float(self.vram) if self.gpu else 0.0,
            state=self.state,
            acquire_cost=float(self.acquire_cost),
            boot_s=float(self.boot_s),
            quota_group=self.quota_group,
            resumable_only=bool(self.resumable_only),
        )

    def to_row(self) -> dict:
        row = {
            "type": "slot",
            "slot": self.slot,
            "host": self.host,
            "pool": self.pool,
            "tier": self.tier,
            "vram": self.vram,
            "gpu": self.gpu,
        }
        if self.state != "up":
            row["state"] = self.state
        if self.acquire_cost:
            row["acquire_cost"] = self.acquire_cost
        if self.boot_s:
            row["boot_s"] = self.boot_s
        if self.quota_group:
            row["quota_group"] = self.quota_group
        if self.resumable_only:
            row["resumable_only"] = True
        return row


@dataclass(frozen=True, slots=True)
class TraceHost:
    host: str
    pool: str
    cpu: float
    ram: float = 0.0
    cpu_phys: float = 0.0
    caps: tuple[str, ...] = ()
    pools: tuple[str, ...] = ()

    def to_host_v(self) -> HostV:
        readable = frozenset(self.pools) if self.pools else frozenset({self.pool})
        return HostV(
            name=self.host,
            pool=self.pool,
            cpu=float(self.cpu),
            ram=float(self.ram),
            paused=False,
            caps=frozenset(self.caps),
            pools=readable,
            cpu_phys=float(self.cpu_phys or self.cpu),
        )

    def to_row(self) -> dict:
        row = {
            "type": "host",
            "host": self.host,
            "pool": self.pool,
            "cpu": self.cpu,
            "ram": self.ram,
        }
        if self.cpu_phys:
            row["cpu_phys"] = self.cpu_phys
        if self.caps:
            row["caps"] = list(self.caps)
        if self.pools:
            row["pools"] = list(self.pools)
        return row


@dataclass(frozen=True, slots=True)
class TraceTask:
    id: str
    family: str = ""
    line: str = "line-a"
    kind: str = ""
    req: Req = Req()
    priority: int = 5
    filler: bool = False
    est_s: float = 3600.0
    submit_ts: float = 0.0
    pools: tuple[str, ...] | None = None
    after: tuple[str, ...] = ()
    items: int | None = None
    exclusive: bool = False
    resumable: bool = False
    prefer: tuple[str, ...] = ()
    fairness_group: str = ""
    requires_cap: tuple[str, ...] = ()
    max_workers: int = 0
    hosts: tuple[str, ...] | None = None

    @property
    def is_gpu(self) -> bool:
        return self.kind != "cpu" and (self.req.vram > 0.0 or self.exclusive)

    def to_row(self) -> dict:
        row = {
            "type": "task",
            "id": self.id,
            "family": self.family,
            "line": self.line,
            "kind": self.kind,
            "req": {
                "vram": self.req.vram,
                "sm": self.req.sm,
                "cpu": self.req.cpu,
                "ram": self.req.ram,
                **({"gpus": self.req.gpus} if self.req.gpus != 1 else {}),
            },
            "priority": self.priority,
            "filler": self.filler,
            "est_s": self.est_s,
            "submit_ts": self.submit_ts,
            "pools": list(self.pools) if self.pools is not None else None,
            "after": list(self.after),
            "items": self.items,
            "exclusive": self.exclusive,
            "resumable": self.resumable,
        }
        if self.prefer:
            row["prefer"] = list(self.prefer)
        if self.fairness_group:
            row["fairness_group"] = self.fairness_group
        if self.requires_cap:
            row["requires_cap"] = list(self.requires_cap)
        if self.max_workers:
            row["max_workers"] = self.max_workers
        if self.hosts is not None:
            row["hosts"] = list(self.hosts)
        return row


@dataclass(frozen=True, slots=True)
class TraceAttempt:
    task: str
    slot: str = ""
    tier: str = ""
    started_ts: float | None = None
    finished_ts: float | None = None
    rc: int | None = None
    D: Req | None = None
    gpu_busy: float | None = None
    host: str = ""
    state: str = ""

    @property
    def duration_s(self) -> float | None:
        if self.started_ts is None or self.finished_ts is None:
            return None
        d = self.finished_ts - self.started_ts
        return d if d > 0.0 else None

    def to_row(self) -> dict:
        row = {
            "type": "attempt",
            "task": self.task,
            "slot": self.slot,
            "tier": self.tier,
            "started_ts": self.started_ts,
            "finished_ts": self.finished_ts,
            "rc": self.rc,
            "D": (
                {
                    "vram": self.D.vram,
                    "sm": self.D.sm,
                    "cpu": self.D.cpu,
                    "ram": self.D.ram,
                    **({"gpus": self.D.gpus} if self.D.gpus != 1 else {}),
                }
                if self.D is not None
                else None
            ),
            "gpu_busy": self.gpu_busy,
        }
        if self.host:
            row["host"] = self.host
        if self.state:
            row["state"] = self.state
        return row


@dataclass(slots=True)
class Trace:
    slots: list[TraceSlot] = field(default_factory=list)
    hosts: dict[str, TraceHost] = field(default_factory=dict)
    tasks: list[TraceTask] = field(default_factory=list)
    attempts: list[TraceAttempt] = field(default_factory=list)

    def build_cluster_views(self) -> tuple[tuple[SlotV, ...], dict[str, HostV]]:
        """Convert trace slots/hosts into immutable solver `SlotV` and `HostV` views."""
        # Deduplicate slots by id while preserving order (last entry wins).
        by_id: dict[str, TraceSlot] = {}
        for sl in self.slots:
            by_id[sl.slot] = sl
        dedup_slots = list(by_id.values())

        # Count GPUs and gather host metadata from slots.
        gpu_counts: dict[str, int] = {}
        host_pool: dict[str, str] = {}
        host_hints: dict[str, tuple[float, float, float, tuple[str, ...]]] = {}
        for sl in dedup_slots:
            host_pool.setdefault(sl.host, sl.pool)
            if sl.gpu and sl.index is not None:
                gpu_counts[sl.host] = gpu_counts.get(sl.host, 0) + 1
            if sl.host_cpu or sl.host_ram or sl.host_cpu_phys or sl.host_caps:
                prev = host_hints.get(sl.host, (0.0, 0.0, 0.0, ()))
                host_hints[sl.host] = (
                    max(prev[0], sl.host_cpu),
                    max(prev[1], sl.host_ram),
                    max(prev[2], sl.host_cpu_phys),
                    sl.host_caps or prev[3],
                )

        # Infer minimum host CPU/RAM floor only for hosts without explicit TraceHost rows.
        max_task_cpu = max((t.req.cpu for t in self.tasks), default=0.0)
        max_task_ram = max((t.req.ram for t in self.tasks), default=0.0)

        host_views: dict[str, HostV] = {}
        all_hosts = sorted(set(host_pool) | set(self.hosts))
        for hname in all_hosts:
            if hname in self.hosts:
                host_views[hname] = self.hosts[hname].to_host_v()
                continue
            pool = host_pool.get(hname, f"pool:{hname}")
            ng = gpu_counts.get(hname, 0)
            h_cpu, h_ram, h_phys, h_caps = host_hints.get(hname, (0.0, 0.0, 0.0, ()))
            cpu = h_cpu if h_cpu > 0 else max(64.0, 16.0 * ng + 16.0, max_task_cpu + 8.0 * ng)
            cpu_phys = h_phys if h_phys > 0 else cpu
            ram = h_ram if h_ram > 0 else max(256.0, 64.0 * ng + 64.0, max_task_ram + 12.0 * ng)
            host_views[hname] = HostV(
                name=hname,
                pool=pool,
                cpu=float(cpu),
                ram=float(ram),
                paused=False,
                caps=frozenset(h_caps),
                pools=frozenset({pool}),
                cpu_phys=float(cpu_phys),
            )

        slot_views = tuple(
            sl.to_slot_v()
            for sl in sorted(dedup_slots, key=lambda s: (s.host, s.index is None, str(s.index)))
        )
        return slot_views, host_views

    def extract_task_measurements(self) -> tuple[dict[str, tuple[float, str]], dict[str, float]]:
        """Extract measured durations and GPU busy ratios from trace attempts.

        Returns:
            measured_dur: task_id -> (duration_s, tier) from successful attempts (`rc == 0`).
            measured_gpu_busy: task_id -> gpu_busy (0..1), preferring successful attempts.
        """
        ok_durs: dict[str, list[tuple[float, str]]] = {}
        ok_busy: dict[str, list[float]] = {}
        any_busy: dict[str, list[float]] = {}

        for att in self.attempts:
            tid = att.task
            if not tid:
                continue
            gb = att.gpu_busy
            if isinstance(gb, (int, float)) and 0.0 <= float(gb) <= 1.0:
                any_busy.setdefault(tid, []).append(float(gb))
                if att.rc == 0:
                    ok_busy.setdefault(tid, []).append(float(gb))
            if att.rc == 0:
                dur = att.duration_s
                if dur is not None:
                    ok_durs.setdefault(tid, []).append((dur, att.tier or ""))

        measured_dur: dict[str, tuple[float, str]] = {}
        for tid, pairs in ok_durs.items():
            if len(pairs) == 1:
                measured_dur[tid] = pairs[0]
            else:
                # Deterministic median duration; pair with the corresponding attempt's tier.
                pairs_sorted = sorted(pairs, key=lambda x: x[0])
                measured_dur[tid] = pairs_sorted[len(pairs_sorted) // 2]

        measured_gpu_busy: dict[str, float] = {}
        for tid in set(ok_busy) | set(any_busy):
            xs = ok_busy.get(tid) or any_busy[tid]
            measured_gpu_busy[tid] = round(float(statistics.mean(xs)), 4)

        return measured_dur, measured_gpu_busy


def _parse_req(raw: dict | None) -> Req:
    if not isinstance(raw, dict):
        return Req()
    return Req(
        vram=float(raw.get("vram", 0.0) or 0.0),
        sm=float(raw.get("sm", 0.0) or 0.0),
        cpu=float(raw.get("cpu", 1.0) if raw.get("cpu") is not None else 1.0),
        ram=float(raw.get("ram", 0.0) or 0.0),
        gpus=int(raw.get("gpus", 1) if raw.get("gpus") is not None else 1),
    )


def _opt_float(val) -> float | None:
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _opt_int(val) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def trace_from_rows(rows: Iterable[dict]) -> Trace:
    """Build a `Trace` from an iterable of JSONL dictionaries."""
    trace = Trace()
    seen_tasks: dict[str, int] = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        rtype = row.get("type")
        if rtype == "slot":
            slot_id = str(row["slot"])
            host = str(row.get("host") or slot_id.split("/", 1)[0])
            tier = str(row.get("tier") or ("cpu" if slot_id.endswith("/cpu") else "gpu"))
            if "gpu" in row:
                is_gpu = bool(row["gpu"])
            else:
                is_gpu = tier != "cpu" and not slot_id.endswith("/cpu")
            trace.slots.append(
                TraceSlot(
                    slot=slot_id,
                    host=host,
                    pool=str(row.get("pool") or f"pool:{host}"),
                    tier=tier,
                    vram=float(row.get("vram", 0.0) or 0.0),
                    gpu=is_gpu,
                    state=str(row.get("state") or "up"),
                    acquire_cost=float(row.get("acquire_cost", 0.0) or 0.0),
                    boot_s=float(row.get("boot_s", 0.0) or 0.0),
                    quota_group=str(row.get("quota_group") or ""),
                    resumable_only=bool(row.get("resumable_only", False)),
                    host_cpu=float(row.get("host_cpu", 0.0) or 0.0),
                    host_ram=float(row.get("host_ram", 0.0) or 0.0),
                    host_cpu_phys=float(row.get("host_cpu_phys", 0.0) or 0.0),
                    host_caps=tuple(str(c) for c in (row.get("host_caps") or ())),
                )
            )
        elif rtype == "host":
            hname = str(row["host"])
            pool = str(row.get("pool") or f"pool:{hname}")
            trace.hosts[hname] = TraceHost(
                host=hname,
                pool=pool,
                cpu=float(row.get("cpu", 64.0) or 64.0),
                ram=float(row.get("ram", 0.0) or 0.0),
                cpu_phys=float(row.get("cpu_phys", 0.0) or 0.0),
                caps=tuple(str(c) for c in (row.get("caps") or ())),
                pools=tuple(str(p) for p in (row.get("pools") or ())),
            )
        elif rtype == "task":
            tid = str(row["id"])
            raw_pools = row.get("pools")
            pools = tuple(str(p) for p in raw_pools) if raw_pools else None
            raw_hosts = row.get("hosts")
            hosts = tuple(str(h) for h in raw_hosts) if raw_hosts else None
            est_raw = float(row.get("est_s", 3600.0) or 3600.0)
            items_raw = _opt_int(row.get("items"))
            task = TraceTask(
                id=tid,
                family=str(row.get("family") or ""),
                line=str(row.get("line") or "unassigned"),
                kind=str(row.get("kind") or ""),
                req=_parse_req(row.get("req")),
                priority=int(row.get("priority", 5) if row.get("priority") is not None else 5),
                filler=bool(row.get("filler", False)),
                est_s=est_raw if est_raw > 0.0 else 60.0,
                submit_ts=float(row.get("submit_ts", 0.0) or 0.0),
                pools=pools,
                after=tuple(str(p) for p in (row.get("after") or ())),
                items=items_raw if (items_raw is not None and items_raw > 0) else None,
                exclusive=bool(row.get("exclusive", False)),
                resumable=bool(row.get("resumable", False)),
                prefer=tuple(str(p) for p in (row.get("prefer") or ())),
                fairness_group=str(row.get("fairness_group") or ""),
                requires_cap=tuple(str(c) for c in (row.get("requires_cap") or ())),
                max_workers=int(row.get("max_workers", 0) or 0),
                hosts=hosts,
            )
            if tid in seen_tasks:
                trace.tasks[seen_tasks[tid]] = task
            else:
                seen_tasks[tid] = len(trace.tasks)
                trace.tasks.append(task)
        elif rtype == "attempt":
            raw_d = row.get("D")
            trace.attempts.append(
                TraceAttempt(
                    task=str(row.get("task") or ""),
                    slot=str(row.get("slot") or ""),
                    tier=str(row.get("tier") or ""),
                    started_ts=_opt_float(row.get("started_ts")),
                    finished_ts=_opt_float(row.get("finished_ts")),
                    rc=_opt_int(row.get("rc")),
                    D=_parse_req(raw_d) if isinstance(raw_d, dict) else None,
                    gpu_busy=_opt_float(row.get("gpu_busy")),
                    host=str(row.get("host") or ""),
                    state=str(row.get("state") or ""),
                )
            )
    return trace


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Stream JSON objects from a `.jsonl` or `.jsonl.gz` file."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except ValueError as exc:
                raise ValueError(f"line {number} is not JSON: {exc}") from None


def load_trace(path: str | Path) -> Trace:
    """Load a trace from a `.jsonl` or `.jsonl.gz` file. Raises a ValueError that says what is wrong with it."""
    row = None

    def rows():
        nonlocal row
        for row in iter_jsonl(path):
            yield row
    try:
        trace = trace_from_rows(rows())
    except KeyError as exc:
        raise ValueError(f"a row has no {exc}. Slots need `slot`, hosts `host`, and tasks `id`") from None
    except (TypeError, AttributeError) as exc:
        raise ValueError(f"a value of the wrong kind in {json.dumps(row)[:200]} ({exc})") from None
    except (EOFError, zlib.error):
        raise ValueError("the file is damaged, or only a part of it was copied") from None
    if any(task.submit_ts > _LAST_S for task in trace.tasks):
        raise ValueError("submit_ts has to be in seconds, and here it is in milliseconds")
    return trace


def save_trace(trace: Trace, path: str | Path) -> None:
    """Write a `Trace` to a `.jsonl` or `.jsonl.gz` file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "wt", encoding="utf-8") as fh:
        for host in trace.hosts.values():
            fh.write(json.dumps(host.to_row(), ensure_ascii=False) + "\n")
        for sl in trace.slots:
            fh.write(json.dumps(sl.to_row(), ensure_ascii=False) + "\n")
        for t in trace.tasks:
            fh.write(json.dumps(t.to_row(), ensure_ascii=False) + "\n")
        for a in trace.attempts:
            fh.write(json.dumps(a.to_row(), ensure_ascii=False) + "\n")
