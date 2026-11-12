"""Read active CPU time rather than load averages, which also count I/O waits."""
import os
from pathlib import Path
import time


def cpu_counters(text, cpu_ids):
    rows = {}
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
            rows[int(fields[0][3:])] = [int(v) for v in fields[1:9]]
    selected = [rows[i] for i in cpu_ids]
    if not selected or any(len(v) != 8 or min(v) < 0 for v in selected):
        raise ValueError('incomplete CPU counters')
    # guest and guest_nice already belong to user/nice: do not count twice.
    return sum(sum(v) for v in selected), sum(v[3] + v[4] for v in selected)


def owned_counters(root, group=None, names=None):
    ticks = {}
    for path in Path(root).iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.geteuid():
                continue
            if group is not None and (path / 'cgroup').read_text() != group:
                continue
            tag = next((v for v in (path / 'environ').read_bytes().split(b'\0')
                        if v.startswith(b'COMPUTE_SCHEDULER_JOB=')), None)
            if tag is None:
                continue
            fields = (path / 'stat').read_text().rsplit(') ', 1)[1].split()
            # Pair PID with start time so PID reuse cannot create a CPU spike.
            ticks[(path.name, fields[19])] = int(fields[11]) + int(fields[12])
            if names is not None:
                names[(path.name, fields[19])] = tag.split(b'=', 1)[1].decode(errors='replace')
        except (OSError, ValueError, IndexError):
            # Unreadable ownership is never credited as pool CPU consumption.
            continue
    return ticks


def usage_usec(root):
    fields = dict(line.split() for line in (Path(root) / 'cpu.stat').read_text().splitlines())
    value = int(fields['usage_usec'])
    if value < 0:
        raise ValueError('invalid cgroup CPU counter')
    return value


def sample(cpu_ids=None, quota=None, interval=.1, proc_root='/proc', cgroup_root='/sys/fs/cgroup'):
    cpu_ids = set(os.sched_getaffinity(0)) if cpu_ids is None else set(cpu_ids)
    total = min(len(cpu_ids), quota) if quota is not None else len(cpu_ids)
    if total <= 0:
        raise ValueError('no CPU capacity')
    root = Path(proc_root)
    group = (root / 'self' / 'cgroup').read_text() if quota is not None else None
    def read():
        counters = cpu_counters((root / 'stat').read_text(), cpu_ids)
        names = {}
        owned = owned_counters(root, group, names)
        usage = usage_usec(cgroup_root) if quota is not None else None
        return counters, owned, usage, time.monotonic(), names
    a, before, group_a, start, _ = read()
    time.sleep(interval)
    b, after, group_b, end, names = read()
    elapsed = end - start
    if elapsed <= 0 or b[0] <= a[0] or b[1] < a[1]:
        raise ValueError('CPU sample did not advance')
    if quota is not None:
        if group_b < group_a:
            raise ValueError('cgroup CPU counter reset')
        busy = (group_b - group_a) / 1e6 / elapsed
    else:
        busy = total * (1 - (b[1] - a[1]) / (b[0] - a[0]))
    busy = min(total, max(0, busy))
    jobs = {}
    for k, v in after.items():
        if k in before:
            name = names[k]
            jobs[name] = jobs.get(name, 0) + max(0, v - before[k]) / os.sysconf('SC_CLK_TCK') / elapsed
    owned = sum(jobs.values())
    scale = min(1, busy / owned) if owned else 1
    return dict(cpu_total=total, cpu_busy_cores=busy, cpu_owned_cores=min(busy, owned),
                cpu_jobs={n: v * scale for n, v in jobs.items()})
