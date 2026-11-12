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


def owned_counters(root, group=None):
    ticks = {}
    for path in Path(root).iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != os.geteuid():
                continue
            if group is not None and (path / 'cgroup').read_text() != group:
                continue
            if not any(v.startswith(b'COMPUTE_SCHEDULER_JOB=')
                       for v in (path / 'environ').read_bytes().split(b'\0')):
                continue
            fields = (path / 'stat').read_text().rsplit(') ', 1)[1].split()
            # Pair PID with start time so PID reuse cannot create a CPU spike.
            ticks[(path.name, fields[19])] = int(fields[11]) + int(fields[12])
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
        owned = owned_counters(root, group)
        usage = usage_usec(cgroup_root) if quota is not None else None
        return counters, owned, usage, time.monotonic()
    a, before, group_a, start = read()
    time.sleep(interval)
    b, after, group_b, end = read()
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
    owned = sum(max(0, v - before[k]) for k, v in after.items() if k in before)
    owned /= os.sysconf('SC_CLK_TCK') * elapsed
    return dict(cpu_total=total, cpu_busy_cores=busy, cpu_owned_cores=min(busy, owned))
