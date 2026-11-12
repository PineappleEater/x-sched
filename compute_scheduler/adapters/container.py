"""Read cgroup v2 quotas instead of assuming host-sized resources."""
from pathlib import Path


def limits(root='/sys/fs/cgroup'):
    root = Path(root)
    out = {}
    try:
        quota, period = (root / 'cpu.max').read_text().split()
        if quota != 'max':
            out['cpu'] = float(quota) / float(period)
    except (OSError, ValueError, ZeroDivisionError):
        pass
    try:
        maximum = (root / 'memory.max').read_text().strip()
        if maximum != 'max':
            out['memory_free_gib'] = max(0, int(maximum) - int((root / 'memory.current').read_text())) / 2**30
    except (OSError, ValueError):
        pass
    return out
