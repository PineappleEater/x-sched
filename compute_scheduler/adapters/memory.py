"""Swap pressure matters only while physical RAM is also constrained."""
import math


def pressure(machine, snapshot):
    keys = ('memory_free_gib', 'memory_physical_free_gib', 'swap_total_gib', 'swap_free_gib')
    values = [snapshot.get(k) for k in keys]
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values):
        return True
    available, physical, swap_total, swap_free = values
    return (available < machine['memory_floor_gib'] or
            (physical < machine['swap_check_below_gib'] and swap_total > 0 and
             swap_free < machine['swap_min_free_gib']))
