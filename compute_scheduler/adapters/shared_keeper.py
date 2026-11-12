"""Pure shared-card decisions. Caller may signal only verified owned process groups."""
import math


def decide(machine, parameters, gpus, previous, demand, resumable_demand, now, gates):
    if 'sample_ts' in previous and not 0 <= now - previous['sample_ts'] <= gates['telemetry_max_age_s']:
        # A telemetry outage is unknown time, never evidence of idleness or pressure.
        previous = dict(previous, idle_since={}, pressure={})
    idle_since = dict(previous.get('idle_since', {}))
    base = [g for g in previous.get('base', []) if g in gpus and g in machine['gpus']]
    yielded = []
    pressure = {}
    fresh = now > previous.get('sample_ts', float('-inf'))
    for g, row in gpus.items():
        values = [row.get(k) for k in ('total_gib', 'used_gib', 'util')]
        if not (all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                and 0 < values[0] and values[1] <= values[0] and values[2] <= 100):
            idle_since.pop(g, None)
            pressure[g] = 0
            continue
        external = row.get('external_gib')
        known = type(external) in (int, float) and math.isfinite(external) and external >= 0
        idle = (external if known else row['used_gib']) <= parameters['idle_mem_gib'] and row['util'] <= parameters['idle_util_pct']
        if idle:
            idle_since.setdefault(g, now)
        else:
            idle_since.pop(g, None)
        over = (g not in base and known and external > 0 and
                row['used_gib'] > row['total_gib'] * parameters['yield_mem_frac'])
        pressure[g] = previous.get('pressure', {}).get(g, 0) + int(fresh) if over else 0
        if pressure[g] >= gates['yield_samples']:
            yielded.append(g)
    candidates = sorted((g for g in machine['gpus'] if g in idle_since and now - idle_since[g] >= parameters['idle_seconds']),
                        key=lambda g: (machine['gpu_priority'][g], int(g)))
    if demand:
        base += [g for g in candidates if g not in base][:max(0, machine['base_cards'] - len(base))]
    else:
        base = [g for g in base if gpus[g].get('owned_jobs', 0)]
    # An acquired excess card stays eligible while our jobs run alongside small
    # external jobs. Memory admission, not instantaneous utilization, limits stacking.
    acquired = set(previous.get('excess', [])) | {g for g, row in gpus.items() if row.get('owned_jobs', 0)}
    retained = [g for g in sorted(acquired) if g in machine['gpus'] and g in gpus
                and gpus[g].get('owned_jobs', 0) and g not in base and g not in yielded]
    eligible = retained + [g for g in candidates if g not in base and g not in yielded and g not in retained]
    excess = eligible[:max(0, parameters['max_cards'] - len(base))] if resumable_demand else retained
    return dict(base=base, excess=excess, yield_gpus=yielded, idle_since=idle_since,
                pressure=pressure, sample_ts=now, last_yield=previous.get('last_yield', {}))
