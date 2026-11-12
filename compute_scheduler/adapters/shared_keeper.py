"""Pure shared-card decisions. Caller may signal only verified owned process groups."""


def decide(machine, parameters, gpus, previous, demand, resumable_demand, now):
    idle_since = dict(previous.get('idle_since', {}))
    base = [g for g in previous.get('base', []) if g in gpus and g in machine['gpus']]
    yielded = []
    for g, row in gpus.items():
        idle = row.get('external_gib', row['used_gib']) <= parameters['idle_mem_gib'] and row['util'] <= parameters['idle_util_pct']
        if idle:
            idle_since.setdefault(g, now)
        else:
            idle_since.pop(g, None)
        if g not in base and row.get('external_gib') is not None and row['external_gib'] >= row['total_gib'] * parameters['yield_mem_frac']:
            yielded.append(g)
    candidates = sorted((g for g in machine['gpus'] if g in idle_since and now - idle_since[g] >= parameters['idle_seconds']),
                        key=lambda g: (machine['gpu_priority'][g], int(g)))
    if demand:
        base += [g for g in candidates if g not in base][:max(0, machine['base_cards'] - len(base))]
    else:
        base = [g for g in base if gpus[g].get('owned_jobs', 0)]
    excess = [g for g in candidates if g not in base and g not in yielded][:max(0, parameters['max_cards'] - len(base))] if resumable_demand else []
    return dict(base=base, excess=excess, yield_gpus=yielded, idle_since=idle_since)
