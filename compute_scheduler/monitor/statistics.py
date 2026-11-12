"""Pure display annotations; scheduling decisions remain in the pool."""
import math


def finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def throughput(job):
    values = dict(job.get('metrics', {}), **job.get('progress', {}))
    for field, unit in (('tokens_per_s', 'token/s'), ('samples_per_s', 'sample/s')):
        value = values.get(field)
        if finite(value):
            best = values.get('best_' + field)
            return dict(value=value, unit=unit, ratio=value / best if finite(best) and best > 0 else None)
    return None


def annotate(policy, snapshot, previous=None):
    previous = previous or {}
    gates, now = policy['gates'], snapshot['ts']
    continuity = 0 <= now - previous.get('ts', float('-inf')) <= gates['telemetry_max_age_s']
    for name, machine in snapshot['machines'].items():
        for job in snapshot['jobs'].values():
            if job.get('machine') == name:
                job['cpu_measured'] = machine.get('cpu_jobs', {}).get(job['name'])
                job['throughput'] = throughput(job)
        for g, row in machine.get('gpus', {}).items():
            ours = any(j.get('machine') == name and j.get('gpu') == g and j['state'] == 'running'
                       for j in snapshot['jobs'].values())
            eligible = (machine.get('ok') and ours and finite(row.get('external_gib')) and
                        row.get('util', 0) >= gates['opportunity_util_pct'] and
                        row.get('total_gib', 0) > 0 and row['used_gib'] / row['total_gib'] < gates['opportunity_mem_frac'])
            old = previous.get('machines', {}).get(name, {}).get('gpus', {}).get(g, {})
            since = old.get('opportunity_since') if continuity else None
            since = now if since is None else since
            row['opportunity_since'] = since if eligible else None
            row['throughput_opportunity'] = bool(eligible and since is not None and now - since >= gates['opportunity_seconds'])
    return snapshot
