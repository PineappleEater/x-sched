"""Shared admission logic used at submit, routing and immediately before launch."""
import math
import re
import time
from compute_scheduler.policy.core import effective, number, require


def family(name):
    return re.sub(r'(?:-[fs]\d+)+$', '', name)


def candidates(p, job):
    names = job.get('machines') or list(p['machines'])
    require(set(names) <= set(p['machines']), 'unknown machine', 'use configured machine names')
    return [n for n in names if p['machines'][n]['allow_jobs'] and
            set(job['needs']) <= set(p['machines'][n]['data'])]


def validate_job(p, job, jobs, now=None):
    now = time.time() if now is None else now
    require(isinstance(job['name'], str) and bool(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,95}', job['name'])),
            'invalid job name', 'use a short identifier without paths')
    number(job['gpu_gib'], 'GPU request')
    for k in ('cpu', 'processes'):
        number(job[k], k, 1, integer=True)
    number(job['cpu_max'], 'CPU maximum', integer=True)
    require(not job['cpu_max'] or job['cpu_max'] >= job['cpu'], 'CPU maximum below minimum', 'increase cpu-max')
    require(job['cpu'] >= job['processes'], 'CPU request below process count', 'request CPU for every worker')
    require(not job['cpu_max'] or not job['gpu_gib'], 'elastic CPU on GPU job', 'use fixed CPU for GPU jobs')
    number(job['est_h'], 'estimated hours')
    number(job['memory_gib'], 'host memory')
    require(type(job['resumable']) is bool, 'invalid resumable flag', 'use a boolean')
    number(job['priority'], 'job priority', 1, integer=True)
    require(job['priority'] <= 9, 'invalid job priority', 'use 1..9')
    require(len(job['after']) == len(set(job['after'])), 'duplicate dependencies', 'list dependencies once')
    require(job['name'] not in job['after'] and all(n in jobs for n in job['after']),
            'missing or cyclic dependency', 'submit upstream jobs first')
    # Existing records are immutable except state; upstream-first insertion prevents cycles.
    names = candidates(p, job)
    require(bool(names), 'no permitted machine has all data labels', 'declare every data path via --needs or deploy the data')
    names = [n for n in names if job['cpu'] <= effective(p, n)['cpu_hard_max'] and
             (not job['gpu_gib'] or any(job['gpu_gib'] <= c for c in effective(p, n)['gpus'].values()))]
    require(bool(names), 'request exceeds configured capacity', 'reduce request or select a permitted machine')
    gates = p['gates']
    peers = sum(family(j['name']) == family(job['name']) for j in jobs.values()) + (job['name'] not in jobs)
    if job['gpu_gib']:
        probe = jobs.get(job.get('probe'))
        evidence = probe.get('metrics', {}) if probe else {}
        valid = probe and probe['state'] == 'done' and probe.get('is_probe') and not probe.get('util_waiver')
        valid = valid and now - probe.get('ended', 0) <= gates['probe_max_age_s']
        valid = valid and probe.get('entrypoint') == job['entrypoint'] and probe.get('model') == job['model']
        valid = valid and probe.get('machine') in names
        if valid:
            slowest_rank = max(p['machines'][n]['probe_rank'] for n in names)
            valid = p['machines'][probe['machine']]['probe_rank'] == slowest_rank
        if valid:
            busy, util, peak = (evidence.get(k, -1) for k in ('gpu_busy_ratio', 'util_pct', 'peak_gib'))
            valid = all(type(x) in (float, int) and math.isfinite(x) for x in (busy, util, peak))
            valid = valid and gates['min_gpu_busy_ratio'] <= busy <= 1 and gates['min_util_pct'] <= util <= 100 and peak > 0
        if not job.get('is_probe') and not job.get('util_waiver'):
            needs_probe = job['est_h'] >= gates['probe_hours'] or peers >= gates['family_size']
            require(not needs_probe or valid, 'completed matching performance probe required',
                    'run a probe on the slowest candidate with the same entrypoint/model, or provide an authorized waiver')
            if valid:
                require(job['gpu_gib'] >= evidence['peak_gib'] * gates['peak_request_factor'],
                        'request below measured peak safety factor', 'request measured peak times policy factor')
        if job.get('is_probe'):
            require(bool(job['entrypoint']) and '--perf-probe' in job['script'], 'probe entrypoint missing',
                    'use the production entrypoint with --perf-probe')


def accounted(job, p):
    peak = job.get('metrics', {}).get('peak_gib', job.get('peak_bound_gib'))
    if type(peak) not in (int, float) or not math.isfinite(peak) or peak <= 0:
        return job['gpu_gib']
    return min(job['gpu_gib'], peak * p['gates']['peak_account_factor'] + p['gates']['peak_margin_gib'])


def cpu_capacity(machine, params, snapshot, running, p, now):
    return cpu_budget(machine, params, snapshot, running, p, now)['accounting_cap']


def cpu_budget(machine, params, snapshot, running, p, now):
    reserved = sum(j['allocated_cpu'] for j in running)
    recent = sum(j['allocated_cpu'] for j in running if now - j.get('started', now) < p['gates']['recent_launch_s'])
    observed = snapshot.get('cpu_busy_cores', snapshot.get('cpu_load', float('inf')))
    owned = snapshot.get('cpu_owned_cores', reserved)
    total = snapshot.get('cpu_total', 0)
    outside = max(0, observed - owned)
    elastic = min(params['cpu_hard_max'], total - outside - params['cpu_margin'])
    # Charge only the part of recent launches not yet visible in active CPU time.
    # Older snapshots use the conservative legacy reservation charge.
    unseen = max(0, recent - owned) if 'cpu_busy_cores' in snapshot else recent
    overcommit = reserved + total - params['cpu_margin'] - observed - unseen
    # The base target is never a right to displace external load. Both the
    # elastic target and recent-launch headroom must fit actual capacity.
    if 'cpu_busy_cores' not in snapshot:
        cap = max(0, int(min(params['cpu_hard_max'], elastic, overcommit)))
        return dict(physical_cap=cap, accounting_cap=cap, ratio=1, overcommit=False)
    physical = max(0, min(params['cpu_hard_max'], total - outside - params['cpu_margin']))
    gates = p['gates']
    since = snapshot.get('cpu_underuse_since')
    enabled = (reserved > 0 and owned < gates['cpu_underuse_frac'] * reserved and
               type(since) in (int, float) and math.isfinite(since) and
               0 <= since <= now - gates['cpu_underuse_seconds'])
    ratio = min(1, max(gates['cpu_min_charge_frac'], owned / reserved)) if enabled else 1
    # Deployment CPU is an absolute accounting limit even when a mode permits
    # borrowing above its physical target. Observed load must still fit below it.
    book_limit = min(machine['cpu_hard_max'], physical * gates['cpu_overcommit_factor']) if enabled else physical
    headroom = max(0, physical - owned - unseen)
    cap = max(0, int(min(book_limit, reserved + headroom / ratio)))
    return dict(physical_cap=physical, accounting_cap=cap, ratio=ratio, overcommit=bool(enabled))


def placement(p, job, name, snap, jobs, now=None):
    now = time.time() if now is None else now
    require(name in candidates(p, job), 'machine/data restriction', 'select a permitted machine with all labels')
    require(snap.get('ok') and 0 <= now - snap.get('ts', 0) <= p['gates']['telemetry_max_age_s'],
            'missing or stale telemetry', 'refresh node telemetry')
    for key in ('memory_free_gib', 'disk_free_gib', 'cpu_total', 'cpu_load'):
        value = snap.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                'invalid resource telemetry', 'refresh complete finite node telemetry')
    if 'cpu_busy_cores' in snap or 'cpu_owned_cores' in snap:
        values = [snap.get(k) for k in ('cpu_busy_cores', 'cpu_owned_cores')]
        require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in values)
                and values[1] <= values[0] <= snap['cpu_total'],
                'invalid resource telemetry', 'refresh consistent active and owned CPU counters')
    require(not snap.get('mem_low'), 'node memory pressure', 'wait for memory recovery')
    m, par = p['machines'][name], effective(p, name)
    running = [j for j in jobs.values() if j['state'] in ('running', 'placed') and j.get('machine') == name and j['name'] != job['name']]
    # Starts sharing one snapshot have not necessarily allocated their working
    # sets yet. Reserve their host memory until the telemetry catch-up horizon.
    recent_memory = sum(j['memory_gib'] for j in running
                        if now - j.get('started', now) < p['gates']['recent_launch_s'])
    require(snap['memory_free_gib'] >= m['memory_floor_gib'] + job['memory_gib'] + recent_memory,
            'insufficient host memory', 'reduce concurrency or memory request')
    require(snap.get('disk_free_gib', 0) >= m['disk_min_gib'], 'disk below floor', 'free only owned regenerable outputs')
    reserved = sum(j['allocated_cpu'] for j in running)
    cap = cpu_capacity(m, par, snap, running, p, now)
    allocated_cpu = min(job['cpu_max'] or job['cpu'], cap - reserved)
    require(allocated_cpu >= job['cpu'], 'CPU capacity exhausted', 'wait for capacity or reduce workers')
    if not job['gpu_gib']:
        return dict(machine=name, gpu=None, allocated_cpu=allocated_cpu, gpu_fraction=0)
    last = max((j.get('started', now) for j in running), default=0)
    require(now - last >= par['start_gap_s'], 'launch interval active', 'wait for the configured launch interval')
    active_cards = {j['gpu'] for j in running if j.get('gpu') is not None}
    options = []
    base = set(snap.get('base', []))
    excess = set(snap.get('excess', []))
    for g, capacity in par['gpus'].items():
        if g not in snap.get('gpus', {}) or (g not in active_cards and len(active_cards) >= par['max_cards']):
            continue
        row = snap['gpus'][g]
        readings = [row.get(k) for k in ('total_gib', 'used_gib', 'util')]
        if not (all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in readings)
                and readings[0] > 0 and readings[1] <= readings[0] and readings[2] <= 100):
            continue
        if m['shared'] and (g not in base and (g not in excess or not job['resumable'])):
            continue
        peers = [j for j in running if j.get('gpu') == g]
        if len(peers) >= par['stack_max']:
            continue
        booked = sum(accounted(j, p) for j in peers)
        observed = row['used_gib']
        # Do not deduct observed use and reservations twice. Physical headroom remains separate.
        free = min(capacity - max(booked, observed), row['total_gib'] - observed - par['gpu_margin_gib'])
        if accounted(job, p) <= free:
            options.append((bool(peers), m['gpu_priority'][g], int(g), g, row['total_gib']))
    require(bool(options), 'no eligible GPU has headroom', 'wait, reduce memory, or use resumable work on excess cards')
    _, _, _, g, total = min(options)
    return dict(machine=name, gpu=g, allocated_cpu=allocated_cpu, gpu_fraction=accounted(job, p) / total)
