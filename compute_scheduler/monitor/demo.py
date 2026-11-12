"""Deterministic, entirely synthetic lab. No deployment facts or network access."""
import copy
import time
from compute_scheduler.policy.core import validate


def policy():
    # Packaged standalone demo fixture; no dependency on repository examples.
    modes = {}
    for name, frac, cf, stack, wait in [('conservative', .7, .5, 1, 900), ('normal', .85, .8, 3, 600), ('aggressive', .95, 1, 6, 300)]:
        modes[name] = dict(gpu_mem_frac=frac, cpu_frac=cf, cpu_margin=1, gpu_margin_gib=1,
                           stack_max=stack, start_gap_s=0, idle_mem_gib=1, idle_util_pct=10,
                           idle_seconds=wait, yield_mem_frac=.75)
    machines = {}
    for name, total, count, cpu, adapter in [('desktop', 24, 1, 12, 'local'), ('shared-a', 48, 2, 32, 'ssh_nvidia'),
                                             ('shared-b', 80, 2, 48, 'ssh_nvidia'), ('notebook', 16, 1, 8, 'colab')]:
        gpus = {str(g): total for g in range(count)}
        machines[name] = dict(adapter=adapter, mode='normal', priority=1, probe_rank=1, gpu_priority={g: 5 for g in gpus},
                              gpus=gpus, cpu=cpu, cpu_hard_max=cpu, memory_floor_gib=1, data={'demo_train': './data/train'},
                              work='.', python='python3', shared=name.startswith('shared'), base_cards=1,
                              max_cards=count, allow_jobs=adapter != 'colab', ssh=name + '.example',
                              colab_cli='colab', ledger='', disk_min_gib=1,
                              swap_check_below_gib=32, swap_min_free_gib=2)
    return validate(dict(version=1, revision=0, modes=modes, machines=machines,
                         gates=dict(probe_hours=1, family_size=3, min_gpu_busy_ratio=.7, min_util_pct=50,
                                    peak_request_factor=1.5, peak_account_factor=1.1, peak_margin_gib=1,
                                    telemetry_max_age_s=60, recent_launch_s=180, probe_max_age_s=86400,
                                    yield_samples=2, yield_grace_s=300, cpu_underuse_frac=.6,
                                    cpu_underuse_seconds=300, cpu_overcommit_factor=1.5, cpu_min_charge_frac=.2,
                                    opportunity_util_pct=80, opportunity_mem_frac=.4, opportunity_seconds=1800),
                         hard_limits={n: dict(gpus=list(m['gpus']), gpu_gib=max(m['gpus'].values()), cpu=m['cpu'],
                                               max_cards=m['max_cards'], excess_resumable_only=True) for n, m in machines.items()}))


def snapshot(p=None, now=None):
    p = copy.deepcopy(p or policy())
    now = time.time() if now is None else now
    anchor = int(now // 3600) * 3600
    machines, jobs, timeline = {}, {}, []
    teams = ['vision', 'language', 'signals']
    for i, (name, m) in enumerate(p['machines'].items()):
        gpus = {}
        for k, (g, cap) in enumerate(m['gpus'].items()):
            busy = (i + k) % 3 != 2
            gpus[g] = dict(total_gib=cap, used_gib=cap * (.62 if busy else .06), util=87 if busy else 2,
                            temperature=64, external_gib=cap * .06, owned_jobs=int(busy))
            for slot in range(6):
                start, end = anchor - (6 - slot) * 3600, anchor - (5 - slot) * 3600
                if (slot + i + k) % 4 == 0:
                    kind, label, team = 'idle', 'Idle', ''
                elif slot == 1 and i == 1:
                    kind, label, team = 'external', 'External', ''
                else:
                    kind, label, team = 'job', f'run-{i}{k}-{slot}', teams[(i + slot) % 3]
                timeline.append(dict(machine=name, gpu=g, start=start, end=end, name=label, team=team,
                                     kind=kind, memory_gib=cap * .6, total_gib=cap, estimated=False))
            if busy:
                n = f'train-{i}-{g}'
                done = 240 + int(now) % 120
                jobs[n] = dict(name=n, machine=name, gpu=g, state='running', gpu_gib=cap * .6, cpu=4,
                               started=anchor-1200, est_h=1, after=[], needs=[],
                               progress=dict(done=done, total=800, samples_per_s=120+i*15, best_samples_per_s=180), team=teams[i % 3])
                timeline.append(dict(machine=name, gpu=g, start=anchor, end=anchor+5400, name=n, team=teams[i % 3],
                                     kind='job', memory_gib=cap*.6, total_gib=cap, estimated=True,
                                     throughput=dict(value=120+i*15,unit='sample/s',ratio=(120+i*15)/180)))
            timeline.append(dict(machine=name, gpu=g, start=anchor+5700, end=anchor+7800, name='planned-grid', team=teams[(i+1)%3],
                                 kind='plan', memory_gib=cap*.4, total_gib=cap, estimated=True))
        for slot in range(6):
            timeline.append(dict(machine=name,gpu='cpu',start=anchor-(6-slot)*3600,end=anchor-(5-slot)*3600,
                                 kind='cpu',name='CPU',owned=m['cpu']*.25,external=m['cpu']*.15,booked=m['cpu']*.5,
                                 memory_gib=0,total_gib=m['cpu'],estimated=False))
        machines[name] = dict(ok=True, ts=now, gpus=gpus, cpu_total=m['cpu'], cpu_load=m['cpu']*.56,
                              cpu_busy_cores=m['cpu']*.4,cpu_owned_cores=m['cpu']*.25,
                              memory_free_gib=64, disk_free_gib=512, **(dict(sessions=[{'name':'demo-session'}], cu_used=42) if m['adapter']=='colab' else {}))
    jobs['eval-pending'] = dict(name='eval-pending', state='pending', reason='CPU capacity exhausted', after=[], gpu_gib=0, cpu=8)
    return dict(ts=now, demo=True, machines=machines, jobs=jobs, timeline=timeline, unscheduled=[])
