"""Regenerate portable synthetic example policies."""
import copy
import json
from pathlib import Path


def machine(adapter='local', gpus=None, shared=False):
    gpus = gpus if gpus is not None else {'0': 24}
    return dict(adapter=adapter, mode='normal', priority=1, probe_rank=1, gpu_priority={g: 5 for g in gpus},
                gpus=gpus, cpu=8, cpu_hard_max=12, memory_floor_gib=1, data={}, work='.',
                python='python3', shared=shared, base_cards=min(1, len(gpus)), max_cards=len(gpus),
                allow_jobs=adapter != 'colab', ssh='', colab_cli='colab', ledger='', disk_min_gib=1)


def policy(machines):
    modes = {}
    for name, frac, cpu_frac, margin, stack, gap, idle in [
            ('conservative', .7, .5, 2, 1, 30, 900), ('normal', .85, .8, 1, 3, 10, 600),
            ('aggressive', .95, 1, 1, 6, 0, 300)]:
        modes[name] = dict(gpu_mem_frac=frac, cpu_frac=cpu_frac, cpu_margin=1, gpu_margin_gib=margin,
                           stack_max=stack, start_gap_s=gap, idle_mem_gib=1, idle_util_pct=10,
                           idle_seconds=idle, yield_mem_frac=.75)
    return dict(version=1, revision=0, modes=modes, machines=machines,
                hard_limits={n: dict(gpus=list(m['gpus']), gpu_gib=max(m['gpus'].values(), default=0),
                                     cpu=m['cpu_hard_max'], max_cards=m['max_cards'], excess_resumable_only=True)
                             for n, m in machines.items()},
                gates=dict(probe_hours=1, family_size=3, min_gpu_busy_ratio=.7, min_util_pct=50,
                           peak_request_factor=1.5, peak_account_factor=1.1, peak_margin_gib=1,
                           telemetry_max_age_s=60, recent_launch_s=180, probe_max_age_s=86400))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1] / 'examples'
    minimal = policy({'desktop': machine(gpus={})})
    (root / 'single-machine.json').write_text(json.dumps(minimal, indent=2) + '\n')
    lab = {'shared-a': machine('ssh_nvidia', {'0': 48, '1': 48}, True),
           'shared-b': machine('ssh_nvidia', {'0': 80, '1': 80}, True),
           'desktop': machine(), 'notebook': machine('colab', {})}
    for n in ('shared-a', 'shared-b'):
        lab[n]['ssh'] = n + '.example'
        lab[n]['work'] = '/srv/lab/jobs'
        lab[n]['data'] = {'demo_train': '/srv/lab/data/train'}
        lab[n]['priority'] = 2
        lab[n]['probe_rank'] = 2 if n == 'shared-a' else 1
    (root / 'laboratory.json').write_text(json.dumps(policy(lab), indent=2) + '\n')
