import copy
import time
import pytest
from compute_scheduler.monitor.demo import policy
from compute_scheduler.policy.core import validate
from compute_scheduler.pool.queue import Queue
from compute_scheduler.storage import atomic


@pytest.fixture
def cfg():
    p = policy()
    for m in p['machines'].values():
        m['disk_min_gib'] = 0
        m['memory_floor_gib'] = 0
    return p


@pytest.fixture
def queue(tmp_path, cfg):
    p = copy.deepcopy(cfg)
    p['machines'] = {'desktop': p['machines']['desktop']}
    p['hard_limits'] = {'desktop': p['hard_limits']['desktop']}
    m = p['machines']['desktop']; m.update(gpus={}, gpu_priority={}, max_cards=0, base_cards=0, work=str(tmp_path))
    p['hard_limits']['desktop'].update(gpus=[], gpu_gib=0, max_cards=0)
    path = tmp_path / 'policy.json'; atomic(path, validate(p))
    return Queue(tmp_path / 'state', path)


def snap(total=24, used=0, cpu=12, load=0, now=None):
    return dict(ok=True, ts=time.time() if now is None else now, cpu_total=cpu, cpu_load=load,
                memory_free_gib=100, disk_free_gib=100, gpus={'0':dict(total_gib=total, used_gib=used, util=0)})


def spec(name='job', **kwargs):
    d = dict(name=name, script='true', gpu_gib=1, cpu=1, cpu_max=0, processes=1, memory_gib=0,
             machines=['desktop'], needs=[], after=[], anywhere=False, resumable=False, priority=5,
             est_h=0, probe='', is_probe=False, util_waiver='', entrypoint='', model='', state='pending',
             submitted=time.time(), metrics={})
    d.update(kwargs); return d
