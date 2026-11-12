import copy
import time
from unittest.mock import patch

import pytest

from conftest import snap, spec
from compute_scheduler.adapters.shared_keeper import decide
from compute_scheduler.monitor.statistics import annotate, throughput
from compute_scheduler.monitor.timeline import build
from compute_scheduler.policy.core import Rejected, effective, runtime_edit
from compute_scheduler.pool.admission import cpu_budget, placement
from compute_scheduler.pool.queue import Queue
from compute_scheduler.pool.router import tick
from compute_scheduler.storage import atomic


def keeper(cfg, used, external, old=None, now=1000):
    machine = cfg['machines']['shared-a']
    row = dict(total_gib=48, used_gib=used, external_gib=external, util=95, owned_jobs=2)
    return decide(machine, effective(cfg, 'shared-a'), {'0': row, '1': row},
                  old or {'base':['0'], 'excess':['1']}, True, True, now, cfg['gates'])


def test_total_memory_with_small_external_job_and_debounce(cfg):
    assert keeper(cfg, 28.8, 2)['yield_gpus'] == []
    first = keeper(cfg, 38.4, 2)
    assert first['yield_gpus'] == []
    # Reusing a snapshot is not another inspection cycle.
    assert keeper(cfg, 38.4, 2, first)['yield_gpus'] == []
    second = keeper(cfg, 38.4, 2, first, 1001)
    assert second['yield_gpus'] == ['1']
    assert keeper(cfg, 33.6, 2, second, 1002)['yield_gpus'] == []
    assert keeper(cfg, 36, 2, second, 1002)['yield_gpus'] == []
    # Known small external work does not revoke an acquired card.
    assert keeper(cfg, 28.8, 2)['excess'] == ['1']


def test_no_external_job_or_unknown_ownership_never_yields(cfg):
    old = keeper(cfg, 45, 0)
    assert keeper(cfg, 45, 0, old, 1001)['yield_gpus'] == []
    old = keeper(cfg, 45, None)
    assert keeper(cfg, 45, None, old, 1001)['yield_gpus'] == []


def test_missing_telemetry_cannot_accumulate_pressure_or_idle(cfg):
    first = keeper(cfg, 40, 2)
    assert keeper(cfg, 40, 2, first, 2000)['yield_gpus'] == []
    old = dict(base=[], excess=[], sample_ts=1, idle_since={'0':1})
    row = dict(total_gib=48, used_gib=0, external_gib=0, util=0)
    result = decide(cfg['machines']['shared-a'], effective(cfg,'shared-a'), {'0':row},
                    old, True, True, 1000, cfg['gates'])
    assert result['base'] == []


@pytest.mark.parametrize('field,value',[('used_gib',float('inf')),('used_gib',-1),('total_gib',0),('util',101)])
def test_bad_gpu_readings_cannot_admit_or_trigger_yield(cfg,field,value):
    snapshot=snap();snapshot['gpus']['0'][field]=value
    with pytest.raises(Rejected,match='GPU'):
        placement(cfg,spec(),'desktop',snapshot,{})
    row=dict(snapshot['gpus']['0'],external_gib=2,owned_jobs=1)
    previous=dict(base=[],excess=['0'],sample_ts=999,pressure={'0':1})
    state=decide(cfg['machines']['shared-a'],effective(cfg,'shared-a'),{'0':row},previous,True,True,1000,cfg['gates'])
    assert state['yield_gpus']==[]


def test_only_latest_job_yields_and_marker_is_durable_before_signal(tmp_path, cfg):
    path=tmp_path/'policy.json';atomic(path,cfg)
    queue=Queue(tmp_path/'state',path)
    for name, started in [('older', 1), ('newer', 2)]:
        queue.submit(name, 'true', gpu_gib=2, machines=['shared-a'], resumable=True)
        jobs=queue.load();jobs[name].update(state='running',machine='shared-a',gpu='1',allocated_cpu=1,
                                          started=started,pid=123,pid_start='fixture')
        atomic(queue.path,jobs)
    now=time.time()
    atomic(queue.root/'keepers.json', {'shared-a':dict(base=['0'],excess=['1'],sample_ts=now-1,pressure={'1':1})})
    snapshot=snap(total=48,used=40,now=now)
    snapshot['gpus']['0']=dict(total_gib=48,used_gib=0,external_gib=0,util=0)
    snapshot['gpus']['1']=dict(total_gib=48,used_gib=40,external_gib=2,util=95)
    calls=[]
    def signal(record):
        assert queue.load()[record['name']]['yield_requested'] is True
        calls.append(record['name'])
    with patch('compute_scheduler.pool.router.signal_owned',side_effect=signal), patch('compute_scheduler.pool.router.process_identity',return_value='fixture'):
        tick(queue, {'shared-a':snapshot})
        tick(queue, {'shared-a':snapshot})
    assert calls == ['newer']
    assert not queue.load()['older'].get('yield_requested')


def test_cpu_overcommit_requires_sustained_measurements_and_respects_hard_limit(cfg):
    now=time.time();machine=cfg['machines']['desktop'];par=effective(cfg,'desktop')
    peer=spec(name='peer',state='running',machine='desktop',allocated_cpu=8,started=0)
    snapshot=snap(cpu=12,now=now);snapshot.update(cpu_busy_cores=1,cpu_owned_cores=1,cpu_underuse_since=now-299)
    with pytest.raises(Rejected,match='CPU'):
        placement(cfg,spec(gpu_gib=0,cpu=3),'desktop',snapshot,{'peer':peer},now)
    snapshot['cpu_underuse_since']=now-300
    budget=cpu_budget(machine,par,snapshot,[peer],cfg,now)
    assert budget['overcommit'] and budget['accounting_cap']==12
    assert placement(cfg,spec(gpu_gib=0,cpu=3),'desktop',snapshot,{'peer':peer},now)['allocated_cpu']==3
    with pytest.raises(Rejected,match='CPU'):
        placement(cfg,spec(gpu_gib=0,cpu=5),'desktop',snapshot,{'peer':peer},now)
    snapshot.update(cpu_busy_cores=12,cpu_owned_cores=8)
    with pytest.raises(Rejected,match='CPU'):
        placement(cfg,spec(gpu_gib=0),'desktop',snapshot,{'peer':peer},now)


def test_cpu_underuse_window_resets_on_missing_telemetry(tmp_path,cfg):
    path=tmp_path/'policy.json';atomic(path,cfg);queue=Queue(tmp_path/'state',path)
    queue.submit('busy','true')
    jobs=queue.load();jobs['busy'].update(state='running',machine='desktop',gpu=None,allocated_cpu=8,started=0)
    atomic(queue.path,jobs)
    now=time.time();snapshot=snap(now=now);snapshot.update(cpu_busy_cores=1,cpu_owned_cores=1)
    atomic(queue.root/'keepers.json',{'desktop':dict(cpu_underuse_since=now-1000,sample_ts=now-1000)})
    tick(queue,{'desktop':snapshot},launch=False)
    from compute_scheduler.storage import read
    assert read(queue.root/'keepers.json')['desktop']['cpu_underuse_since']==now
    snapshot.update(ts=now+1,cpu_busy_cores=8,cpu_owned_cores=8)
    tick(queue,{'desktop':snapshot},launch=False)
    assert read(queue.root/'keepers.json')['desktop']['cpu_underuse_since'] is None
    snapshot.update(ts=now+2,cpu_busy_cores=1,cpu_owned_cores=1)
    tick(queue,{'desktop':snapshot},launch=False)
    assert read(queue.root/'keepers.json')['desktop']['cpu_underuse_since']==now+2


def test_policy_can_edit_resource_controls_but_not_permissions(cfg):
    edited=copy.deepcopy(cfg);edited['modes']['normal'].update(yield_mem_frac=.8,cpu_margin=2)
    edited['machines']['desktop'].update(cpu=8,cpu_hard_max=10)
    runtime_edit(cfg,edited)
    edited['machines']['desktop']['cpu_hard_max']=100
    with pytest.raises(Rejected):runtime_edit(cfg,edited)
    edited=copy.deepcopy(cfg);edited['machines']['desktop']['work']='./other'
    with pytest.raises(Rejected,match='locked'):runtime_edit(cfg,edited)


def test_throughput_is_measured_and_missing_is_explicit():
    assert throughput({}) is None
    assert throughput({'progress':{'tokens_per_s':100,'best_tokens_per_s':200}})==dict(value=100,unit='token/s',ratio=.5)
    assert throughput({'metrics':{'samples_per_s':float('nan')}}) is None


def test_opportunity_window_reset_and_pool_ownership(cfg):
    def reading(now, previous=None, used=5, running=True):
        s=dict(ts=now,machines={'desktop':dict(ok=True,gpus={'0':dict(total_gib=24,used_gib=used,external_gib=1,util=95)})},
               jobs={'j':dict(name='j',machine='desktop',gpu='0',state='running' if running else 'done')})
        return annotate(cfg,s,previous)
    s=reading(1000)
    for now in range(1060,2800,60):s=reading(now,s)
    assert not s['machines']['desktop']['gpus']['0']['throughput_opportunity']
    s=reading(2800,s)
    assert s['machines']['desktop']['gpus']['0']['throughput_opportunity']
    assert not reading(5000,s)['machines']['desktop']['gpus']['0']['throughput_opportunity']
    assert not reading(2801,s,running=False)['machines']['desktop']['gpus']['0']['throughput_opportunity']


def test_cpu_timeline_separates_owned_external_booked_and_unknown(cfg):
    a=dict(ts=100,machines={'desktop':dict(gpus={},cpu_total=12,cpu_busy_cores=5,cpu_owned_cores=2)},
           jobs={'j':dict(name='j',machine='desktop',gpu=None,state='running',cpu=4)})
    b=copy.deepcopy(a);b['ts']=120
    timeline,_=build(cfg,{},[a,b],120)
    assert timeline[0]['gpu']=='cpu' and timeline[0]['owned']==2 and timeline[0]['external']==3 and timeline[0]['booked']==4
    b['ts']=1000
    assert build(cfg,{},[a,b],1000)[0][0]['kind']=='unknown'


def test_swap_pressure_only_when_physical_ram_is_low(cfg):
    from compute_scheduler.adapters.memory import pressure
    machine=cfg['machines']['desktop'];machine['memory_floor_gib']=8
    row=dict(memory_free_gib=64,memory_physical_free_gib=64,swap_total_gib=16,swap_free_gib=0)
    assert not pressure(machine,row)
    row.update(memory_free_gib=16,memory_physical_free_gib=16)
    assert pressure(machine,row)
    machine['swap_min_free_gib']=0
    assert not pressure(machine,row)
    row['memory_free_gib']=7
    assert pressure(machine,row)
    row.update(memory_free_gib=32,memory_physical_free_gib=32)
    machine['swap_min_free_gib']=2
    assert not pressure(machine,row)


def test_invalid_policy_keeps_daemon_alive_until_repaired(queue):
    from compute_scheduler.pool.router import run
    from compute_scheduler.storage import read
    queue.submit('queued','true')
    good=queue.policy.load();bad=copy.deepcopy(good);bad['version']=999
    atomic(queue.policy.path,bad)
    class StopFixture(Exception):pass
    sleeps=[]
    def pause(_):
        sleeps.append(1)
        health=read(queue.root/'router-health.json')
        if len(sleeps)==1:
            assert not health['ok'] and 'fix:' in health['error']
            assert queue.load()['queued']['state']=='pending'
            atomic(queue.policy.path,good)
        else:
            assert health['ok']
            raise StopFixture
    with patch('compute_scheduler.pool.router.time.sleep',side_effect=pause), patch('compute_scheduler.pool.router.collect_all',return_value={'desktop':snap()}):
        with pytest.raises(StopFixture):run(queue)
    assert len(sleeps)==2
    deadline=time.monotonic()+5
    while queue.load()['queued']['state'] not in ('done','failed') and time.monotonic()<deadline:time.sleep(.05)
    assert queue.load()['queued']['state']=='done'


def test_node_invalid_policy_fails_before_collect_or_launch(queue):
    from compute_scheduler.pool.worker import guard
    job=queue.submit('guard','true');job.update(machine='desktop',gpu=None,allocated_cpu=1,gpu_fraction=0)
    bad=queue.policy.load();bad['version']=999
    with patch('compute_scheduler.pool.worker.collect') as collect:
        with pytest.raises(Rejected):guard(bad,job,{'guard':job})
    collect.assert_not_called()


def test_node_memory_pressure_reaches_router_guard_and_monitor(queue):
    from compute_scheduler.pool.worker import guard
    from compute_scheduler.monitor.server import App
    queue.submit('waiting','true')
    snapshot=snap();snapshot['mem_low']=True
    jobs=tick(queue,{'desktop':snapshot},launch=False)
    reason=jobs['waiting']['reason']
    assert jobs['waiting']['state']=='pending' and 'memory pressure' in reason and 'plan' not in jobs['waiting']
    job=dict(jobs['waiting'],machine='desktop',gpu=None,allocated_cpu=1,gpu_fraction=0)
    with patch('compute_scheduler.pool.worker.collect',return_value=snapshot):
        with pytest.raises(Rejected,match='memory pressure'):guard(queue.policy.load(),job,{'waiting':job})
    app=App(queue.policy.path,queue.root)
    with patch('compute_scheduler.monitor.server.collect_all',return_value={'desktop':snapshot}):
        displayed=app.snapshot()
    assert displayed['jobs']['waiting']['reason']==reason
