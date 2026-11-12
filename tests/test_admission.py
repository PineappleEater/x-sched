import copy
import time
import pytest
from conftest import snap,spec
from compute_scheduler.policy.core import Rejected,effective
from compute_scheduler.pool.admission import accounted,candidates,cpu_capacity,family,placement,validate_job


def test_peak_accounting_never_double_deduct(cfg):
    peer=spec(name='peer',state='running',machine='desktop',gpu='0',allocated_cpu=1,started=0,gpu_gib=8,metrics={'peak_gib':4})
    # observed 8 + requested 8 must not be treated as 16.
    assert placement(cfg,spec(gpu_gib=10),'desktop',snap(used=8),{'peer':peer})['gpu']=='0'
    assert accounted(peer,cfg)==pytest.approx(5.4)
    assert peer['gpu_gib']==8


def test_physical_memory_separate_floor(cfg):
    with pytest.raises(Rejected,match='GPU'):
        placement(cfg,spec(gpu_gib=10),'desktop',snap(used=16),{})


@pytest.mark.parametrize('age',[61,1000,-5])
def test_stale_or_future_telemetry(cfg,age):
    with pytest.raises(Rejected,match='telemetry'):
        placement(cfg,spec(),'desktop',snap(now=time.time()-age),{})


def test_needs_and_licence_intersection(cfg):
    cfg['machines']['shared-a']['data']={'train':'./train'}
    j=spec(machines=[],needs=['train'])
    assert candidates(cfg,j)==['shared-a']
    with pytest.raises(Rejected,match='data'):
        validate_job(cfg,spec(needs=['absent']),{})


def test_cpu_dynamic_ceiling_and_recent_charge(cfg):
    m=cfg['machines']['desktop'];p=effective(cfg,'desktop')
    assert cpu_capacity(m,p,snap(cpu=32),[],cfg,time.time())==9
    peer=spec(state='running',allocated_cpu=8,started=time.time())
    cap=cpu_capacity(m,p,snap(cpu=12,load=8),[peer],cfg,time.time())
    assert cap<=12
    with pytest.raises(Rejected,match='CPU'):
        placement(cfg,spec(cpu=8),'desktop',snap(load=12),{'peer':dict(peer,machine='desktop')})


def test_elastic_cpu_and_process_count(cfg):
    j=spec(gpu_gib=0,cpu=2,cpu_max=20)
    assert placement(cfg,j,'desktop',snap(cpu=12),{})['allocated_cpu']==9
    with pytest.raises(Rejected,match='process'):
        validate_job(cfg,spec(cpu=1,processes=2),{})
    with pytest.raises(Rejected,match='elastic'):
        validate_job(cfg,spec(cpu_max=2),{})


def test_shared_excess_resumable_only(cfg):
    s=snap(total=48);s.update(base=[],excess=['0'])
    with pytest.raises(Rejected):placement(cfg,spec(machines=['shared-a']),'shared-a',s,{})
    assert placement(cfg,spec(machines=['shared-a'],resumable=True),'shared-a',s,{})['gpu']=='0'
    s.update(base=['0'],excess=[])
    assert placement(cfg,spec(machines=['shared-a']),'shared-a',s,{})['gpu']=='0'


def test_card_limit_gpu_priority_and_stacking(cfg):
    p=cfg['machines']['shared-a'];p['shared']=False
    p['gpu_priority']={'0':8,'1':1}
    s=snap(total=48);s['gpus']['1']=dict(s['gpus']['0'])
    assert placement(cfg,spec(machines=['shared-a']),'shared-a',s,{})['gpu']=='1'
    peers={str(i):spec(name=str(i),state='running',machine='shared-a',gpu='1',allocated_cpu=1,started=0) for i in range(3)}
    assert placement(cfg,spec(machines=['shared-a']),'shared-a',s,peers)['gpu']=='0'
    cfg['hard_limits']['shared-a']['max_cards']=1;p['max_cards']=1
    with pytest.raises(Rejected):placement(cfg,spec(machines=['shared-a']),'shared-a',s,peers)


def test_probe_gates(cfg):
    j=spec(est_h=2,entrypoint='train.py',model='tiny',probe='probe')
    with pytest.raises(Rejected,match='probe'):validate_job(cfg,j,{})
    pr=spec(name='probe',state='done',is_probe=True,machine='desktop',ended=time.time(),entrypoint='train.py',model='tiny',
            metrics={'gpu_busy_ratio':.8,'util_pct':90,'peak_gib':2})
    j['gpu_gib']=3;validate_job(cfg,j,{'probe':pr})
    pr['metrics']['gpu_busy_ratio']=.6
    with pytest.raises(Rejected):validate_job(cfg,j,{'probe':pr})
    j['util_waiver']='official immutable recipe';validate_job(cfg,j,{'probe':pr})


@pytest.mark.parametrize('field,value',[('gpu_busy_ratio',float('nan')),('util_pct',float('inf')),('peak_gib',0)])
def test_probe_invalid_metrics(cfg,field,value):
    pr=spec(name='probe',state='done',is_probe=True,machine='desktop',ended=time.time(),entrypoint='train.py',model='x',
            metrics={'gpu_busy_ratio':.8,'util_pct':90,'peak_gib':2})
    pr['metrics'][field]=value
    with pytest.raises(Rejected):validate_job(cfg,spec(est_h=2,probe='probe',entrypoint='train.py',model='x'),{'probe':pr})


def test_same_entrypoint_model_slowest_and_recency(cfg):
    j=spec(est_h=2,probe='probe',gpu_gib=3,entrypoint='train.py',model='x',machines=['desktop','shared-a'])
    cfg['machines']['shared-a']['probe_rank']=2
    pr=spec(name='probe',state='done',is_probe=True,machine='desktop',ended=time.time(),entrypoint='train.py',model='x',
            metrics={'gpu_busy_ratio':.8,'util_pct':90,'peak_gib':2})
    with pytest.raises(Rejected):validate_job(cfg,j,{'probe':pr})
    pr['machine']='shared-a';validate_job(cfg,j,{'probe':pr})
    pr['model']='different'
    with pytest.raises(Rejected):validate_job(cfg,j,{'probe':pr})


def test_whole_family_gate(cfg):
    jobs={n:spec(name=n) for n in ('grid-f0','grid-f1')}
    with pytest.raises(Rejected,match='probe'):validate_job(cfg,spec(name='grid-f2'),jobs)
    assert family('grid-f1-s2')=='grid'


@pytest.mark.parametrize('value',[-1,float('nan'),float('inf')])
def test_bad_resource_requests(cfg,value):
    with pytest.raises(Rejected):validate_job(cfg,spec(gpu_gib=value),{})


def test_modes_bound_dynamic_cpu_even_when_host_idle(cfg):
    for mode,ceiling in [('conservative',6),('normal',9),('aggressive',12)]:
        cfg['machines']['desktop']['mode']=mode
        par=effective(cfg,'desktop')
        assert cpu_capacity(cfg['machines']['desktop'],par,snap(cpu=100),[],cfg,time.time())==ceiling


def test_completed_peak_bound_can_admit_without_changing_request(cfg):
    j=spec(gpu_gib=15,peak_bound_gib=4)
    chosen=placement(cfg,j,'desktop',snap(used=12),{})
    assert chosen['gpu']=='0'
    assert chosen['gpu_fraction']==pytest.approx(5.4/24)
    assert j['gpu_gib']==15


def test_cpu_base_target_yields_to_external_load(cfg):
    with pytest.raises(Rejected, match='CPU'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snap(cpu=12, load=12), {})
    assert placement(cfg, spec(gpu_gib=0, cpu=2), 'desktop', snap(cpu=12, load=8), {})['allocated_cpu']==2


@pytest.mark.parametrize('field', ['memory_free_gib', 'disk_free_gib', 'cpu_total', 'cpu_load'])
@pytest.mark.parametrize('value', [None, float('nan'), float('inf'), -1])
def test_resource_telemetry_fails_closed(cfg, field, value):
    snapshot=snap();snapshot[field]=value
    with pytest.raises(Rejected, match='resource telemetry'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snapshot, {})


def test_host_memory_pressure_and_unobserved_recent_starts(cfg):
    snapshot=snap();snapshot['mem_low']=True
    with pytest.raises(Rejected, match='memory pressure'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snapshot, {})
    snapshot.pop('mem_low');snapshot['memory_free_gib']=10
    peer=spec(name='peer', state='placed', machine='desktop', allocated_cpu=1,
              started=time.time(), memory_gib=8)
    with pytest.raises(Rejected, match='host memory'):
        placement(cfg, spec(gpu_gib=0, memory_gib=8), 'desktop', snapshot, {'peer':peer})
    peer['started']=0
    assert placement(cfg, spec(gpu_gib=0, memory_gib=8), 'desktop', snapshot, {'peer':peer})
