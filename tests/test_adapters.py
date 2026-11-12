from pathlib import Path
from unittest.mock import patch
import subprocess
from compute_scheduler.adapters.container import limits
from compute_scheduler.adapters.local import parse_nvidia
from compute_scheduler.adapters.shared_keeper import decide as keeper_decide
from compute_scheduler.adapters.ssh_nvidia import collect,command
from compute_scheduler.adapters.colab import collect as colab_collect
from compute_scheduler.policy.core import effective


def test_cgroup_caps(tmp_path):
    for name,value in {'cpu.max':'250000 100000','memory.max':str(4*2**30),'memory.current':str(3*2**30)}.items():
        (tmp_path/name).write_text(value)
    assert limits(tmp_path)=={'cpu':2.5,'memory_free_gib':1}
    (tmp_path/'cpu.max').write_text('max 100000')
    assert 'cpu' not in limits(tmp_path)


def test_nvidia_units():
    assert parse_nvidia('0, 24576, 1024, 90, 65\n')['0']['used_gib']==1


def test_ssh_failure_is_unknown(cfg):
    m=cfg['machines']['shared-a']
    with patch('subprocess.run',side_effect=subprocess.TimeoutExpired('ssh',20)):
        assert collect(m)['ok'] is False
    assert command(m,'compute_scheduler.adapters.remote')[-1].endswith('compute_scheduler.adapters.remote')


def test_colab_read_only(cfg):
    m=cfg['machines']['notebook']
    with patch('subprocess.run',return_value=subprocess.CompletedProcess([],0,'[]','')) as call:
        result=colab_collect(m)
    assert result['sessions']==[]
    assert call.call_args.args[0]==['colab','sessions','--json']


def decide(machine, parameters, gpus, previous, demand, resumable, now):
    from compute_scheduler.monitor.demo import policy
    return keeper_decide(machine, parameters, gpus, previous, demand, resumable, now, policy()['gates'])


def rows(external=0):
    return {str(g):dict(total_gib=48,used_gib=external,external_gib=external,util=0,owned_jobs=0) for g in range(2)}


def test_keeper_idle_base_excess_and_demand(cfg):
    m=cfg['machines']['shared-a'];par=effective(cfg,'shared-a')
    old={'idle_since':{'0':0,'1':0}}
    r=decide(m,par,rows(),old,True,True,1000)
    assert r['base']==['0'] and r['excess']==['1']
    assert decide(m,par,rows(),r,False,False,1001)['base']==[]


def test_keeper_75_percent_yield_only_excess(cfg):
    m=cfg['machines']['shared-a'];par=effective(cfg,'shared-a')
    first=decide(m,par,rows(37),{'base':['0']},True,True,999)
    assert first['yield_gpus']==[]
    r=decide(m,par,rows(37),first,True,True,1000)
    assert r['yield_gpus']==['1'] and r['base']==['0']
    assert decide(m,par,rows(35.9),{'base':['0']},True,True,1000)['yield_gpus']==[]


def test_keeper_no_resumable_no_excess(cfg):
    m=cfg['machines']['shared-a'];par=effective(cfg,'shared-a')
    assert decide(m,par,rows(),{'idle_since':{'0':0,'1':0}},True,False,1000)['excess']==[]


def test_unknown_ownership_never_triggers_external_yield(cfg):
    m=cfg['machines']['shared-a'];par=effective(cfg,'shared-a')
    unknown=rows(40)
    for row in unknown.values():row.pop('external_gib')
    r=decide(m,par,unknown,{'base':['0']},True,True,1000)
    assert r['yield_gpus']==[] and r['excess']==[]
