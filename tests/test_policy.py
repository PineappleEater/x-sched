import copy
from concurrent.futures import ThreadPoolExecutor
import json
from unittest.mock import patch
import pytest
from compute_scheduler.policy.core import PolicyStore, Rejected, effective, runtime_edit, validate
from compute_scheduler.storage import atomic


@pytest.mark.parametrize('mode', ['conservative','normal','aggressive'])
def test_modes_obey_hard_limits(cfg, mode):
    for n,m in cfg['machines'].items():
        m['mode'] = mode
        e=effective(validate(cfg), n)
        assert e['cpu_hard_max'] <= cfg['hard_limits'][n]['cpu']
        assert all(v <= cfg['hard_limits'][n]['gpu_gib'] for v in e['gpus'].values())


@pytest.mark.parametrize('field,value', [('cpu_hard_max',9999),('max_cards',999),('gpus',{'9':100})])
def test_redline(cfg, field, value):
    cfg['machines']['desktop'][field]=value
    with pytest.raises(Rejected): validate(cfg)


def test_all_modes_cannot_change_hard_limits(cfg):
    edited=copy.deepcopy(cfg);edited['hard_limits']['desktop']['cpu']+=1
    with pytest.raises(Rejected, match='locked'): runtime_edit(cfg,edited)


def test_apply_cas_rollback(tmp_path,cfg):
    path=tmp_path/'policy.json';atomic(path,cfg);store=PolicyStore(path)
    edited=copy.deepcopy(cfg);edited['machines']['desktop']['mode']='aggressive'
    assert store.apply(edited)['revision']==1
    with pytest.raises(Rejected, match='stale'):store.apply(edited)
    restored=store.apply(None,rollback=True)
    assert restored['revision']==2 and restored['machines']==cfg['machines']


def test_atomic_failure_preserves_preimage(tmp_path,cfg):
    path=tmp_path/'policy.json';atomic(path,cfg)
    with patch('compute_scheduler.storage.os.replace',side_effect=OSError('injected storage failure')):
        with pytest.raises(OSError):atomic(path,{'bad':1})
    assert json.loads(path.read_text())==cfg
    assert list(tmp_path.glob('.policy.json*'))==[]


def test_concurrent_compare_and_swap(tmp_path,cfg):
    path=tmp_path/'policy.json';atomic(path,cfg)
    def update(_):
        try:return PolicyStore(path).apply(copy.deepcopy(cfg))['revision']
        except Rejected:return 'stale'
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(map(str,pool.map(update,range(2))))==['1','stale']


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-1,True])
def test_invalid_numbers(cfg,value):
    cfg['modes']['normal']['gpu_mem_frac']=value
    with pytest.raises(Rejected):validate(cfg)


@pytest.mark.parametrize('value',[None,[],{},'bad',{'version':1,'machines':[]}])
def test_malformed_policy_rejected(value):
    with pytest.raises(Rejected):validate(value)


def test_data_environment_collision(cfg):
    cfg['machines']['desktop']['data']={'a-b':'./one','a_b':'./two'}
    with pytest.raises(Rejected,match='collide'):validate(cfg)


@pytest.mark.parametrize('filename',['single-machine.json','laboratory.json'])
def test_documented_example_is_a_valid_deployable_policy(filename):
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'examples'/filename
    validate(json.loads(path.read_text()))
