import os
from unittest.mock import patch

import pytest

from compute_scheduler.adapters.cpu import cpu_counters, owned_counters, sample
from compute_scheduler.adapters.local import collect
from compute_scheduler.pool.admission import placement
from compute_scheduler.policy.core import Rejected
from conftest import snap, spec


def counters(user=0, idle=0, wait=0):
    return f'cpu0 {user} 0 0 {idle} {wait} 0 0 0 500 500\n'


def test_guest_and_iowait_are_not_active_cpu():
    assert cpu_counters(counters(10, 80, 10), {0}) == (100, 90)
    with pytest.raises(KeyError):
        cpu_counters(counters(), {1})


def test_active_cpu_sample_ignores_io_wait(tmp_path):
    (tmp_path / 'stat').write_text(counters(10, 80, 10))
    def advance(_):
        (tmp_path / 'stat').write_text(counters(20, 80, 100))
    with patch('time.sleep', side_effect=advance):
        result = sample(cpu_ids={0}, proc_root=tmp_path)
    assert result['cpu_busy_cores'] == pytest.approx(.1)
    assert result['cpu_owned_cores'] == 0


def test_cgroup_usage_and_fractional_quota(tmp_path):
    (tmp_path / 'self').mkdir()
    (tmp_path / 'self' / 'cgroup').write_text('0::/fixture\n')
    (tmp_path / 'stat').write_text(counters(10, 90))
    (tmp_path / 'cpu.stat').write_text('usage_usec 1000000\n')
    def advance(_):
        (tmp_path / 'stat').write_text(counters(10, 190))
        (tmp_path / 'cpu.stat').write_text('usage_usec 1200000\n')
    with patch('time.sleep', side_effect=advance), patch('time.monotonic', side_effect=[1, 2]):
        result = sample(cpu_ids={0}, quota=.5, proc_root=tmp_path, cgroup_root=tmp_path)
    assert result['cpu_total'] == .5
    assert result['cpu_busy_cores'] == pytest.approx(.2)


def process(root, pid, started, ticks, tagged=True):
    path = root / str(pid)
    path.mkdir(exist_ok=True)
    fields = ['0'] * 20
    fields[0] = 'R'; fields[11] = str(ticks); fields[19] = str(started)
    (path / 'stat').write_text(f'{pid} (worker with ) parentheses) ' + ' '.join(fields))
    (path / 'environ').write_bytes(b'COMPUTE_SCHEDULER_JOB=fixture\0' if tagged else b'OTHER=1\0')


def test_owned_process_identity_and_unreadable_environment(tmp_path):
    process(tmp_path, 123, 10, 2)
    process(tmp_path, 124, 20, 100, tagged=False)
    process(tmp_path, 125, 30, 100)
    (tmp_path / '125' / 'environ').unlink()
    assert owned_counters(tmp_path) == {('123', '10'): 2}


def test_other_cgroup_is_never_credited_as_pool_usage(tmp_path):
    process(tmp_path, 123, 10, 2)
    process(tmp_path, 124, 20, 100)
    (tmp_path / '123' / 'cgroup').write_text('0::/fixture\n')
    (tmp_path / '124' / 'cgroup').write_text('0::/another\n')
    assert owned_counters(tmp_path, '0::/fixture\n') == {('123', '10'): 2}


def test_pid_reuse_cannot_credit_another_process(tmp_path):
    (tmp_path / 'stat').write_text(counters(10, 90))
    process(tmp_path, 123, 10, 1)
    def advance(_):
        (tmp_path / 'stat').write_text(counters(100, 100))
        process(tmp_path, 123, 20, 1000)
    with patch('time.sleep', side_effect=advance):
        result = sample(cpu_ids={0}, proc_root=tmp_path)
    assert result['cpu_owned_cores'] == 0


def test_observed_owned_cpu_is_credited(tmp_path):
    (tmp_path / 'stat').write_text(counters(10, 90))
    process(tmp_path, 123, 10, 1)
    def advance(_):
        (tmp_path / 'stat').write_text(counters(100, 100))
        process(tmp_path, 123, 10, 1 + os.sysconf('SC_CLK_TCK') // 2)
    with patch('time.sleep', side_effect=advance), patch('time.monotonic', side_effect=[1, 2]):
        result = sample(cpu_ids={0}, proc_root=tmp_path)
    assert result['cpu_owned_cores'] == pytest.approx(.5)


def test_real_cpu_only_collector_does_not_call_nvidia(cfg, tmp_path):
    machine = dict(cfg['machines']['desktop'], work=str(tmp_path), gpus={})
    with patch('subprocess.run', side_effect=AssertionError('GPU call forbidden')):
        result = collect(machine)
    assert result['ok']
    assert 0 <= result['cpu_owned_cores'] <= result['cpu_busy_cores'] <= result['cpu_total']


def test_failed_cpu_sampling_closes_admission(cfg, tmp_path):
    machine = dict(cfg['machines']['desktop'], work=str(tmp_path), gpus={})
    with patch('compute_scheduler.adapters.local.sample', side_effect=ValueError('counter reset')):
        assert not collect(machine)['ok']


def test_active_counters_supersede_load_which_includes_io_wait(cfg):
    snapshot = snap(cpu=12, load=200)
    snapshot.update(cpu_busy_cores=2, cpu_owned_cores=0)
    assert placement(cfg, spec(gpu_gib=0, cpu=4), 'desktop', snapshot, {})['allocated_cpu'] == 4
    snapshot.update(cpu_busy_cores=12)
    with pytest.raises(Rejected, match='CPU'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snapshot, {})


@pytest.mark.parametrize('busy,owned', [(None, 0), (2, None), (float('nan'), 0), (2, -1), (2, 3), (13, 0)])
def test_inconsistent_active_cpu_rejected(cfg, busy, owned):
    snapshot = snap(); snapshot.update(cpu_busy_cores=busy, cpu_owned_cores=owned)
    with pytest.raises(Rejected, match='resource telemetry'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snapshot, {})


def test_recent_start_already_observed_is_not_charged_twice(cfg):
    import time
    now = time.time()
    peer = spec(name='peer', state='running', machine='desktop', allocated_cpu=4, started=now)
    snapshot = snap(cpu=12, now=now)
    snapshot.update(cpu_busy_cores=4, cpu_owned_cores=4)
    assert placement(cfg, spec(gpu_gib=0, cpu=5), 'desktop', snapshot, {'peer': peer}, now)['allocated_cpu'] == 5
    snapshot.update(cpu_busy_cores=8, cpu_owned_cores=0)
    with pytest.raises(Rejected, match='CPU'):
        placement(cfg, spec(gpu_gib=0), 'desktop', snapshot, {'peer': peer}, now)
