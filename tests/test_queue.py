import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import pytest
from compute_scheduler.pool.router import tick
from compute_scheduler.pool.worker import guard
from compute_scheduler.pool.queue import process_identity, signal_owned
from compute_scheduler.policy.core import Rejected
from compute_scheduler.storage import atomic


def wait_terminal(queue, name, timeout=12):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        j=queue.load()[name]
        if j['state'] in ('done','failed','cancelled'):return j
        time.sleep(.1)
    raise AssertionError(queue.load())


def wait_yielded(queue,name,timeout=12):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        j=queue.load()[name]
        if j['state']=='pending' and j.get('history') and j['history'][-1]['state']=='yielded':return j
        time.sleep(.05)
    raise AssertionError(queue.load())


def test_local_full_chain_progress_metrics(queue):
    script="\"$XP_PY\" -c 'from compute_scheduler.progress import update, report_metrics; update(1,1,\"done\"); report_metrics(peak_gib=2, gpu_busy_ratio=0.8, util_pct=90)'"
    p=queue.policy.load();p['machines']['desktop']['python']=sys.executable;atomic(queue.policy.path,p)
    queue.submit('first',script)
    queue.submit('second','printf completed',after=['first'])
    tick(queue)
    first=wait_terminal(queue,'first')
    assert first['state']=='done',first
    assert first['progress']['done']==1 and first['metrics']['peak_gib']==2
    tick(queue)
    assert wait_terminal(queue,'second')['state']=='done'
    assert queue.load()['second']['attempts']==1


def test_retry_same_name_clears_old_terminal_and_cascade(queue):
    queue.submit('upstream','true')
    queue.submit('downstream','true',after=['upstream'])
    jobs=queue.load();jobs['upstream'].update(state='failed',rc=1,ended=time.time());atomic(queue.path,jobs)
    tick(queue,{},launch=False)
    assert queue.load()['downstream']['state']=='held'
    assert queue.retry('upstream',cascade=True)==['downstream','upstream']
    tick(queue)
    assert wait_terminal(queue,'upstream')['state']=='done'
    tick(queue)
    assert wait_terminal(queue,'downstream')['state']=='done'
    tick(queue)
    # Fresh durable state wins over any old terminal cache. No duplicate dispatch.
    assert queue.load()['upstream']['attempts']==1
    assert queue.load()['upstream']['state']=='done'
    assert queue.load()['upstream']['history'][0]['rc']==1


def test_failed_and_cancelled_dependencies_hold(queue):
    queue.submit('a','true');queue.submit('b','true',after=['a'])
    queue.cancel('a');tick(queue,{},launch=False)
    assert queue.load()['b']['state']=='held'
    with pytest.raises(Rejected):queue.retry('a',True)


def test_running_cancel_owns_exact_pid_and_children(queue):
    queue.submit('sleeping','sleep 30 & wait')
    tick(queue)
    deadline=time.monotonic()+5
    while queue.load()['sleeping']['state']!='running' and time.monotonic()<deadline:time.sleep(.05)
    record=queue.load()['sleeping'];assert record['pid'] and record['pid_start']
    queue.cancel('sleeping')
    assert wait_terminal(queue,'sleeping')['state']=='cancelled'


def test_stale_pid_identity_never_signalled():
    with patch('os.kill') as kill:
        assert not signal_owned({'pid':os.getpid(),'pid_start':'not-the-current-process'})
        kill.assert_not_called()


def test_backlog_set_cpu_and_no_side_effect_dry_run(queue):
    queue.submit('reserve','true',backlog=True)
    queue.set_cpu('reserve',2)
    from conftest import snap
    result=tick(queue,{'desktop':snap()},launch=False)
    assert result['reserve']['state']=='backlog'
    assert result['reserve']['plan']['allocated_cpu']==2
    assert 'pid' not in result['reserve']


def test_node_rechecks_latest_redline(queue):
    j=queue.submit('guard','true')
    j.update(machine='desktop',gpu=None,allocated_cpu=1,gpu_fraction=0)
    p=queue.policy.load();p['machines']['desktop']['allow_jobs']=False
    with pytest.raises(Rejected,match='permitted'):
        guard(p,j,{'guard':j})


def test_reject_unknown_dependency_and_path_name(queue):
    for name,after in [('ok',['missing']),('../escape',[])]:
        with pytest.raises(Rejected):queue.submit(name,'true',after=after)
    assert queue.load()=={}


def test_cli_actionable_error_and_top_level_submit(queue):
    base=[sys.executable,'-m','compute_scheduler','--state',str(queue.root),'--policy',str(queue.policy.path)]
    good=subprocess.run(base+['submit','--name','cli-job','--cmd','true'],capture_output=True,text=True)
    assert good.returncode==0,good.stderr
    bad=subprocess.run(base+['submit','--name','bad','--cmd','true','--needs','absent'],capture_output=True,text=True)
    assert bad.returncode==2 and 'fix:' in bad.stderr


def test_changed_script_file_is_snapshotted(queue,tmp_path):
    script=tmp_path/'source.sh';script.write_text('true')
    queue.submit('snapshot',script.read_text());script.write_text('false')
    assert queue.load()['snapshot']['script']=='true'


def test_disconnect_cleans_remote_job_group(queue,tmp_path):
    from compute_scheduler.pool.worker import remote_main
    j=queue.submit('disconnect',f'sleep 60 & echo $! > {tmp_path}/child.pid; wait')
    j.update(machine='desktop',gpu=None,allocated_cpu=1,gpu_fraction=0)
    payload=dict(policy=queue.policy.load(),job=j,jobs={'disconnect':j})
    proc=subprocess.Popen([sys.executable,'-m','compute_scheduler.pool.remote_worker'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        proc.stdin.write(json.dumps(payload)+'\n');proc.stdin.flush()
        deadline=time.monotonic()+5
        child=tmp_path/'child.pid'
        while not child.exists() and time.monotonic()<deadline:time.sleep(.05)
        assert child.exists()
        pid=int(child.read_text())
        proc.stdin.close();proc.wait(timeout=8)
        assert proc.returncode==143
        deadline=time.monotonic()+3
        while process_identity(pid) and time.monotonic()<deadline:time.sleep(.05)
        assert process_identity(pid) is None
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=8)


def test_policy_change_affects_pending_only(queue):
    queue.submit('kept','sleep 1');tick(queue)
    rec=queue.load()['kept'];p=queue.policy.load();p['machines']['desktop']['mode']='conservative';queue.policy.apply(p)
    assert queue.load()['kept']['pid']==rec['pid']
    assert wait_terminal(queue,'kept')['state']=='done'


def test_cooperative_yield_zero_exit_holds_consumers_and_can_retry(queue, tmp_path):
    ready=tmp_path/'ready'
    completed=tmp_path/'checkpointed'
    queue.submit('checkpoint', f'touch {ready}; while [ ! -e {completed} ]; do sleep 0.1; done; exit 0', resumable=True)
    queue.submit('consumer', 'true', after=['checkpoint'])
    tick(queue)
    deadline=time.monotonic()+5
    while not ready.exists() and time.monotonic()<deadline:time.sleep(.05)
    assert ready.exists()
    from compute_scheduler.storage import locked
    with locked(queue.lock):
        jobs=queue.load();jobs['checkpoint']['yield_requested']=True
        atomic(queue.path,jobs)
    # Model a checkpoint completing as the controller requests a yield. Even a
    # successful backend exit must not override the durable incomplete marker.
    completed.touch()
    result=wait_yielded(queue,'checkpoint')
    assert result['history'][-1]['rc']==0 and 'yielded' in result['history'][-1]['error']
    tick(queue, {}, launch=False)
    assert queue.load()['consumer']['state']=='pending'
    assert not queue.load()['checkpoint'].get('yield_requested')
    tick(queue)
    assert wait_terminal(queue,'checkpoint')['state']=='done'
    tick(queue)
    assert wait_terminal(queue,'consumer')['state']=='done'


def test_yield_signal_allows_checkpoint_grace_without_releasing_consumers(queue,tmp_path):
    import shlex
    ready=tmp_path/'ready';checkpoint=tmp_path/'checkpoint'
    code=f'''import signal,time,sys
from pathlib import Path
def finish(*args):
    print('checkpointing' * 20000,flush=True)
    time.sleep(.3)
    Path({str(checkpoint)!r}).touch()
    sys.exit(0)
signal.signal(signal.SIGTERM,finish)
Path({str(ready)!r}).touch()
while True: time.sleep(.1)
'''
    queue.submit('yielding','exec '+shlex.join([sys.executable,'-c',code]),resumable=True)
    queue.submit('consumer','true',after=['yielding'])
    p=queue.policy.load();p['gates']['yield_grace_s']=2;atomic(queue.policy.path,p)
    tick(queue)
    deadline=time.monotonic()+5
    while not ready.exists() and time.monotonic()<deadline:time.sleep(.05)
    assert ready.exists()
    from compute_scheduler.storage import locked
    with locked(queue.lock):
        jobs=queue.load();jobs['yielding']['yield_requested']=True;atomic(queue.path,jobs)
        assert signal_owned(jobs['yielding'])
    result=wait_yielded(queue,'yielding')
    assert checkpoint.exists() and result['state']=='pending' and result['history'][-1]['state']=='yielded'
    tick(queue,{},launch=False)
    assert queue.load()['consumer']['state']=='pending'
