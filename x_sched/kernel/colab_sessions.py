"""The Colab machines: start, stop and count them, and keep to the budget of compute units.

sessions.json in the directory of the executor says which ones are up. An outside module talks to Colab itself (`Backend`)."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import json
import os
import signal
import socket
import tempfile
import time
from datetime import datetime
from pathlib import Path

from ..cluster import cluster_json
from . import hooks

SETTINGS = cluster_json.colab_settings()
STATE = Path(os.environ.get('XK_COLAB_DIR') or os.path.join(cluster_json.state_dir(), 'colab'))
POLICY = Path(os.path.expanduser(os.environ.get('XK_POLICY_FILE') or os.path.join(cluster_json.state_dir(), 'policy.json')))

# Slot table: index -> (accelerator, usable VRAM GiB, CU/hour).
SLOTS = {'0': ('L4', 22.0, 1.94), '1': ('L4', 22.0, 1.94), '2': ('A100', 38.0, 6.73)}
HIGH = ('A100', 'G4', 'H100')
IDLE_RELEASE_S = 600                    # Release VM after 10 min with no active job or GPU load


def now():
    return time.time()


def read_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + p.name, dir=p.parent)
    with os.fdopen(fd, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


@contextlib.contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / 'lock', 'a') as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


@contextlib.contextmanager
def cli_lock(idx):
    """Serialize CLI calls to the same Colab VM (a single VM shares one Jupyter kernel across stacked jobs)."""
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / f'cli-{idx}.lock', 'a') as h:
        fcntl.flock(h, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(h, fcntl.LOCK_UN)


def drivers_alive(ent):
    """Return live driver processes for this session ({attempt: pid}, supporting legacy driver_pid)."""
    ds = dict(ent.get('drivers') or {})
    if ent.get('driver_pid'):
        ds['_legacy'] = ent['driver_pid']
    return {a: p for a, p in ds.items() if p and Path(f'/proc/{p}').exists()}


def sessions():
    return read_json(STATE / 'sessions.json', {}) or {}


def write_gpu_status(s, hb_idx=None, hb=None):
    """Write measured Colab VM GPU metrics to gpu-status.json for agent telemetry and receipts."""
    p = STATE / 'gpu-status.json'
    cur = (read_json(p, {}) or {}).get('gpus') or {}
    gpus = {}
    for k, v in (s or {}).items():
        if v.get('stage') != 'up' or k not in SLOTS:
            continue
        name, lim, _ = SLOTS[k]
        prev = cur.get(str(k)) if isinstance(cur.get(str(k)), dict) else {}
        tot_mib = float(prev.get('mem_total_mib') or (lim + 0.5) * 1024)
        used_mib = float(prev.get('mem_used_mib') or 0.0)
        util_pct = float(prev.get('util_pct') or 0.0)
        if hb_idx is not None and str(k) == str(hb_idx) and isinstance(hb, dict):
            if hb.get('total_memory_gib') is not None:
                tot_mib = float(hb['total_memory_gib']) * 1024.0
            if hb.get('memory_used_gib') is not None:
                used_mib = float(hb['memory_used_gib']) * 1024.0
            if hb.get('util_pct') is not None:
                util_pct = float(hb['util_pct'])
        gpus[str(k)] = dict(mem_used_mib=round(used_mib, 1), mem_total_mib=round(tot_mib, 1),
                            util_pct=round(util_pct, 1), temp_c=0.0, name=f'Colab-{name}')
    write_json(p, dict(ts=now(), ok=True, gpus=gpus))


def save_sessions(s):
    write_json(STATE / 'sessions.json', s)
    write_json(STATE / 'up.json', {k: SLOTS[k][1] for k, v in s.items() if v.get('stage') == 'up' and k in SLOTS})
    write_gpu_status(s)


def whole_policy():
    return read_json(POLICY, {}) or {}


def policy():
    return whole_policy().get('colab') or {}


def log_op(what, gpu='', job=''):
    """Operations-log entry through the pluggable audit hook."""
    hooks.audit_log('xkernel-colab', what, where='colab', gpu=str(gpu), job=job)


class Backend:
    """The connection to Colab: class `ColabBackend` of the module that `colab.bridge_module` in cluster.json names (`colab_bridge` by default).
    x-sched does not come with one. The module has to be on the PYTHONPATH of the agent, and the class needs the methods that are called here."""
    def __init__(self):
        name = SETTINGS['bridge_module']
        try:
            bridge = importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name.partition('.')[0]:
                raise
            raise SystemExit(f'x-sched has no connection to Colab of its own. It needs a Python module {name} for that (docs/configuration.md#colab).') from None
        self.b = bridge.ColabBackend(Path(os.path.expanduser(cluster_json.hub_work_default())))

    def sessions(self):
        return self.b.sessions()

    def usage(self):
        return self.b.account_usage()

    def new(self, name, gpu):
        return self.b.new(name, gpu)

    def stop(self, name, endpoint=None):
        return self.b.stop(name, endpoint)

    def upload(self, name, src, dst):
        self.b.upload(name, src, dst)

    def download(self, name, src, dst, optional=False, timeout=None, retries=None):
        kw = {'optional': optional}
        if timeout is not None:
            kw['timeout'] = timeout
        if retries is not None:
            kw['retries'] = retries
        return self.b.download(name, src, dst, **kw)

    def execute(self, name, path, timeout=90):
        self.b.execute(name, path, timeout)


def gate(idx, live_balance=None, s=None, t=None):
    """Return (ok, reason). Allows launch when balance - held - new_rate >= cu_floor and concurrency is under caps.
    Lowers the effective floor to 0 when an expiring CU tranche is within 14 days of its exhaust deadline."""
    p, s, t = policy(), sessions() if s is None else s, now() if t is None else t
    if p.get('enabled') is False:
        return False, 'policy.json colab.enabled=false'
    floor = float(p.get('cu_floor', 100))
    lead_days = float(p.get('exhaust_lead_days', 10.0))
    gpu, _, rate = SLOTS[idx]
    st = read_json(SETTINGS['balance_file'], {}) or {}
    for tr in st.get('tranches') or ():
        try:
            if float(tr.get('remaining_cu') or 0) <= 1e-6:
                continue
            exp_s = str(tr.get('expires_at') or '')
            if not exp_s:
                continue
            ends = datetime.fromisoformat(exp_s.replace('Z', '+00:00')).timestamp()          # without a zone it is the one of this computer
            if (ends - lead_days * 86400.0 - t) / 86400.0 <= 14.0:
                floor = 0.0
                break
        except (ValueError, TypeError):
            continue
    bal = live_balance
    if bal is None:
        bal = st.get('balance_cu')
    if not isinstance(bal, (int, float)):
        return False, 'Colab CU balance unavailable'
    held = sum(SLOTS.get(k, ('', 0, 10))[2] for k in s)
    left = bal - held - rate
    if left < floor:
        return False, f'balance {bal:.1f} - held {held:.1f} - new {rate:.2f} = {left:.1f} < floor {floor:.0f} CU'
    l4 = sum(SLOTS.get(k, ('',))[0] == 'L4' for k in s)
    hi = sum(SLOTS.get(k, ('',))[0] in HIGH for k in s)
    if gpu == 'L4' and l4 >= int(p.get('l4_max', 2)) or gpu in HIGH and hi >= int(p.get('high_max', 1)):
        return False, f'{gpu} concurrency limit reached'
    return True, f'balance {bal:.1f}, remaining {left:.1f} >= floor {floor:.0f} CU'


def claim_write(ent, line='xkernel', job='(idle, awaiting dispatch)', est_h=12.0, hb=None):
    if not ent.get('endpoint'):
        return
    p = Path(SETTINGS['claims_dir'], ent['endpoint'] + '.json')
    old = read_json(p, {}) or {}
    prev_hb = old.get('heartbeat') if isinstance(old.get('heartbeat'), dict) else {}
    merged_hb = dict(prev_hb)
    ts = (hb or {}).get('ts') or now()
    merged_hb['ts'] = ts
    for k in ('util_pct', 'memory_used_gib', 'total_memory_gib'):
        if isinstance(hb, dict) and hb.get(k) is not None:
            merged_hb[k] = hb[k]
    if isinstance(hb, dict) and hb.get('util_pct') is not None:
        merged_hb['util_ts'] = ts
    alive_jobs = list(dict.fromkeys(a.split('~')[0] for a in drivers_alive(ent) if a != '_legacy'))
    if alive_jobs:
        job_str = ', '.join(alive_jobs)
        if hb is None and old.get('line') and old.get('line') != 'xkernel':
            line = old['line']
    else:
        job_str = job
    write_json(p, dict(
        endpoint=ent['endpoint'], session=ent['session'], line=line, job=job_str, jobs=alive_jobs,
        contact='xkernel (colab.py)', start=ent['started'], est_h=max(est_h, float(old.get('est_h') or 0)),
        source='xkernel', gpu=ent['gpu'], heartbeat=merged_hb))


def claim_drop(ent):
    if ent.get('endpoint'):
        Path(SETTINGS['claims_dir'], ent['endpoint'] + '.json').unlink(missing_ok=True)


# ------------------------------------------------------------------ acquire / release
def our_mark():
    """How the names of our machines end. Another cluster may use the same account of Google."""
    return '-' + hashlib.sha256(f'{socket.gethostname()}:{STATE.resolve()}'.encode()).hexdigest()[:6]


def acquire(idx, be=None):
    idx = str(idx)
    if idx not in SLOTS:
        print('unknown slot'); return 2
    be = be or Backend()
    gpu, _, rate = SLOTS[idx]
    with locked():
        s = sessions()
        if s.get(idx, {}).get('stage') == 'up':
            return 0
        try:
            u = be.usage()
        except Exception as e:  # noqa: BLE001
            u = {}
            print('usage unavailable:', type(e).__name__)
        ok, why = gate(idx, u.get('balance_cu'), {k: v for k, v in s.items() if k != idx})
        if not ok:
            print('gate:', why)
            log_op(f'Colab slot {idx} blocked: {why}', idx)
            return 3
        name = f'xk-colab-{idx}-{int(now())}{our_mark()}'
        s[idx] = dict(session=name, gpu=gpu, rate=rate, stage='allocating', started=now(), balance_before=u.get('balance_cu'))
        save_sessions(s)
    try:
        endpoint = be.new(name, gpu)
    except Exception as e:  # noqa: BLE001 — allocation may succeed despite timeout; stop if present in session list
        err = type(e).__name__ + ':' + str(e)[:80]
        stopped = True
        try:
            if any(x['name'] == name for x in be.sessions()):
                stopped = be.stop(name)
        except Exception:  # noqa: BLE001
            stopped = False
        with locked():
            s = sessions()
            if stopped:
                s.pop(idx, None)
            else:
                s[idx]['stage'] = 'stop-failed'
            save_sessions(s)
        log_op(f'Colab slot {idx} failed to start {gpu} ({err}); residual session {"stopped" if stopped else "stop unverified, reap will retry"}', idx)
        print('new failed:', err)
        return 1
    # Wait until the kernel executes a readiness probe and launches _gpu_daemon.py for idle telemetry.
    probe = STATE / f'probe-{idx}.py'
    probe.write_text("import subprocess,sys\nfrom pathlib import Path\nPath('/content/xk').mkdir(parents=True,exist_ok=True)\n"
                     "subprocess.run(['nvidia-smi','-L'],check=True,capture_output=True,timeout=30)\n"
                     "dm=Path('/content/xk/_gpu_daemon.py');dm.write_text(\"import fcntl,json,os,subprocess,time\\nfrom pathlib import Path\\n"
                     "lk=open('/content/xk/_gpu.lock','a');fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)\\n"
                     "cp=[0,0]\\n"
                     "def host():\\n a=[int(x) for x in open('/proc/stat').readline().split()[1:]];i,t=a[3]+a[4],sum(a);di,dt=i-cp[0],t-cp[1];first=cp[1]==0;cp[0],cp[1]=i,t\\n"
                     " mi={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}\\n"
                     " return dict(cpu_pct=None if first or dt<=0 else round(100*(1-di/dt),1),cpu_n=os.cpu_count(),ram_used_gib=(mi['MemTotal']-mi['MemAvailable'])/2**20,ram_total_gib=mi['MemTotal']/2**20)\\n"
                     "while True:\\n try:\\n  r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)\\n"
                     "  u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]\\n"
                     "  t=Path('/content/xk/_gpu.tmp');t.write_text(json.dumps(dict(ts=time.time(),util_pct=u,memory_used_gib=g/1024,total_memory_gib=tot/1024,**host())));t.replace(Path('/content/xk/_gpu.json'))\\n"
                     "  Path('/content/.keepalive').touch()\\n except Exception:pass\\n time.sleep(8)\\n\")\n"
                     "subprocess.Popen([sys.executable,str(dm)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)\n"
                     "print('XK_READY')\n")
    ready = False
    for k in range(8):
        try:
            be.execute(name, probe, timeout=60)
            ready = True
            break
        except Exception:  # noqa: BLE001
            time.sleep(15)
    if not ready:
        ok = False
        try:
            ok = be.stop(name, endpoint)
        except Exception:  # noqa: BLE001
            pass
        with locked():
            s = sessions()
            if ok:
                s.pop(idx, None)
            else:
                s[idx].update(stage='stop-failed', endpoint=endpoint)
            save_sessions(s)
        log_op(f'Colab slot {idx} {gpu} kernel not ready within 2 min; {"stopped" if ok else "stop unverified, reap will retry"}', idx)
        return 1
    with locked():
        s = sessions()
        s[idx].update(stage='up', endpoint=endpoint, up_ts=now(), last_busy=now())
        save_sessions(s)
        claim_write(s[idx])
    log_op(f'Colab slot {idx} started {gpu} ({name}), {why}', idx)
    return 0


def release(idx, be=None, reason='idle'):
    idx = str(idx)
    if idx not in SLOTS:
        return 0
    be = be or Backend()
    with locked():
        ent = sessions().get(idx)
    if not ent:
        return 0
    try:
        ok = be.stop(ent['session'], ent.get('endpoint'))
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        log_op(f'Colab slot {idx} stop {ent["session"]} unverified ({reason}), will retry', idx)
        return 1
    t = now()
    try:
        after = be.usage().get('balance_cu')
    except Exception:  # noqa: BLE001
        after = None
    est = (t - ent['started']) / 3600 * ent.get('rate', SLOTS.get(idx, ('', 0, 10))[2])
    row = dict(ts=t, slot=idx, session=ent['session'], gpu=ent['gpu'], started=ent['started'], stopped=t,
               hours=round((t - ent['started']) / 3600, 4), cu_estimate=round(est, 4), balance_before=ent.get('balance_before'),
               balance_after=after, jobs=ent.get('jobs', []), reason=reason)
    with open(STATE / 'ledger.jsonl', 'a') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with locked():
        s = sessions()
        s.pop(idx, None)
        save_sessions(s)
    claim_drop(ent)
    log_op(f'Colab slot {idx} stopped {ent["session"]} ({reason}), {row["hours"]:.3f}h, est {est:.3f} CU, balance {ent.get("balance_before")}->{after}', idx)
    return 0


def mark_active(idx, name, stage_until=None):
    """Record active job execution on the VM for idle tracking; stage_until extends grace during Drive pulls."""
    with locked():
        s = sessions()
        if idx in s and s[idx].get('session') == name:
            s[idx]['active_ts'] = now()
            if stage_until:
                s[idx]['stage_until'] = max(stage_until, s[idx].get('stage_until') or 0)
            save_sessions(s)


def idle_s(ent, t=None):
    """Return idle seconds since last active execution (or session start); stalled uploads do not count as active."""
    t = now() if t is None else t
    return t - max(ent.get('active_ts') or 0, ent.get('started') or 0, min(ent.get('stage_until') or 0, t))


def reap(be=None):
    """Safety net when hub/agent stops: terminate our sessions that are in no record, and idle or driverless ones."""
    be = be or Backend()
    live = be.sessions()
    s, t, out = sessions(), now(), []
    known = {v['session'] for v in s.values()}
    for x in live:
        if x['name'].startswith('xk-colab-') and x['name'].endswith(our_mark()) and x['name'] not in known:
            out.append((x['name'], be.stop(x['name'], x.get('endpoint'))))
    for idx, ent in list(s.items()):
        alive = drivers_alive(ent)
        stale = t - max(ent.get('last_busy') or 0, ent.get('started') or 0) > 900
        if ent.get('stage') == 'stop-failed' or (stale and not alive):
            out.append((ent['session'], release(idx, be, reason='reap: no driver and idle >15 min') == 0))
        elif ent.get('stage') == 'up' and idle_s(ent, t) > IDLE_RELEASE_S:
            # Release VMs stuck in upload or idle beyond IDLE_RELEASE_S: stop drivers first (RC_STAGE), then stop session.
            for pid in alive.values():
                try:
                    os.kill(pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
            out.append((ent['session'], release(idx, be, reason=f'reap: no active job for {idle_s(ent, t) / 60:.0f} min ({len(alive)} driver(s) attached)') == 0))
    if out:
        log_op('Colab reap: ' + '; '.join(f'{n} {"stopped" if ok else "stop-failed"}' for n, ok in out))
    print(json.dumps(dict(stopped=out), ensure_ascii=False))
    return 0
