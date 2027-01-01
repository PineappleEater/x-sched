#!/usr/bin/env python3
"""Colab on-demand virtual GPU worker backend (host `colab`, `pool:drive`).

Runs on the hub host; Colab CLI credentials stay in the local CLI directory and are never logged or uploaded to VMs.
  acquire IDX  Check CU floor (`colab.cu_floor` in policy.json) and concurrency caps -> `colab new` ->
               verify session list -> register sessions.json / up.json / claim file
  release IDX  Stop session and verify removal -> record ledger.jsonl (estimated CU + balance before/after) -> clear state
  run SCRIPT   Job driver (`exec_wrapper` for colab agent): pack script + needs_files (<= max_stage_gib, per-file sha256) ->
               chunked upload -> verify & run on VM -> fetch outputs (sha256 verified) -> exit with job code
  reap         Safety net (cron every 5 min): stop untracked xk-colab-* sessions and idle sessions without live drivers
  status       Print active sessions and CU gate status (no credentials)
Placement guardrails live in solver.py (requires_cap=colab, <=6h unless resumable, family stability before fanout).
"""
from __future__ import annotations
import argparse, contextlib, fcntl, fnmatch, hashlib, json, os, re, shutil, signal, subprocess, sys, tarfile, tempfile, time
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]
STATE = Path(os.environ.get('XK_COLAB_DIR', os.path.expanduser('~/.xkernel/colab')))
POLICY = Path(os.path.expanduser(os.environ.get('XK_POLICY_FILE')
                                 or os.path.join(os.environ.get('XK_STATE_DIR') or '~/.xkernel', 'policy.json')))
BALANCE = WS / '_dashboard/colab-tranches.json'
CLAIMS = WS / '_xpool/colab-claims'
# Slot table: index -> (accelerator, usable VRAM GiB, CU/hour).
SLOTS = {'0': ('L4', 22.0, 1.94), '1': ('L4', 22.0, 1.94), '2': ('A100', 38.0, 6.73)}
HIGH = ('A100', 'G4', 'H100')
PART = 2 * 1024**2                      # Per-chunk CLI upload size (retried 3x per chunk for slow uplinks)
RC_ENV = 79                             # Exit code when VM env build/restore/probe fails (distinct from RC_STAGE)
ENV_CACHE = 'phd-data/xk-envs'          # Drive env cache path: <ENV_CACHE>/<tag>/<tag>-<lock_sha[:16]>.tar.zst
RC_STAGE = 76                           # Exit code for staging/upload/Drive failure (triggers per-family Colab backoff)
UP_BPS = 0.2 * 2**20                    # Default uplink rate limit (overridable via policy colab.upload_mbps)
MAX_UPLOAD_MIB = 100                    # Max direct code bundle size in MiB (overridable via policy colab.max_upload_mib)
IDLE_RELEASE_S = 600                    # Release VM after 10 min with no active job or GPU load
STAGE_GRACE_S = 1200                    # Minimum 20 min grace window while VM stages inputs from Drive
STAGE_BPS = 20 * 2**20                  # Additional staging grace scaled by Drive input bytes / 20 MiB/s
RESULT_MAX = 2 * 1024**3
DENIED_CRED_ONLY = re.compile(r'(^|/)(\.ssh|\.git|\.secrets)(/|$)|(^|/)\.env(\.|$)|id_ed25519|rclone[^/]*\.conf$', re.I)
REMOTE = '/content/xk'
# Drive staging channel: large files are uploaded once content-addressed by sha256
# under CACHE so VMs pull directly from Google Drive and verify sha256.
from . import cluster as _cluster_mod  # noqa: E402
from . import hooks  # noqa: E402
from .secret_names import is_secret, looks_secret  # noqa: E402
_COLAB_CFG = _cluster_mod.colab_settings()
_PATH_GUARD = _cluster_mod.script_path_guard()
DENIED = re.compile(r'(^|/)(private|keys|\.ssh|\.config|\.git' + ('|tests?' if _PATH_GUARD else '') + r')(/|$)|(^|/)\.env|credential|id_ed25519', re.I)

RCLONE = os.path.expanduser(os.environ.get('XK_RCLONE') or str(_COLAB_CFG['rclone']))
RCLONE_CONF = os.path.expanduser('~/.config/rclone/own-client.conf')
TOKEN_CONF = os.path.expanduser(os.environ.get('XK_RCLONE_CONF') or str(_COLAB_CFG['rclone_conf']))  # Short-lived access token config
CACHE = 'phd-data/xk-cache/sha256'
BIG = 16 * 1024**2                      # Files >= 16 MiB stage via Drive; smaller files upload with the code bundle
PREWARM_IN_SESSION_MAX = 512 * 1024**2  # Max bytes to prewarm during an active session; run `colab prewarm` for larger sets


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
    """Write measured Colab VM GPU metrics to ~/.xkernel/colab/gpu-status.json for agent telemetry and receipts."""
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


def policy():
    return (read_json(POLICY, {}) or {}).get('colab') or {}


def log_op(what, gpu='', job=''):
    """Operations-log entry through the pluggable audit hook."""
    hooks.audit_log('xkernel-colab', what, where='colab', gpu=str(gpu), job=job)


_MODULE_NAME = re.compile(r'[A-Za-z_][\w.]*')


def _deployment_module(key, default):
    """Import a deployment-provided helper module named in cluster.json `colab.<key>` (must be on PYTHONPATH)."""
    import importlib
    name = str(_COLAB_CFG.get(key) or default)
    if not _MODULE_NAME.fullmatch(name):
        raise ImportError(f'invalid colab.{key} module name: {name!r}')
    return importlib.import_module(name)


class Backend:
    """Thin wrapper around the deployment-provided Colab CLI bridge module (cluster.json colab.bridge_module, default colab_bridge)."""
    def __init__(self):
        self.b = _deployment_module('bridge_module', 'colab_bridge').ColabBackend(WS)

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

    def exec_detached(self, name, path, timeout):
        env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES='0', COLAB_CLI_REQUEST_TIMEOUT='90')
        return subprocess.Popen(self.b.cli_command(['exec', '-s', name, '-f', str(path), '--timeout', str(int(timeout))]),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=env)


# ------------------------------------------------------------------ CU floor & concurrency gate
def _download_optional(be, name, remote_path, local_path, *, timeout=None, retries=None, label=''):
    """Best-effort optional download that never aborts a running Colab job on transient timeout."""
    kw = {'optional': True}
    if timeout is not None:
        kw['timeout'] = timeout
    if retries is not None:
        kw['retries'] = retries
    try:
        return bool(be.download(name, remote_path, local_path, **kw))
    except TypeError:
        try:
            return bool(be.download(name, remote_path, local_path, optional=True))
        except Exception as exc:  # noqa: BLE001
            if 'timeout' in str(exc).lower():
                tag = label or Path(remote_path).name
                print(f'[colab] transient timeout fetching {tag} ({exc}); continuing poll', flush=True)
            return False
    except Exception as exc:  # noqa: BLE001
        if 'timeout' in str(exc).lower():
            tag = label or Path(remote_path).name
            print(f'[colab] transient timeout fetching {tag} ({exc}); continuing poll', flush=True)
        return False


def _classify_artifact_fetch_rc(job_rc, dl_err=''):
    """Return 75 (infra lost, no business retry burn) when a zero-rc job fails only on download timeout."""
    if job_rc:
        return int(job_rc)
    low = str(dl_err or '').lower()
    if 'cli-download-timeout' in low or 'timeout' in low:
        return 75
    return 1


def _no_privacy_enabled():
    cp_all = read_json(POLICY, {}) or {}
    return bool(cp_all.get('no_privacy_rules') or (cp_all.get('colab') or {}).get('no_privacy_rules'))


def _hard_exclude_patterns():
    cp_all = read_json(POLICY, {}) or {}
    return tuple(str(x).strip().lower() for x in (cp_all.get('privacy_hard_exclude') or ()) if str(x or '').strip())


def gate(idx, live_balance=None, s=None, t=None):
    """Return (ok, reason). Allows launch when balance - held - new_rate >= cu_floor and concurrency is under caps.
    Lowers the effective floor to 0 when an expiring CU tranche is within 14 days of its exhaust deadline."""
    p, s, t = policy(), sessions() if s is None else s, now() if t is None else t
    if p.get('enabled') is False:
        return False, 'policy.json colab.enabled=false'
    floor = float(p.get('cu_floor', 100))
    lead_days = float(p.get('exhaust_lead_days', 10.0))
    gpu, _, rate = SLOTS[idx]
    st = read_json(BALANCE, {}) or {}
    for tr in st.get('tranches') or ():
        try:
            if float(tr.get('remaining_cu') or 0) <= 1e-6:
                continue
            exp_s = str(tr.get('expires_at') or '')
            if not exp_s:
                continue
            from datetime import datetime, timezone, timedelta
            dt = datetime.fromisoformat(exp_s.replace('Z', '+00:00'))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone(timedelta(hours=8)))
            if (dt.timestamp() - lead_days * 86400.0 - t) / 86400.0 <= 14.0:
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
    p = CLAIMS / (ent['endpoint'] + '.json')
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
        try:
            (CLAIMS / (ent['endpoint'] + '.json')).unlink()
        except FileNotFoundError:
            pass


# ------------------------------------------------------------------ acquire / release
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
        name = f'xk-colab-{idx}-{int(now())}'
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
    """Safety net when hub/agent stops: terminate untracked xk-colab-* sessions and idle or driverless sessions."""
    be = be or Backend()
    live = be.sessions()
    s, t, out = sessions(), now(), []
    known = {v['session'] for v in s.values()}
    for x in live:
        if x['name'].startswith('xk-colab-') and x['name'] not in known:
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


# ------------------------------------------------------------------ Drive
def rclone(args, timeout=600):
    env = dict(os.environ, RCLONE_CONFIG=RCLONE_CONF)
    p = subprocess.run([RCLONE] + args + ['--retries', '2', '--low-level-retries', '3', '--timeout', '60s'],
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'rclone {args[0]} failed')      # Suppress rclone output to avoid leaking sensitive details
    return p.stdout


def drive_ls(path, recursive=True):
    out = rclone(['lsjson', '--hash', '--files-only'] + (['-R'] if recursive else []) + ['gdrive-own:' + path], timeout=300)
    return json.loads(out or '[]')


def catalog():
    return read_json(STATE / 'drive-catalog.json', {}) or {}


def prewarm_files(files, budget=None, log=print):
    """Upload [(rel_path, local_path)] -> Drive entries [{id, path, sha256, bytes}], deduplicating by sha256.
    Raises ValueError if upload size exceeds budget (avoid burning session CU on large uploads)."""
    cat, items, todo = catalog(), [], []
    for rel, p in files:
        sha, size = sha256(p), p.stat().st_size
        ent = cat.get(sha)
        if not ent:
            try:
                got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
            except RuntimeError:
                got = []                 # Directory does not exist yet
            if got and (got[0].get('Hashes') or {}).get('sha256') == sha:
                ent = cat[sha] = dict(id=got[0]['ID'], bytes=got[0]['Size'])
        if ent:
            items.append(dict(id=ent['id'], path=rel, sha256=sha, bytes=size))
        else:
            todo.append((rel, p, sha, size))
    need = sum(x[3] for x in todo)
    if budget is not None and need > budget:
        raise ValueError(f'{need / 2**20:.0f} MiB of inputs not prewarmed to Drive (> {budget / 2**20:.0f} MiB); run '
                         f'`python -m x_sched.kernel.colab prewarm <script>` first, or use # drive_inputs=')
    for rel, p, sha, size in todo:
        t0 = now()
        rclone(['copyto', str(p), f'gdrive-own:{CACHE}/{sha[:2]}/{sha}'], timeout=max(600, size // (256 * 1024)))
        got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
        if not got or (got[0].get('Hashes') or {}).get('sha256') != sha:
            raise RuntimeError(f'Drive sha256 mismatch for {rel}')
        cat[sha] = dict(id=got[0]['ID'], bytes=size, first=rel, ts=now())
        write_json(STATE / 'drive-catalog.json', cat)
        items.append(dict(id=got[0]['ID'], path=rel, sha256=sha, bytes=size))
        log(f'[colab] prewarmed {rel} {size / 2**20:.1f} MiB -> Drive in {now() - t0:.0f}s')
    write_json(STATE / 'drive-catalog.json', cat)
    return items


def drive_inputs(text):
    """Parse `# drive_inputs=phd-data/<line>/<path>:<dest_rel>[,...]` and hub-supplied XK_DRIVE_INPUTS into Drive entries."""
    labels = [x for x in (os.environ.get('XK_DRIVE_INPUTS') or '').split(',') if x.strip()]
    specs = list(labels)
    for m in re.finditer(r'^\s*#\s*drive_inputs=(\S+)', text, re.M):
        specs += m[1].split(',')
    items = []
    if specs:
        for spec in specs:
            src, _, dst = spec.partition(':')
            src, dst = src.strip().strip('/'), dst.strip().rstrip('/')
            if not src.startswith('phd-data/') or not safe_rel(src.replace('phd-data/', '', 1)) or not safe_rel(dst):
                raise ValueError(f'invalid drive_inputs path: {spec}')
            stat = json.loads(rclone(['lsjson', '--stat', '--hash', 'gdrive-own:' + src], timeout=120) or '{}')
            rows = drive_ls(src) if stat.get('IsDir') else [dict(stat, Path='')]
            for r in rows:
                sha = (r.get('Hashes') or {}).get('sha256')
                rel = dst + ('/' + r['Path'] if r['Path'] else '')
                if not sha or not safe_rel(rel):
                    raise ValueError(f'Drive file missing sha256 or unsafe path: {src}/{r["Path"]}')
                items.append(dict(id=r['ID'], path=rel, sha256=sha, bytes=r['Size'],
                                  # Labeled dataset archives are unpacked into $XP_DATA/<label> on the VM after sha256 check
                                  unpack=spec in labels and rel.endswith(('.tar', '.tar.zst'))))
    return items


def access_token():
    """Return a short-lived Drive access token (no refresh token), renewing locally if <25 min remains. Never log."""
    import configparser
    from datetime import datetime
    def read():
        c = configparser.ConfigParser(interpolation=None)
        c.read(TOKEN_CONF)
        tok = json.loads(c['gdrive']['token'])
        return tok['access_token'], datetime.fromisoformat(tok['expiry'].replace('Z', '+00:00')).timestamp()
    try:
        tok, exp = read()
    except (KeyError, OSError, ValueError):
        tok, exp = None, 0
    if exp - now() < 1500:
        mod = str(_COLAB_CFG.get('token_renew_module') or 'source_drive')
        if _MODULE_NAME.fullmatch(mod):
            subprocess.run([sys.executable, '-c', f'import {mod}; {mod}.renew([], local=True, log=False)'],
                           cwd=str(WS), capture_output=True, timeout=120)
        tok, exp = read()
    if exp - now() < 600:
        raise RuntimeError('Drive access token renewal failed')
    return tok


def prewarm_cmd(script):
    """Prewarm large inputs for a job script to Drive before acquiring a Colab session."""
    from . import schema
    text = Path(script).read_text()
    work = os.environ.get('XP_WORK') or os.path.expanduser(_cluster_mod.hub_work_default())
    files = [(r, p) for r, p in collect_inputs(work, schema.header(text)['needs_files']) if p.stat().st_size >= BIG]
    items = prewarm_files(files)
    di = drive_inputs(text)
    print(json.dumps(dict(prewarmed=len(items), mib=round(sum(x['bytes'] for x in items) / 2**20, 1),
                          drive_inputs=len(di), drive_inputs_gib=round(sum(x['bytes'] for x in di) / 2**30, 2)), ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ Job driver
RUNNER = r'''
import hashlib,json,os,signal,subprocess,sys,tarfile,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
raw=d/'in.tar'
with raw.open('wb') as out:
 for i in range(m['parts']):
  p=d/('in.part%03d'%i);out.write(p.read_bytes());p.unlink()
assert hashlib.sha256(raw.read_bytes()).hexdigest()==m['tar_sha256'],'input-tar-sha-mismatch'
w.mkdir(parents=True,exist_ok=True)
with tarfile.open(raw) as t:t.extractall(w,filter='data')
raw.unlink()
for f in m['files']:
 assert hashlib.sha256((w/f['path']).read_bytes()).hexdigest()==f['sha256'],'input-sha-mismatch:'+f['path']
sup=d/'sup.py';sup.write_text(__SUP__)
subprocess.Popen([sys.executable,str(sup)],cwd=w,stdin=subprocess.DEVNULL,stdout=open(d/'sup.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
print('XK_STARTED')
'''
SUP = r'''
import hashlib,json,os,shutil,signal,subprocess,tarfile,threading,time
from pathlib import Path
d=Path(__D__);w=d/'work';m=json.loads((d/'manifest.json').read_text())
rt=d/'rt';rt.mkdir(exist_ok=True)
if m.get('sitecustomize'):(rt/'sitecustomize.py').write_text(m['sitecustomize'])
env=dict(os.environ,**m['env'],XP_WORK=str(w),XP_DATA=str(w/'data'),XP_PY='python3',JOB_PROGRESS=str(d/'progress.json'),
 XK_CHECKPOINT_FILE=str(d/'checkpoint.json'),CUDA_VISIBLE_DEVICES='0',PYTHONUNBUFFERED='1',
 PYTHONPATH=str(rt)+':'+str(w/'tools'/'scripts')+(':'+os.environ['PYTHONPATH'] if os.environ.get('PYTHONPATH') else ''))
_gpu={};_cp=[0,0]
def _host():
 a=[int(x) for x in open('/proc/stat').readline().split()[1:]];i,t=a[3]+a[4],sum(a);di,dt=i-_cp[0],t-_cp[1];first=_cp[1]==0;_cp[0],_cp[1]=i,t
 mi={l.split(':')[0]:int(l.split()[1]) for l in open('/proc/meminfo')}
 return dict(cpu_pct=None if first or dt<=0 else round(100*(1-di/dt),1),cpu_n=os.cpu_count(),
             ram_used_gib=(mi['MemTotal']-mi['MemAvailable'])/2**20,ram_total_gib=mi['MemTotal']/2**20)
def _sample_gpu():
 while True:
  try:_gpu.update(_host())
  except Exception:pass
  try:
   r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
   u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
   _gpu.update(util_pct=u,memory_used_gib=g/1024,total_memory_gib=tot/1024)
   gp=d.parent/'_gpu.tmp';gp.write_text(json.dumps(dict(ts=time.time(),**_gpu)));gp.replace(d.parent/'_gpu.json')
  except Exception:pass
  try:Path('/content/.keepalive').touch()
  except Exception:pass
  time.sleep(8)
threading.Thread(target=_sample_gpu,daemon=True).start()
def st(**k):
 q=d/'status.tmp';q.write_text(json.dumps({**_gpu,**(dict(ts=time.time(),**k))}));q.replace(d/'status.json')
dr=m.get('drive') or []
tk=d/'drive.token';tok=tk.read_text().strip() if tk.exists() else None
if dr:
 import concurrent.futures as cf,requests
 t1=time.time();done=[0]
 C=Path('/content/xk/_cache');C.mkdir(parents=True,exist_ok=True)
 def get(it):
  # Cache files by sha256 in _cache so stacked jobs on the same VM reuse them without extra disk
  q=w/it['path'];q.parent.mkdir(parents=True,exist_ok=True);c=C/it['sha256'];err=None
  if not c.exists():
   for k in range(4):
    try:
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%it['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(c)+'.part%d'%os.getpid()
     with open(tmp,'wb') as f:
      for c_ in r.iter_content(8<<20):f.write(c_);h.update(c_)
     if h.hexdigest()!=it['sha256']:raise ValueError('drive-sha-mismatch:'+it['path'])
     os.replace(tmp,c);done[0]+=it['bytes'];err=None;break
    except Exception as e:
     err=e;time.sleep(5*(k+1))
   if err:raise err
  if q.is_symlink() or q.exists():q.unlink()
  try:os.link(c,q)              # Hardlink avoids duplicate storage while appearing as a regular file inside the job workspace
  except OSError:shutil.copy2(c,q)
 try:
  st(state='staging',files=len(dr),bytes=sum(x['bytes'] for x in dr))
  with cf.ThreadPoolExecutor(8) as ex:list(ex.map(get,dr))
  for it in dr:
   if not it.get('unpack'):continue
   q=w/it['path'];dst=q.parent;u=C/'u'/it['sha256'];st(state='unpacking',file=it['path'])
   (C/'u').mkdir(exist_ok=True);lk=Path(str(u)+'.lock')
   while not (u/'.xk-done').exists():          # Unpack once per VM: first job acquires the lock dir, others wait
    try:
     lk.mkdir()
    except FileExistsError:
     time.sleep(5);continue
    try:
     if not (u/'.xk-done').exists():
      u.mkdir(parents=True,exist_ok=True)
      subprocess.run(['tar']+(['--use-compress-program=zstd'] if str(q).endswith('.zst') else [])+['-xf',str(C/it['sha256']),'-C',str(u)],check=True)
      ks=[e for e in u.iterdir()]
      if len(ks)==1 and ks[0].is_dir():
       for e in list(ks[0].iterdir()):e.rename(u/e.name)
       ks[0].rmdir()
      (u/'.xk-done').write_text('ok')
    finally:
     lk.rmdir()
   q.unlink()
   subprocess.run(['cp','-al',str(u)+'/.',str(dst)+'/'],check=True)   # Hardlink the unpacked tree into dst
   (dst/'.xk-done').unlink(missing_ok=True)
  (d/'staged.json').write_text(json.dumps(dict(files=len(dr),bytes=done[0],seconds=round(time.time()-t1,1))))
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=1,t0=time.time(),end=time.time(),result=dict(error='drive staging: '+type(e).__name__+': '+str(e)[:200]));raise SystemExit(1)
exec(__ENVFN__)
exec(__COLLECT__)
_up=None
ev=m.get('envspec')
if ev:
 # Restore or build # env=<tag> into /content/envs/<tag> (reusing .env_ok or Drive cache)
 st(state='env',tag=ev['tag'])
 try:
  py,einfo=xk_env(ev,tok,d)
  env['XP_PY']=py;(d/'env.json').write_text(json.dumps(einfo))
  if einfo.get('how')=='built' and ev.get('folder') and tok:
   _up=threading.Thread(target=xk_env_upload,args=(ev,tok,d),daemon=True);_up.start()
 except Exception as e:
  tk.unlink(missing_ok=True);st(state='done',rc=79,t0=time.time(),end=time.time(),result=dict(error='env: '+type(e).__name__+': '+str(e)[:400]));raise SystemExit(1)
tk.unlink(missing_ok=True)
pre_dirs=xk_dirs(w)
t0=time.time()
env['MPLBACKEND']='Agg'   # Override Colab's inline matplotlib backend so headless scripts do not fail on import
p=subprocess.Popen(['bash','job.sh'],cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=open(d/'job.log','ab'),stderr=subprocess.STDOUT,start_new_session=True)
(d/'job.pid').write_text(str(p.pid))
while p.poll() is None:
 u=g=tot=None
 try:
  r=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
  u,g,tot=[float(x) for x in r.stdout.splitlines()[0].split(',')]
 except Exception:pass
 st(state='running',pid=p.pid,t0=t0,util_pct=u,memory_used_gib=None if g is None else g/1024,total_memory_gib=None if tot is None else tot/1024)
 Path('/content/.keepalive').touch();time.sleep(10)
rc=p.returncode;res=None;t_end=time.time()
try:
 import signal as _sig
 os.killpg(p.pid,_sig.SIGTERM)
 _kt=time.monotonic()+5.0
 while time.monotonic()<_kt:
  try:os.killpg(p.pid,0)
  except ProcessLookupError:break
  time.sleep(0.2)
 try:os.killpg(p.pid,_sig.SIGKILL)
 except ProcessLookupError:pass
except Exception:pass
try:
 _arc='result.tar.gz'
 if m['outputs']:            # Declared # outputs=: support glob patterns without discarding partial outputs
  matched=[];miss=[]
  for o in m['outputs']:
   if any(ch in o for ch in '*?['):
    hits=sorted(q for q in w.glob(o) if q.exists())
    if hits:matched.extend((str(q.relative_to(w)),q) for q in hits)
    else:miss.append(o)
   else:
    q=w/o
    if q.exists():matched.append((o,q))
    else:miss.append(o)
  if matched:
   seen=set();roots=[]
   with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
    for arc,q in matched:
     if arc not in seen:seen.add(arc);t.add(q,arcname=arc);roots.append(arc)
  elif rc==0:
   files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
   with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
    for r in files:t.add(w/r,arcname=r,recursive=False)
  else:
   raise FileNotFoundError('missing outputs: '+','.join(miss[:5]))
 else:                       # Undeclared outputs: auto-collect files created or modified after t0
  files,roots=xk_collect(w,t0,{f['path'] for f in m['files']},m['result_max'],pre_dirs)
  with tarfile.open(d/_arc,'w:gz',compresslevel=1) as t:
   for r in files:t.add(w/r,arcname=r,recursive=False)
 b=(d/_arc).read_bytes();res=dict(sha256=hashlib.sha256(b).hexdigest(),bytes=len(b),archive=_arc,collected=roots[:500])
 if len(b)>m['result_max']:raise ValueError('result too large')
except Exception as e:
 res=dict(error=type(e).__name__+': '+str(e)[:300])
if _up is not None:
 st(state='env-upload',rc=rc,t0=t0,end=t_end);_up.join(900)     # Wait up to 15 min for newly built env cache upload to Drive
st(state='done',rc=rc,t0=t0,end=t_end,result=res)
'''
# VM-side helpers embedded into SUP (also exec'd directly in unit tests)
COLLECT = r"""
def xk_dirs(w):
 import os
 out=set()
 for dp,ds,fs in os.walk(w):
  r=os.path.relpath(dp,w)
  if r=='.':ds[:]=[x for x in ds if x not in ('data','_xkenv')];continue
  out.add(r)
 return out
def xk_collect(w,t0,inputs,cap,pre_dirs):
 import os
 SKIPD={'__pycache__','.cache','.ipynb_checkpoints','.pytest_cache'}
 out,tot=[],0
 for dp,ds,fs in os.walk(w):
  rd=os.path.relpath(dp,w);rd='' if rd=='.' else rd
  if not rd:ds[:]=[x for x in ds if x not in ('data','_xkenv')]
  ds[:]=[x for x in ds if x not in SKIPD]
  for f in fs:
   r=rd+'/'+f if rd else f
   if r in inputs or f.endswith('.tmp') or r=='job.sh':continue
   q=os.path.join(dp,f)
   if os.path.islink(q):continue
   s=os.stat(q)
   if s.st_mtime<=t0:continue
   tot+=s.st_size;out.append(r)
 if tot>cap:raise ValueError('auto-collected outputs %d bytes > result_max %d (declare # outputs= or write less)'%(tot,cap))
 roots=set()
 for r in out:
  ps=r.split('/');root=r
  for i in range(1,len(ps)):
   pre='/'.join(ps[:i])
   if pre not in pre_dirs:root=pre;break
  roots.add(root)
 return sorted(out),sorted(roots)
"""
ENVFN = r"""
def xk_env(ev,tok,d):
 import hashlib,os,shutil,subprocess,sys,time
 from pathlib import Path
 tag,lsha=ev['tag'],ev['lock_sha'];root=Path('/content/envs');E=root/tag;root.mkdir(parents=True,exist_ok=True)
 def ok():
  try:return ('lock_sha256='+lsha) in (E/'.env_ok').read_text().split('\n')
  except OSError:return False
 t1=time.time();info=dict(tag=tag,lock_sha=lsha,how='session' if ok() else '')
 spec=Path('/content/xk/_envspec');spec.mkdir(parents=True,exist_ok=True)
 shutil.copytree(d/'work'/'_xkenv',spec,dirs_exist_ok=True)
 ix=spec/tag/'index.txt'
 if ix.exists():            # Prefer official PyPI first inside Google's network (same lockfile versions)
  lines=ix.read_text().splitlines();ix.write_text('\n'.join(['index-url https://pypi.org/simple']+[x for x in lines if x.strip()!='index-url https://pypi.org/simple'])+'\n')
 c=ev.get('cache')
 if not ok() and c and tok:
  lk=root/('.'+tag+'.restore');
  while True:
   try:lk.mkdir();break
   except FileExistsError:time.sleep(5)
  try:
   if not ok():
    import requests
    cd=Path('/content/xk/_envcache');cd.mkdir(parents=True,exist_ok=True);q=cd/c['sha256']
    if not q.exists():
     r=requests.get('https://www.googleapis.com/drive/v3/files/%s?alt=media&supportsAllDrives=true'%c['id'],headers={'Authorization':'Bearer '+tok},stream=True,timeout=120)
     r.raise_for_status();h=hashlib.sha256();tmp=str(q)+'.part'
     with open(tmp,'wb') as f:
      for b in r.iter_content(8<<20):f.write(b);h.update(b)
     if h.hexdigest()!=c['sha256']:raise ValueError('env cache sha256 mismatch')
     os.replace(tmp,q)
    t2=time.time();subprocess.run(['tar','-I','zstd -d -T0','-xf',str(q),'-C',str(root)],check=True)
    info.update(how='drive-cache',restore_s=round(time.time()-t2,1),cache_bytes=c.get('bytes'))
  finally:
   lk.rmdir()
 mk=Path('/content/xk/.uv_ok')
 if not mk.exists():        # build_env.sh requires uv >= 0.8 for 'uv python install --no-bin'
  subprocess.run([sys.executable,'-m','pip','install','-q','-U','uv>=0.8'],check=False,capture_output=True)
  if shutil.which('uv'):mk.write_text('ok')
 ve=dict(os.environ,XP_MACHINE='colab',MPLBACKEND='Agg',ENV_MIN_FREE_GB='10',ENV_PROBE_GPU='0',CUDA_VISIBLE_DEVICES='0')
 ve.pop('XP_PY',None)
 if shutil.which('uv'):ve['UV']=shutil.which('uv')
 if info['how']=='drive-cache':ve['ENV_FORCE_PROBE']='1'      # Re-run verification probe on this GPU after cache restore
 fresh=not ok()
 with open(d/'env.log','ab') as lg:
  r=subprocess.run(['bash',str(spec/'build_env.sh'),tag,str(root)],env=ve,stdout=subprocess.PIPE,stderr=lg,text=True,timeout=5400)
 out=[x for x in (r.stdout or '').splitlines() if x.startswith(('ENV_OK','ENV_FAIL','ENV_UNSUPPORTED','ENV_PROBE'))]
 if r.returncode or not out or not out[-1].startswith('ENV_OK '):
  tail=(d/'env.log').read_text(errors='replace')[-600:].replace('\n',' | ')
  raise RuntimeError('build_env.sh rc=%s %s; log tail: %s'%(r.returncode,(out[-1] if out else 'no ENV_ line'),tail))
 if fresh and info['how']!='drive-cache':info['how']='built'
 pr=[x for x in out if x.startswith('ENV_PROBE')]
 info.update(seconds=round(time.time()-t1,1),probe=pr[-1][:400] if pr else '')
 return str(E/'bin'/'python'),info
def xk_env_upload(ev,tok,d):
 import json,os,shutil,subprocess,time
 from pathlib import Path
 t1=time.time();root=Path('/content/envs');tag=ev['tag']
 try:
  if not shutil.which('zstd'):raise RuntimeError('no zstd')
  out=Path('/content/xk/_envcache')/('up-'+ev['name']);out.parent.mkdir(parents=True,exist_ok=True)
  subprocess.run('tar -C %s -cf - %s .envpack/python | zstd -T0 -3 -q -f -o %s'%(root,tag,out),shell=True,check=True)
  import requests
  size=out.stat().st_size
  r=requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true',
   headers={'Authorization':'Bearer '+tok,'Content-Type':'application/json; charset=UTF-8','X-Upload-Content-Type':'application/octet-stream','X-Upload-Content-Length':str(size)},
   data=json.dumps(dict(name=ev['name'],parents=[ev['folder']])),timeout=60)
  r.raise_for_status();url=r.headers['Location'];pos=0
  with open(out,'rb') as f:
   while pos<size:
    b=f.read(64<<20);end=pos+len(b)-1
    rr=requests.put(url,headers={'Content-Range':'bytes %d-%d/%d'%(pos,end,size)},data=b,timeout=900)
    if rr.status_code not in (200,201,308):raise RuntimeError('upload http %d'%rr.status_code)
    pos=end+1
  out.unlink()
  (d/'env_upload.json').write_text(json.dumps(dict(ok=True,bytes=size,seconds=round(time.time()-t1,1))))
 except Exception as e:
  (d/'env_upload.json').write_text(json.dumps(dict(ok=False,error=type(e).__name__+': '+str(e)[:200],seconds=round(time.time()-t1,1))))
"""
KEEP = r'''
import time
from pathlib import Path
d=Path(__D__);t0=time.time()
while time.time()-t0<__T__:
 s=d/'status.json'
 try:
  import json
  if json.loads(s.read_text()).get('state')=='done':break
 except Exception:pass
 time.sleep(15)
'''
KILL = r'''
import os,signal
from pathlib import Path
p=Path(__D__)/'job.pid'
if p.exists():
 try:os.killpg(int(p.read_text()),signal.SIGTERM)
 except ProcessLookupError:pass
'''


def safe_rel(p, chosen=False):
    """Whether a path may go to a Colab VM or come back from it. `chosen`: its name alone does not keep it back, because the submission has
    already sorted out the secrets, as in the code of a job, or because it is a result."""
    q, private = PurePosixPath(p), not _no_privacy_enabled()
    if not p or q.is_absolute() or '..' in q.parts or '\\' in p or DENIED_CRED_ONLY.search(p) or not chosen and is_secret(p):
        return False
    if private and ((_PATH_GUARD or not chosen) and DENIED.search(p) or not chosen and looks_secret(p)):
        return False
    pl = str(p).lower()
    if any(pat in pl for pat in _hard_exclude_patterns()):
        return False
    return True


def say_left_out(names):
    if names:
        print(f"[colab] not sent, because the names look like credentials or private data: {', '.join(names[:5])}"
              + (f' and {len(names) - 5} more' if len(names) > 5 else ''))


def collect_inputs(work, needs):
    """Resolve needs_files (workspace-relative) -> [(rel_path, abs_path)]. Fail-closed on missing or denied paths."""
    files, left_out = [], []
    for n in needs:
        if not safe_rel(n):
            raise ValueError(f'{n} does not go to Colab, because its name looks like a credential or private data')
        p = Path(work) / n
        if p.is_symlink() and not p.resolve().exists() or not p.exists():
            raise FileNotFoundError(f'input missing: {n}')
        if p.is_dir():
            for q in sorted(p.rglob('*')):
                r = str(q.relative_to(work))
                if q.is_file() and '__pycache__' not in r:
                    if safe_rel(r):
                        files.append((r, q))
                    else:
                        left_out.append(r)
        else:
            files.append((n, p))
    say_left_out(left_out)
    return files


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_bundle(work, script, needs, outputs, env, tmp, max_bytes, files=None):
    files = collect_inputs(work, needs) if files is None else files
    total = sum(p.stat().st_size for _, p in files)
    if total > max_bytes:
        raise ValueError(f'inputs {total / 2**30:.2f} GiB > staging cap {max_bytes / 2**30:.2f} GiB')
    tar = Path(tmp) / 'in.tar'
    with tarfile.open(tar, 'w') as t:
        t.add(script, arcname='job.sh')
        for r, p in files:
            t.add(p.resolve(), arcname=r)
    man = dict(files=[dict(path='job.sh', sha256=sha256(script))] + [dict(path=r, sha256=sha256(p)) for r, p in files],
               outputs=list(outputs), env=env, tar_sha256=sha256(tar), result_max=RESULT_MAX,
               parts=max(1, -(-tar.stat().st_size // PART)))
    return tar, man


class EnvSpecError(Exception):
    pass


def code_snapshot(sha, dst):
    """Extract a hub code snapshot <sha>.tgz into dst and return [(rel_path, local_path)], or None if absent/invalid."""
    for c in (Path(os.path.expanduser('~/.xkernel/code')) / f'{sha}.tgz', WS / '_xk_colab' / 'code' / f'{sha}.tgz'):
        if not c.is_file() or sha256(c) != sha:
            continue
        out = []
        with tarfile.open(c) as tf:
            packed = [m for m in tf.getmembers() if m.isfile() and '__pycache__' not in m.name]
            ms = [m for m in packed if safe_rel(m.name, chosen=True)]
            tf.extractall(dst, members=ms, filter='data')
        say_left_out([m.name for m in packed if m not in ms])
        for m in ms:
            out.append((m.name, Path(dst) / m.name))
        return out
    return None


def env_spec(tag):
    """Build manifest entry and bundle files for # env=<tag> from tools/envs/<tag>/ + build_env.sh,
    attaching existing Drive cache metadata or target upload folder ID when available."""
    sd = WS / 'tools' / 'envs'
    if not re.fullmatch(r'[\w.+-]+', tag) or not all((sd / tag / f).is_file() for f in ('lock.txt', 'python_version', 'probe.py')) \
            or not (sd / 'build_env.sh').is_file():
        raise EnvSpecError(f'incomplete env spec in tools/envs/{tag}/ (requires lock.txt, python_version, probe.py, and build_env.sh)')
    files = [('_xkenv/build_env.sh', sd / 'build_env.sh')] + [(f'_xkenv/{tag}/{p.name}', p) for p in sorted((sd / tag).iterdir()) if p.is_file()]
    lsha = sha256(sd / tag / 'lock.txt')
    name = f'{tag}-{lsha[:16]}.tar.zst'
    spec = dict(tag=tag, lock_sha=lsha, name=name, cache=None, folder=None)
    try:
        folder = f'{ENV_CACHE}/{tag}'
        got = [x for x in drive_ls(folder, recursive=False) if x.get('Name') == name and (x.get('Hashes') or {}).get('sha256')]
        if got:
            spec['cache'] = dict(id=got[0]['ID'], sha256=got[0]['Hashes']['sha256'], bytes=got[0]['Size'])
    except RuntimeError:
        try:
            rclone(['mkdir', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            pass
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if not spec['cache']:
        try:
            st = json.loads(rclone(['lsjson', '--stat', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120) or '{}')
            spec['folder'] = st.get('ID') if st.get('IsDir') else None
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            pass
    return spec, files


_TIMING_LINE_RE = re.compile(r'\[colab\] \S+ \{"')  # bridge timing record: "[colab] <label> {json}"
_PY_EXC_RE = re.compile(
    r'(?:^|[\s\]\)])((?:[A-Za-z_][A-Za-z0-9_.]*\.)?'
    r'(?:ModuleNotFoundError|ImportError|KeyError|ValueError|TypeError|AttributeError|'
    r'RuntimeError|AssertionError|FileNotFoundError|NameError|SyntaxError|IndexError|OSError)'
    r':\s*.+?)\s*$'
)


def extract_first_error_summary(log_text: str) -> tuple[str, str]:
    """Extract (first_root_error, last_error) from remote job log lines.

    Prioritizes the earliest ModuleNotFoundError/ImportError when present so
    downstream secondary errors (e.g., KeyError after plugin import failure)
    and trailing `[colab] timing` JSON never obscure the root cause.
    """
    first_any = ''
    first_import = ''
    last_any = ''
    for raw in (log_text or '').splitlines():
        line = raw.strip()
        if not line or _TIMING_LINE_RE.match(line):
            continue
        m = _PY_EXC_RE.search(line)
        if not m:
            continue
        exc = re.sub(r'\s+', ' ', m.group(1)).strip()
        if not first_any:
            first_any = exc
        if not first_import and exc.startswith(('ModuleNotFoundError:', 'ImportError:')):
            first_import = exc
        last_any = exc
    root = first_import or first_any
    return root, last_any


def _refresh_extracted_mtimes(extract_base, members, *, floor_ts):
    """Ensure every freshly returned Colab output file has mtime >= floor_ts.
    Ephemeral Colab jobs often copy fixtures via shutil.copy2 or tar -x, preserving
    old timestamps that would otherwise trip strict_after output verification (rc=6)."""
    base = Path(extract_base)
    touch_ts = max(time.time(), float(floor_ts))
    updated = 0
    for m in members:
        if not m.isfile():
            continue
        dst = base / m.name
        try:
            if dst.stat().st_mtime < floor_ts:
                os.utime(dst, (touch_ts, touch_ts))
                updated += 1
        except OSError:
            pass
    return updated


def returned_files(members, outputs, inputs, work):
    """What to unpack of a result archive, and which files to leave alone because the user has a credential or private file with that name."""
    members = [m for m in members if safe_rel(m.name, chosen=True)]
    if outputs:                # Match glob patterns on extraction to mirror VM-side packing
        return [m for m in members if (m.isfile() or m.isdir())
                and any(m.name == o or m.name.startswith(o.rstrip('/') + '/')
                        or (any(ch in o for ch in '*?[') and fnmatch.fnmatchcase(m.name, o)) for o in outputs)], []
    # Auto-collected outputs: never overwrite uploaded inputs, data/, or _xkenv/
    members = [m for m in members if m.isfile() and m.name not in inputs and not m.name.startswith(('data/', '_xkenv/'))]
    mine = [m.name for m in members if not safe_rel(m.name) and os.path.lexists(os.path.join(work, m.name))]
    return [m for m in members if m.name not in mine], mine


def result_download_timeout(size_bytes: int | float = 0) -> int:
    """Compute generous download timeout (>=600s) for Colab result archives."""
    mib = max(0.0, float(size_bytes or 0.0)) / (2 ** 20)
    return max(600, min(1800, int(180 + mib * 4.0)))


COMMON_HELPERS = tuple(_COLAB_CFG.get('helpers') or ())   # cluster.json colab.helpers: shared helper scripts shipped with every bundle


def job_environment(gpu_gib):
    """The variables of a job on a GPU with `gpu_gib`: its limits, and what its user passed on with --env."""
    env = {k: os.environ[k] for k in ('XP_GPU_GIB', 'XP_ALLOC_GIB', 'XP_CPU', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS', 'XK_TASK', 'XK_ATTEMPT',
                                       'XP_JOB', 'XP_JOB_BASE', 'XP_MACHINE') if k in os.environ}
    env.update(json.loads(os.environ.get('XK_JOB_ENV') or '{}'))
    return {**env, 'XP_GPU_FRACTION': f"{min(0.95, float(os.environ.get('XP_GPU_GIB') or 0) / gpu_gib):.4f}"}


def run(script, be=None, poll_s=15):
    """Invoked by the agent as an exec wrapper; returns the job exit code while streaming stdout to the job log."""
    from . import schema
    idx = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    attempt = re.sub(r'[^A-Za-z0-9_.~-]', '_', os.environ.get('XK_ATTEMPT') or os.environ.get('XP_ATTEMPT_ID') or str(int(now())))
    task = os.environ.get('XK_TASK', attempt)
    work = os.environ.get('XP_WORK') or os.getcwd()
    text = Path(script).read_text()
    h = schema.header(text)
    needs = json.loads(os.environ.get('XK_NEEDS_FILES') or 'null') or h['needs_files']
    # Ship configured common workspace helper scripts into the empty Colab VM.
    needs = list(needs) + [x for x in COMMON_HELPERS if x not in needs and (Path(work) / x).is_file()]
    outputs = h['outputs']                 # Optional; if omitted, VM auto-collects files modified after t0
    if not all(safe_rel(o, chosen=True) for o in outputs):
        print('[colab] rejected: invalid # outputs= path (must be workspace-relative)'); return 2
    m_code = re.search(r'^\s*#\s*xk_code=(\S+)', text, re.M)
    m_sha = re.search(r'^\s*#\s*xk_code_sha=([0-9a-f]{64})\s*$', text, re.M)
    code_roots = [c.strip('/') for c in (m_code[1].split(',') if m_code else []) if c.strip('/')]
    tag = (h.get('env') or '').strip()
    with locked():
        ent = sessions().get(idx)
    if not ent or ent.get('stage') != 'up':
        print(f'[colab] slot {idx} has no active session'); return 75
    be = be or Backend()
    name, d = ent['session'], f'{REMOTE}/{attempt}'
    be_raw = be

    class _Locked:                     # Serialize kernel execute calls only; HTTP upload/download stays concurrent
        def __getattr__(self, k):
            f = getattr(be_raw, k)
            if k != 'execute':
                return f

            def g(*a, **kw):
                with cli_lock(idx):
                    return f(*a, **kw)
            return g
    be = _Locked()
    env = job_environment(SLOTS[idx][1])
    est_h = max(0.25, float(os.environ.get('XK_EST_S') or h['est_s'] or h['est_h'] * 3600 or 3600) / 3600)
    stop = {'v': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(v=True))
    with tempfile.TemporaryDirectory(prefix='xkcolab-') as tmp:
        tmp = Path(tmp)
        try:
            tb = now()
            snap = code_snapshot(m_sha[1], tmp / 'code') if (m_sha and code_roots) else None
            if snap is not None:           # Use hub code snapshot (already filtered) plus remaining inputs from XP_WORK
                rest = [n for n in needs if n.strip('/') not in code_roots]
                files = collect_inputs(work, rest)
                have = {r for r, _ in files}
                files = [(r, p) for r, p in snap if r not in have] + files
            else:
                files = collect_inputs(work, needs)
            envspec, envfiles = (env_spec(tag) if tag else (None, []))
            big = [(r, p) for r, p in files if p.stat().st_size >= BIG]
            small = [x for x in files if x not in big]
            cap_mib = float(policy().get('max_upload_mib', MAX_UPLOAD_MIB))
            up_mib = sum(p.stat().st_size for _, p in small) / 2**20
            if up_mib > cap_mib:
                print(f'[colab] code bundle {up_mib:.0f} MiB > limit {cap_mib:.0f} MiB (narrow # code= / # needs_files= '
                      f'and stage large files via Drive needs labels), rc={RC_STAGE}'); return RC_STAGE
            tar, man = build_bundle(work, script, needs, outputs, env, tmp, int(float(policy().get('max_stage_gib', 5)) * 2**30),
                                    files=small + envfiles)
            man['envspec'] = envspec
            t_bundle = now() - tb
            drive = prewarm_files(big, budget=PREWARM_IN_SESSION_MAX) + drive_inputs(text)
            cap = float(policy().get('max_drive_gib', 100)) * 2**30
            if sum(x['bytes'] for x in drive) > cap:
                raise ValueError(f'Drive inputs exceed {cap / 2**30:.0f} GiB limit')
            man['drive'] = drive
            from .agent import TORCH_STARTUP      # Same GPU memory/thread cap startup hook used on local nodes
            man['sitecustomize'] = TORCH_STARTUP
        except EnvSpecError as e:
            print(f'[colab] env spec unavailable (rc={RC_ENV}):', e); return RC_ENV
        except RuntimeError as e:          # Drive/rclone failure -> staging error (triggers per-family backoff)
            print(f'[colab] Drive unavailable, staging failed (rc={RC_STAGE}):', e); return RC_STAGE
        except (ValueError, OSError) as e:
            print('[colab] invalid inputs, rejecting Colab run:', e); return 2
        with locked():
            s = sessions()
            if idx in s:
                s[idx].setdefault('drivers', {})[attempt] = os.getpid()
                s[idx].update(last_busy=now(), job=task)
                s[idx].setdefault('jobs', []).append(task)
                save_sessions(s)
                claim_write(s[idx], line=os.environ.get('XP_LINE') or h['line'] or 'xkernel', job=task, est_h=est_h * 2)
        try:
            t0 = now()
            mk = tmp / 'mkdir.py'
            mk.write_text(f"from pathlib import Path\nPath({d!r}).mkdir(parents=True,exist_ok=True)\n")
            for k in range(3):
                try:
                    be.execute(name, mk, timeout=60)
                    break
                except Exception as e:  # noqa: BLE001
                    if k == 2:
                        # Remote VM is dead: mark slot for cleanup and exit 75 so agent reports lost instead of job failure.
                        with locked():
                            s = sessions()
                            if idx in s and s[idx].get('session') == name:
                                s[idx]['stage'] = 'stop-failed'
                                save_sessions(s)
                        log_op(f'Colab slot {idx} session {name} failed initial exec ({type(e).__name__}: {e}); marking for reap and returning {task} as lost', idx)
                        print('[colab] remote session unavailable, requeuing job:', e)
                        return 75
                    time.sleep(15)
            try:
                (tmp / 'manifest.json').write_text(json.dumps(man))
                be.upload(name, tmp / 'manifest.json', d + '/manifest.json')
                if man['drive'] or (envspec and (envspec.get('cache') or envspec.get('folder'))):
                    tf = tmp / 'drive.token'
                    tf.touch(mode=0o600)
                    tf.write_text(access_token())
                    be.upload(name, tf, d + '/drive.token')       # Short-lived access token; deleted on VM after staging
                    tf.unlink()
                    print(f'[colab] staging {len(man["drive"])} Drive file(s) ({sum(x["bytes"] for x in man["drive"]) / 2**30:.2f} GiB) on VM with sha256 verification')
                with open(tar, 'rb') as f:
                    for i in range(man['parts']):
                        if stop['v']:
                            raise RuntimeError('stop signal received during upload (idle reap or cancel)')
                        part = tmp / 'part'
                        part.write_bytes(f.read(PART))
                        bps = float(policy().get('upload_mbps') or 0) * 2**20 or UP_BPS
                        with open(STATE / 'uplink.lock', 'a') as lk:
                            fcntl.flock(lk, fcntl.LOCK_EX)      # Serialize uploads across slots to avoid saturating hub uplink
                            for k in range(3):
                                t1 = time.time()
                                try:
                                    be.upload(name, part, f'{d}/in.part{i:03d}')
                                    time.sleep(max(0.0, part.stat().st_size / bps - (time.time() - t1)))
                                    break
                                except Exception:  # noqa: BLE001
                                    if k == 2 or stop['v']:
                                        raise
                                    time.sleep(10)
                print(f'[colab] {name} uploaded {len(man["files"])} file(s) ({tar.stat().st_size / 2**20:.1f} MiB) in {now() - t0:.0f}s')
                D = repr(d)
                sup = SUP.replace('__D__', D).replace('__ENVFN__', repr(ENVFN)).replace('__COLLECT__', repr(COLLECT))
                (tmp / 'runner.py').write_text(RUNNER.replace('__D__', D).replace('__SUP__', repr(sup)))
                be.execute(name, tmp / 'runner.py', timeout=600)
            except Exception as e:  # noqa: BLE001 — report upload/start error as RC_STAGE rather than generic exit 1
                print(f'[colab] upload/start failed ({type(e).__name__}: {str(e)[:200]}) after {now() - t0:.0f}s, rc={RC_STAGE}')
                return RC_STAGE
            runner_ts = now()
            t_upload = runner_ts - t0
            grace = max(STAGE_GRACE_S, sum(x['bytes'] for x in man['drive']) / STAGE_BPS) + (2400 if envspec else 0)
            mark_active(idx, name, stage_until=runner_ts + grace)
            # SUP's background thread touches /content/.keepalive and samples GPU every 8s locally.
            st, last = {}, now()
            while True:
                if stop['v']:
                    (tmp / 'kill.py').write_text(KILL.replace('__D__', D))
                    try:
                        be.execute(name, tmp / 'kill.py', timeout=60)
                    finally:
                        print('[colab] stop signal received; terminated remote job')
                    return 143
                time.sleep(poll_s)
                status_ok = _download_optional(be, name, d + '/status.json', tmp / 'status.json', timeout=60, label='status.json')
                if status_ok:
                    st = read_json(tmp / 'status.json', {}) or {}
                    last = now()
                    # Only active job execution, GPU load, or bounded staging counts as busy for idle reaping.
                    if (st.get('state') == 'running' or (st.get('util_pct') or 0) > 1
                            or (st.get('state') in ('staging', 'unpacking', 'env', 'env-upload') and now() - runner_ts < grace)):
                        mark_active(idx, name)
                if (status_ok and os.environ.get('JOB_PROGRESS')
                        and _download_optional(be, name, d + '/progress.json', tmp / 'progress.json', timeout=45, label='progress.json')):
                    shutil.copy(tmp / 'progress.json', os.environ['JOB_PROGRESS'])
                with locked():
                    s = sessions()
                    if idx in s:
                        s[idx]['last_busy'] = now()
                        hb_obj = dict(ts=st.get('ts') or now(), util_pct=st.get('util_pct'), memory_used_gib=st.get('memory_used_gib'),
                                      total_memory_gib=st.get('total_memory_gib'))
                        save_sessions(s)
                        write_gpu_status(s, hb_idx=idx, hb=hb_obj)
                        claim_write(s[idx], line=h['line'] or 'xkernel', job=task, est_h=est_h * 2, hb=hb_obj)
                if st.get('state') == 'done':
                    break
                if now() - last > 600:
                    if _download_optional(be, name, d + '/job.log', tmp / 'job.log', timeout=30, label='job.log'):
                        print('[colab] --- remote job log tail before status timeout ---')
                        print(''.join((tmp / 'job.log').read_text(errors='replace').splitlines(True)[-60:]))
                    print('[colab] no remote status for 10 min; exiting as lost'); return 75
                if now() - t0 > est_h * 2 * 3600 + 1800:
                    stop['v'] = True
                    print('[colab] exceeded 2x estimated runtime')
            if man['drive'] and _download_optional(be, name, d + '/staged.json', tmp / 'staged.json', timeout=60, retries=1, label='staged.json'):
                sj = read_json(tmp / 'staged.json', {}) or {}
                print(f'[colab] VM staged {sj.get("files")} Drive file(s) ({(sj.get("bytes") or 0) / 2**30:.2f} GiB) in {sj.get("seconds")}s, sha256 verified')
            remote_log_text = ''
            if _download_optional(be, name, d + '/job.log', tmp / 'job.log', timeout=90, retries=1, label='job.log'):
                remote_log_text = (tmp / 'job.log').read_text(errors='replace')
                print('[colab] --- remote job log tail ---')
                print(''.join(remote_log_text.splitlines(True)[-200:]))
            res, rc = st.get('result') or {}, st.get('rc', 1)
            tim = dict(task=task, attempt=attempt, session=name, gpu=SLOTS.get(idx, ('?',))[0], bundle_s=round(t_bundle, 1),
                       upload_s=round(t_upload, 1), bundle_mib=round(tar.stat().st_size / 2**20, 1))
            if man['drive'] and _download_optional(be, name, d + '/staged.json', tmp / 'staged2.json', timeout=60, label='staged.json'):
                sj = read_json(tmp / 'staged2.json', {}) or {}
                tim.update(drive_s=sj.get('seconds'), drive_gib=round((sj.get('bytes') or 0) / 2**30, 3))
            if envspec and _download_optional(be, name, d + '/env.json', tmp / 'env.json', timeout=60, retries=1, label='env.json'):
                ej = read_json(tmp / 'env.json', {}) or {}
                tim.update(env_how=ej.get('how'), env_s=ej.get('seconds'), env_probe=(ej.get('probe') or '')[:300])
                print(f"[colab] env {envspec['tag']}: {ej.get('how')}, {ej.get('seconds')}s; {(ej.get('probe') or '')[:200]}")
            if envspec and _download_optional(be, name, d + '/env_upload.json', tmp / 'env_upload.json', timeout=60, label='env_upload.json'):
                tim['env_upload'] = read_json(tmp / 'env_upload.json', {})
            if st.get('t0') and st.get('end'):
                tim['run_s'] = round(st['end'] - st['t0'], 1)
            if str(res.get('error') or '').startswith('drive staging'):
                print(f'[colab] VM Drive staging failed: {res["error"]}, rc={RC_STAGE}')
                return RC_STAGE
            if str(res.get('error') or '').startswith('env:'):
                if _download_optional(be, name, d + '/env.log', tmp / 'env.log', timeout=60, retries=1, label='env.log'):
                    print('[colab] --- env build log tail ---')
                    print(''.join((tmp / 'env.log').read_text(errors='replace').splitlines(True)[-60:]))
                print(f'[colab] VM env {tag} build/restore failed (no fallback to system python3): {res["error"][:300]}, rc={RC_ENV}')
                return RC_ENV
            if res.get('sha256'):
                tr = now()
                arc_name = str(res.get('archive') or 'result.tar')
                if arc_name not in ('result.tar', 'result.tar.gz'):
                    print(f'[colab] rejected unexpected archive name: {arc_name}'); return rc or 1
                dl_timeout = result_download_timeout(res.get('bytes') or 0)
                dl_err = ''
                try:
                    ok = be.download(name, d + '/' + arc_name, tmp / arc_name, timeout=dl_timeout)
                except TypeError:
                    ok = be.download(name, d + '/' + arc_name, tmp / arc_name)
                except Exception as exc:
                    ok = False
                    dl_err = f'{type(exc).__name__}: {exc}'[:200]
                    print(f'[colab] artifact download exception ({dl_err})')
                if not ok or sha256(tmp / arc_name) != res['sha256']:
                    if not remote_log_text and _download_optional(be, name, d + '/job.log', tmp / 'job.log', timeout=60, retries=1, label='job.log'):
                        remote_log_text = (tmp / 'job.log').read_text(errors='replace')
                        print('[colab] --- remote job log tail on artifact fetch failure ---')
                        print(''.join(remote_log_text.splitlines(True)[-60:]))
                    print('[colab] failed to fetch outputs or sha256 mismatch')
                    return _classify_artifact_fetch_rc(rc, dl_err)
                inputs = {f['path'] for f in man['files']}
                with tarfile.open(tmp / arc_name, 'r:*') as t:
                    members, mine = returned_files(t.getmembers(), outputs, inputs, work)
                    if mine:
                        print(f"[colab] kept your own {', '.join(mine)}: the job wrote files with these names, which look like credentials or private data")
                    t.extractall(work, members=members, filter='data')
                    _refresh_extracted_mtimes(work, members, floor_ts=t0)
                roots = [r for r in (res.get('collected') or outputs) if safe_rel(r, chosen=True)]
                write_json(STATE / 'outputs' / f'{task}.json', dict(task=task, attempt=attempt, outputs=roots, files=len(members),
                                                                   bytes=res['bytes'], auto=not outputs, ts=now()))
                tim.update(return_s=round(now() - tr, 1), result_mib=round(res['bytes'] / 2**20, 2), outputs=roots[:20])
                print(f'[colab] fetched {len(members)} output item(s) ({res["bytes"] / 2**20:.1f} MiB, sha256 verified'
                      f'{", auto-collected" if not outputs else ""}) -> {", ".join(roots[:5])} in {now() - t0:.0f}s')
            else:
                print('[colab] outputs not retrieved:', res.get('error'))
                rc = rc or 1
            tim['rc'] = rc
            first_err, last_err = extract_first_error_summary(remote_log_text) if rc != 0 else ('', '')
            if first_err:
                tim['first_error'] = first_err[:260]
                if last_err and last_err != first_err:
                    tim['last_error'] = last_err[:260]
            print('[colab] timing ' + json.dumps(tim, ensure_ascii=False))
            with open(STATE / 'timings.jsonl', 'a') as f:
                f.write(json.dumps(dict(tim, ts=now()), ensure_ascii=False) + '\n')
            if rc != 0 and first_err:
                summary = first_err if (not last_err or last_err == first_err) else f'{first_err} | secondary: {last_err}'
                print(f'[colab] failure summary rc={rc}: {summary[:260]}')
            return rc
        finally:
            with locked():
                s = sessions()
                if idx in s:
                    alive = drivers_alive(s[idx])
                    alive.pop(attempt, None)
                    s[idx]['drivers'] = alive
                    s[idx].update(last_busy=now(), job=next(iter(alive), None))
                    save_sessions(s)
                    if not alive:
                        claim_write(s[idx])


def status():
    s = sessions()
    print(json.dumps(dict(sessions={k: {x: v.get(x) for x in ('session', 'gpu', 'stage', 'started', 'job')} for k, v in s.items()},
                          gate={k: gate(k, s={x: y for x, y in s.items() if x != k}) for k in SLOTS},
                          floor=policy().get('cu_floor', 100)), ensure_ascii=False, indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest='op', required=True)
    for op in ('acquire', 'release'):
        sp.add_parser(op).add_argument('index')
    sp.add_parser('run').add_argument('script')
    sp.add_parser('reap')
    sp.add_parser('prewarm').add_argument('script')
    sp.add_parser('status')
    a = ap.parse_args(argv)
    if a.op == 'acquire':
        return acquire(a.index)
    if a.op == 'release':
        return release(a.index)
    if a.op == 'run':
        return run(a.script)
    if a.op == 'reap':
        return reap()
    if a.op == 'prewarm':
        return prewarm_cmd(a.script)
    return status()


if __name__ == '__main__':
    sys.exit(main())
