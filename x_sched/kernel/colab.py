#!/usr/bin/env python3
"""Run jobs on machines of Google Colab. The agent of the node `colab` calls it on the machine of the Hub.

    python3 -m x_sched.kernel.colab acquire IDX    start a machine, if the budget allows it (colab_sessions.py)
    python3 -m x_sched.kernel.colab release IDX    stop it, and note what it has cost
    python3 -m x_sched.kernel.colab run SCRIPT     run a job there: send code and inputs, follow it, and bring back its results
    python3 -m x_sched.kernel.colab reap           stop machines that nobody uses or knows about. For cron, every 5 minutes
    python3 -m x_sched.kernel.colab prewarm SCRIPT upload the large inputs of a job before a machine is started
    python3 -m x_sched.kernel.colab status         which machines are up, and whether the budget allows more

Credentials stay on this machine. Which jobs may go to Colab is decided in `x_sched/providers/colab.py`.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from ..cluster import cluster_json
from ..providers.colab import COLAB_BIG, COLAB_HELPERS, COLAB_MAX_UPLOAD_MIB, RC_ENV, RC_STAGE
from . import schema
from .agent import TORCH_STARTUP
from .colab_bundle import _refresh_extracted_mtimes, build_bundle, code_snapshot, collect_inputs, PART, returned_files, safe_rel, sha256
from .colab_drive import access_token, drive_inputs, env_spec, EnvSpecError, prewarm_files
from .colab_sessions import (
    acquire, Backend, claim_write, cli_lock, drivers_alive, gate, locked, log_op, mark_active, now, policy, read_json,
    reap, release, save_sessions, sessions, SLOTS, STATE, write_gpu_status, write_json,
)
from .colab_vm import COLLECT, ENVFN, KILL, REMOTE, RUNNER, SUP

UP_BPS = 0.2 * 2**20                    # Default uplink rate limit (overridable via policy colab.upload_mbps)
STAGE_GRACE_S = 1200                    # Minimum 20 min grace window while VM stages inputs from Drive
STAGE_BPS = 20 * 2**20                  # Additional staging grace scaled by Drive input bytes / 20 MiB/s
PREWARM_IN_SESSION_MAX = 512 * 1024**2  # Max bytes to prewarm during an active session; run `colab prewarm` for larger sets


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


def prewarm_cmd(script):
    """Prewarm large inputs for a job script to Drive before acquiring a Colab session."""
    text = Path(script).read_text()
    work = os.environ.get('XP_WORK') or os.path.expanduser(cluster_json.hub_work_default())
    files = [(r, p) for r, p in collect_inputs(work, schema.header(text)['needs_files']) if p.stat().st_size >= COLAB_BIG]
    items = prewarm_files(files)
    di = drive_inputs(text)
    print(json.dumps(dict(prewarmed=len(items), mib=round(sum(x['bytes'] for x in items) / 2**20, 1),
                          drive_inputs=len(di), drive_inputs_gib=round(sum(x['bytes'] for x in di) / 2**30, 2)), ensure_ascii=False))
    return 0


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


def result_download_timeout(size_bytes: int | float = 0) -> int:
    """Compute generous download timeout (>=600s) for Colab result archives."""
    mib = max(0.0, float(size_bytes or 0.0)) / (2 ** 20)
    return max(600, min(1800, int(180 + mib * 4.0)))


def job_environment(gpu_gib):
    """The variables of a job on a GPU with `gpu_gib`: its limits, and what its user passed on with --env."""
    env = {k: os.environ[k] for k in ('XP_GPU_GIB', 'XP_ALLOC_GIB', 'XP_CPU', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS', 'XK_TASK', 'XK_ATTEMPT',
                                       'XP_JOB', 'XP_JOB_BASE', 'XP_MACHINE') if k in os.environ}
    env.update(json.loads(os.environ.get('XK_JOB_ENV') or '{}'))
    return {**env, 'XP_GPU_FRACTION': f"{min(0.95, float(os.environ.get('XP_GPU_GIB') or 0) / gpu_gib):.4f}"}


def run(script, be=None, poll_s=15):
    """Invoked by the agent as an exec wrapper; returns the job exit code while streaming stdout to the job log."""
    idx = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    attempt = re.sub(r'[^A-Za-z0-9_.~-]', '_', os.environ.get('XK_ATTEMPT') or os.environ.get('XP_ATTEMPT_ID') or str(int(now())))
    task = os.environ.get('XK_TASK', attempt)
    work = os.environ.get('XP_WORK') or os.getcwd()
    text = Path(script).read_text()
    h = schema.header(text)
    needs = json.loads(os.environ.get('XK_NEEDS_FILES') or 'null') or h['needs_files']
    # The scripts in `colab.helpers` of cluster.json go along with every job
    needs = list(needs) + [x for x in COLAB_HELPERS if x not in needs and (Path(work) / x).is_file()]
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
            big = [(r, p) for r, p in files if p.stat().st_size >= COLAB_BIG]
            small = [x for x in files if x not in big]
            cap_mib = float(policy().get('max_upload_mib', COLAB_MAX_UPLOAD_MIB))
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
            man['sitecustomize'] = TORCH_STARTUP      # the same limits for GPU memory and threads as on other nodes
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
