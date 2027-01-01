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
from .colab_bundle import PART, _refresh_extracted_mtimes, build_bundle, code_snapshot, collect_inputs, returned_files, safe_rel, sha256
from .colab_drive import EnvSpecError, access_token, drive_inputs, env_spec, prewarm_files
from .colab_sessions import (
    SLOTS,
    STATE,
    Backend,
    acquire,
    claim_write,
    cli_lock,
    drivers_alive,
    gate,
    locked,
    log_op,
    mark_active,
    now,
    policy,
    read_json,
    reap,
    release,
    save_sessions,
    sessions,
    write_gpu_status,
    write_json,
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


class Ended(Exception):
    """The run is over early, with this exit code. What happened has been printed."""

    def __init__(self, rc):
        super().__init__(rc)
        self.rc = rc


class OneCallAtATime:
    """A backend whose `execute` waits for its turn, because all jobs on a machine share one Jupyter kernel. Files are copied at the same time."""

    def __init__(self, backend, idx):
        self.backend, self.idx = backend, idx

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def execute(self, *args, **kw):
        with cli_lock(self.idx):
            return self.backend.execute(*args, **kw)


class Job:
    """One job on a Colab machine. `run` takes the steps in this order: pack, attach, send, follow, finish, detach."""

    def __init__(self, script, be=None):
        self.script, self.text = script, Path(script).read_text()
        h = schema.header(self.text)
        self.idx = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        self.attempt = re.sub(r'[^A-Za-z0-9_.~-]', '_', os.environ.get('XK_ATTEMPT') or os.environ.get('XP_ATTEMPT_ID') or str(int(now())))
        self.task = os.environ.get('XK_TASK', self.attempt)
        self.work = os.environ.get('XP_WORK') or os.getcwd()
        needs = json.loads(os.environ.get('XK_NEEDS_FILES') or 'null') or h['needs_files']
        # The scripts in `colab.helpers` of cluster.json go along with every job
        self.needs = list(needs) + [x for x in COLAB_HELPERS if x not in needs and (Path(self.work) / x).is_file()]
        self.outputs = h['outputs']            # without them, all files that the job has written come back
        if not all(safe_rel(o, chosen=True) for o in self.outputs):
            print('[colab] rejected: invalid # outputs= path (must be workspace-relative)')
            raise Ended(2)
        code = re.search(r'^\s*#\s*xk_code=(\S+)', self.text, re.M)
        sha = re.search(r'^\s*#\s*xk_code_sha=([0-9a-f]{64})\s*$', self.text, re.M)
        self.code_roots = [c.strip('/') for c in (code[1].split(',') if code else []) if c.strip('/')]
        self.code_sha = sha[1] if sha else ''
        self.env_tag = (h.get('env') or '').strip()
        self.line = h['line']
        self.est_h = max(0.25, float(os.environ.get('XK_EST_S') or h['est_s'] or h['est_h'] * 3600 or 3600) / 3600)
        with locked():
            ent = sessions().get(self.idx)
        if not ent or ent.get('stage') != 'up':
            print(f'[colab] slot {self.idx} has no active session')
            raise Ended(75)
        self.be = OneCallAtATime(be or Backend(), self.idx)
        self.name, self.dir = ent['session'], f'{REMOTE}/{self.attempt}'
        self.env = job_environment(SLOTS[self.idx][1])
        self.stopped = False
        signal.signal(signal.SIGTERM, self._stop)

    def _stop(self, *_):
        self.stopped = True

    # ------------------------------------------------------------ Before the job
    def pack(self, tmp):
        """Collect code and inputs. Small files go into one archive, large ones over Google Drive."""
        self.tmp, t0 = tmp, now()
        limits = policy()
        try:
            snap = code_snapshot(self.code_sha, tmp / 'code') if self.code_sha and self.code_roots else None
            if snap is not None:           # Use hub code snapshot (already filtered) plus remaining inputs from XP_WORK
                files = collect_inputs(self.work, [n for n in self.needs if n.strip('/') not in self.code_roots])
                have = {r for r, _ in files}
                files = [(r, p) for r, p in snap if r not in have] + files
            else:
                files = collect_inputs(self.work, self.needs)
            self.envspec, envfiles = env_spec(self.env_tag) if self.env_tag else (None, [])
            big = [(r, p) for r, p in files if p.stat().st_size >= COLAB_BIG]
            small = [x for x in files if x not in big]
            cap_mib = float(limits.get('max_upload_mib', COLAB_MAX_UPLOAD_MIB))
            up_mib = sum(p.stat().st_size for _, p in small) / 2**20
            if up_mib > cap_mib:
                print(f'[colab] code bundle {up_mib:.0f} MiB > limit {cap_mib:.0f} MiB (narrow # code= / # needs_files= '
                      f'and stage large files via Drive needs labels), rc={RC_STAGE}')
                raise Ended(RC_STAGE)
            self.tar, self.man = build_bundle(self.work, self.script, self.needs, self.outputs, self.env, tmp,
                                              int(float(limits.get('max_stage_gib', 5)) * 2**30), files=small + envfiles)
            self.bundle_s = now() - t0
            drive = prewarm_files(big, budget=PREWARM_IN_SESSION_MAX) + drive_inputs(self.text)
            cap = float(limits.get('max_drive_gib', 100)) * 2**30
            if sum(x['bytes'] for x in drive) > cap:
                raise ValueError(f'Drive inputs exceed {cap / 2**30:.0f} GiB limit')
            # sitecustomize: the same limits for GPU memory and threads as on other nodes
            self.man.update(envspec=self.envspec, drive=drive, stage=json.loads(os.environ.get('XK_STAGE_PATHS') or '{}'), sitecustomize=TORCH_STARTUP)
        except EnvSpecError as e:
            print(f'[colab] env spec unavailable (rc={RC_ENV}):', e)
            raise Ended(RC_ENV) from e
        except RuntimeError as e:          # Drive/rclone failure -> staging error (triggers per-family backoff)
            print(f'[colab] Drive unavailable, staging failed (rc={RC_STAGE}):', e)
            raise Ended(RC_STAGE) from e
        except (ValueError, OSError) as e:
            print('[colab] invalid inputs, rejecting Colab run:', e)
            raise Ended(2) from e

    def attach(self):
        """Tell `reap` that this process uses the machine."""
        with locked():
            s = sessions()
            if self.idx in s:
                ent = s[self.idx]
                ent.setdefault('drivers', {})[self.attempt] = os.getpid()
                ent.update(last_busy=now(), job=self.task)
                ent.setdefault('jobs', []).append(self.task)
                save_sessions(s)
                claim_write(ent, line=os.environ.get('XP_LINE') or self.line or 'xkernel', job=self.task, est_h=self.est_h * 2)

    def detach(self):
        with locked():
            s = sessions()
            if self.idx in s:
                ent = s[self.idx]
                alive = drivers_alive(ent)
                alive.pop(self.attempt, None)
                ent.update(drivers=alive, last_busy=now(), job=next(iter(alive), None))
                save_sessions(s)
                if not alive:
                    claim_write(ent)

    def send(self):
        """Copy everything to the machine and start the job there."""
        self.t0 = now()
        self._reach()
        try:
            self._upload()
            sup = SUP.replace('__D__', repr(self.dir)).replace('__ENVFN__', repr(ENVFN)).replace('__COLLECT__', repr(COLLECT))
            self._execute('runner.py', RUNNER.replace('__D__', repr(self.dir)).replace('__SUP__', repr(sup)), timeout=600)
        except Exception as e:  # noqa: BLE001 — report upload/start error as RC_STAGE rather than generic exit 1
            print(f'[colab] upload/start failed ({type(e).__name__}: {str(e)[:200]}) after {now() - self.t0:.0f}s, rc={RC_STAGE}')
            raise Ended(RC_STAGE) from e
        self.started = now()

    def _execute(self, file, text, timeout=60):
        (self.tmp / file).write_text(text)
        self.be.execute(self.name, self.tmp / file, timeout=timeout)

    def _reach(self):
        for left in (2, 1, 0):
            try:
                return self._execute('mkdir.py', f"from pathlib import Path\nPath({self.dir!r}).mkdir(parents=True,exist_ok=True)\n")
            except Exception as e:  # noqa: BLE001
                if left:
                    time.sleep(15)
                    continue
                # Remote VM is dead: mark slot for cleanup and exit 75 so agent reports lost instead of job failure.
                with locked():
                    s = sessions()
                    if self.idx in s and s[self.idx].get('session') == self.name:
                        s[self.idx]['stage'] = 'stop-failed'
                        save_sessions(s)
                log_op(f'Colab slot {self.idx} session {self.name} failed initial exec ({type(e).__name__}: {e}); '
                       f'marking for reap and returning {self.task} as lost', self.idx)
                print('[colab] remote session unavailable, requeuing job:', e)
                raise Ended(75) from e

    def _upload(self):
        man, tmp = self.man, self.tmp
        (tmp / 'manifest.json').write_text(json.dumps(man))
        self.be.upload(self.name, tmp / 'manifest.json', self.dir + '/manifest.json')
        if man['drive'] or (self.envspec and (self.envspec.get('cache') or self.envspec.get('folder'))):
            tf = tmp / 'drive.token'
            tf.touch(mode=0o600)
            tf.write_text(access_token())
            self.be.upload(self.name, tf, self.dir + '/drive.token')       # Short-lived access token; deleted on VM after staging
            tf.unlink()
            print(f'[colab] staging {len(man["drive"])} Drive file(s) ({sum(x["bytes"] for x in man["drive"]) / 2**30:.2f} GiB) on VM with sha256 verification')
        with open(self.tar, 'rb') as f:
            for i in range(man['parts']):
                if self.stopped:
                    raise RuntimeError('stop signal received during upload (idle reap or cancel)')
                part = tmp / 'part'
                part.write_bytes(f.read(PART))
                self._upload_part(part, f'{self.dir}/in.part{i:03d}')
        print(f'[colab] {self.name} uploaded {len(man["files"])} file(s) ({self.tar.stat().st_size / 2**20:.1f} MiB) in {now() - self.t0:.0f}s')

    def _upload_part(self, part, dst):
        bps = float(policy().get('upload_mbps') or 0) * 2**20 or UP_BPS
        with open(STATE / 'uplink.lock', 'a') as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)      # Serialize uploads across slots to avoid saturating hub uplink
            for left in (2, 1, 0):
                t = time.time()
                try:
                    self.be.upload(self.name, part, dst)
                    return time.sleep(max(0.0, part.stat().st_size / bps - (time.time() - t)))
                except Exception:  # noqa: BLE001
                    if not left or self.stopped:
                        raise
                    time.sleep(10)

    # ------------------------------------------------------------ While it runs
    def follow(self, poll_s):
        """Wait for the end of the job. Returns its last status."""
        grace = max(STAGE_GRACE_S, sum(x['bytes'] for x in self.man['drive']) / STAGE_BPS) + (2400 if self.envspec else 0)
        mark_active(self.idx, self.name, stage_until=self.started + grace)
        # SUP's background thread touches /content/.keepalive and samples GPU every 8s locally.
        st, last = {}, now()
        while True:
            if self.stopped:
                try:
                    self._execute('kill.py', KILL.replace('__D__', repr(self.dir)))
                finally:
                    print('[colab] stop signal received; terminated remote job')
                raise Ended(143)
            time.sleep(poll_s)
            if got := self._get('status.json'):
                st, last = read_json(got, {}) or {}, now()
                # Only active job execution, GPU load, or bounded staging counts as busy for idle reaping.
                if (st.get('state') == 'running' or (st.get('util_pct') or 0) > 1
                        or (st.get('state') in ('staging', 'unpacking', 'env', 'env-upload') and now() - self.started < grace)):
                    mark_active(self.idx, self.name)
                if os.environ.get('JOB_PROGRESS') and (progress := self._get('progress.json', timeout=45)):
                    shutil.copy(progress, os.environ['JOB_PROGRESS'])
            self._heartbeat(st)
            if st.get('state') == 'done':
                return st
            if now() - last > 600:
                self._show_log('job.log', 'remote job log tail before status timeout', 60, timeout=30)
                print('[colab] no remote status for 10 min; exiting as lost')
                raise Ended(75)
            if now() - self.t0 > self.est_h * 2 * 3600 + 1800:
                self.stopped = True
                print('[colab] exceeded 2x estimated runtime')

    def _heartbeat(self, st):
        """Pass the load of the GPU on to the agent and the dashboard."""
        with locked():
            s = sessions()
            if self.idx in s:
                s[self.idx]['last_busy'] = now()
                hb = dict(ts=st.get('ts') or now(), **{k: st.get(k) for k in ('util_pct', 'memory_used_gib', 'total_memory_gib')})
                save_sessions(s)
                write_gpu_status(s, hb_idx=self.idx, hb=hb)
                claim_write(s[self.idx], line=self.line or 'xkernel', job=self.task, est_h=self.est_h * 2, hb=hb)

    def _get(self, file, timeout=60, retries=None):
        """Fetch a file of the job. Returns its path here, or None if there is none or the machine does not answer in time."""
        there = f'{self.dir}/{file}'
        return self.tmp / file if _download_optional(self.be, self.name, there, self.tmp / file, timeout=timeout, retries=retries, label=file) else None

    def _show_log(self, file, title, lines, timeout=60, retries=None):
        """Print the end of a log. Returns all of it."""
        if not (got := self._get(file, timeout, retries)):
            return ''
        text = got.read_text(errors='replace')
        print(f'[colab] --- {title} ---')
        print(''.join(text.splitlines(True)[-lines:]))
        return text

    # ------------------------------------------------------------ After the job
    def finish(self, st):
        """Bring back the results, and say how long everything took and why the job failed. Returns its exit code."""
        staged = self._get('staged.json', retries=1) if self.man['drive'] else None
        staged = (read_json(staged, {}) or {}) if staged else {}
        if staged:
            print(f'[colab] VM staged {staged.get("files")} Drive file(s) ({(staged.get("bytes") or 0) / 2**30:.2f} GiB) in {staged.get("seconds")}s, sha256 verified')
        log = self._show_log('job.log', 'remote job log tail', 200, timeout=90, retries=1)
        res, rc = st.get('result') or {}, st.get('rc', 1)
        tim = dict(task=self.task, attempt=self.attempt, session=self.name, gpu=SLOTS.get(self.idx, ('?',))[0], bundle_s=round(self.bundle_s, 1),
                   upload_s=round(self.started - self.t0, 1), bundle_mib=round(self.tar.stat().st_size / 2**20, 1))
        if staged:
            tim.update(drive_s=staged.get('seconds'), drive_gib=round((staged.get('bytes') or 0) / 2**30, 3))
        if self.envspec:
            self._environment_times(tim)
        if st.get('t0') and st.get('end'):
            tim['run_s'] = round(st['end'] - st['t0'], 1)
        error = str(res.get('error') or '')
        if error.startswith('drive staging'):
            print(f'[colab] VM Drive staging failed: {error}, rc={RC_STAGE}')
            return RC_STAGE
        if error.startswith('env:'):
            self._show_log('env.log', 'env build log tail', 60, retries=1)
            print(f'[colab] VM env {self.env_tag} build/restore failed (no fallback to system python3): {error[:300]}, rc={RC_ENV}')
            return RC_ENV
        if res.get('sha256'):
            log = self._fetch_results(res, rc, log, tim)
        else:
            print('[colab] outputs not retrieved:', res.get('error'))
            rc = rc or 1
        tim['rc'] = rc
        first, last = extract_first_error_summary(log) if rc else ('', '')
        if first:
            tim['first_error'] = first[:260]
            if last and last != first:
                tim['last_error'] = last[:260]
        print('[colab] timing ' + json.dumps(tim, ensure_ascii=False))
        with open(STATE / 'timings.jsonl', 'a') as f:
            f.write(json.dumps(dict(tim, ts=now()), ensure_ascii=False) + '\n')
        if first:
            summary = first if not last or last == first else f'{first} | secondary: {last}'
            print(f'[colab] failure summary rc={rc}: {summary[:260]}')
        return rc

    def _environment_times(self, tim):
        if got := self._get('env.json', retries=1):
            e = read_json(got, {}) or {}
            tim.update(env_how=e.get('how'), env_s=e.get('seconds'), env_probe=(e.get('probe') or '')[:300])
            print(f"[colab] env {self.env_tag}: {e.get('how')}, {e.get('seconds')}s; {(e.get('probe') or '')[:200]}")
        if got := self._get('env_upload.json'):
            tim['env_upload'] = read_json(got, {})

    def _fetch_results(self, res, rc, log, tim):
        """Unpack the archive that the machine has made. Returns the log of the job."""
        t0, archive = now(), str(res.get('archive') or 'result.tar')
        if archive not in ('result.tar', 'result.tar.gz'):
            print(f'[colab] rejected unexpected archive name: {archive}')
            raise Ended(rc or 1)
        here, err = self.tmp / archive, ''
        try:
            try:
                ok = self.be.download(self.name, f'{self.dir}/{archive}', here, timeout=result_download_timeout(res.get('bytes') or 0))
            except TypeError:                  # a bridge that takes no timeout
                ok = self.be.download(self.name, f'{self.dir}/{archive}', here)
        except Exception as e:  # noqa: BLE001
            ok, err = False, f'{type(e).__name__}: {e}'[:200]
            print(f'[colab] artifact download exception ({err})')
        if not ok or sha256(here) != res['sha256']:
            log = log or self._show_log('job.log', 'remote job log tail on artifact fetch failure', 60, retries=1)
            print('[colab] failed to fetch outputs or sha256 mismatch')
            raise Ended(_classify_artifact_fetch_rc(rc, err))
        with tarfile.open(here, 'r:*') as t:
            members, mine = returned_files(t.getmembers(), self.outputs, {f['path'] for f in self.man['files']}, self.work)
            if mine:
                print(f"[colab] kept your own {', '.join(mine)}: the job wrote files with these names, which look like credentials or private data")
            t.extractall(self.work, members=members, filter='data')
            _refresh_extracted_mtimes(self.work, members, floor_ts=self.t0)
        roots = [r for r in (res.get('collected') or self.outputs) if safe_rel(r, chosen=True)]
        write_json(STATE / 'outputs' / f'{self.task}.json', dict(task=self.task, attempt=self.attempt, outputs=roots, files=len(members),
                                                                bytes=res['bytes'], auto=not self.outputs, ts=now()))
        tim.update(return_s=round(now() - t0, 1), result_mib=round(res['bytes'] / 2**20, 2), outputs=roots[:20])
        print(f'[colab] fetched {len(members)} output item(s) ({res["bytes"] / 2**20:.1f} MiB, sha256 verified'
              f'{", auto-collected" if not self.outputs else ""}) -> {", ".join(roots[:5])} in {now() - self.t0:.0f}s')
        return log


def run(script, be=None, poll_s=15):
    """Run a job on the machine that CUDA_VISIBLE_DEVICES names. The agent uses this in place of `bash SCRIPT`. Returns the exit code of the job."""
    try:
        job = Job(script, be)
        with tempfile.TemporaryDirectory(prefix='xkcolab-') as tmp:
            job.pack(Path(tmp))
            job.attach()
            try:
                job.send()
                return job.finish(job.follow(poll_s))
            finally:
                job.detach()
    except Ended as e:
        return e.rc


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
