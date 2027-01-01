"""Start jobs and the workers of arrays, wait for their end, and clean up after them."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
import uuid

from .files import tree_sha256
from .gpus import _job_gpu_list
from .processes import _proc_attempt_env, _proc_stat_fields, _proc_uid, attempt_procs, collect_job_descendants, group_alive, job_group, kill_strays


def _preflight_vram_fits(dispatch_vram_gib, declared_vram_gib, slot_free_gib, safety_margin_gib=1.0):
    """Canonical Hub/Agent preflight VRAM check (pure stdlib mirror of vram_truth.preflight_vram_fits)."""
    disp = float(dispatch_vram_gib) if dispatch_vram_gib is not None else 0.0
    decl = float(declared_vram_gib) if declared_vram_gib is not None else 0.0
    check_gib = round(disp if disp > 0.0 else max(0.0, decl), 3)
    if check_gib <= 0.0:
        return True, 0.0, 'cpu_or_zero_vram'
    if slot_free_gib is None:
        return True, check_gib, 'slot_free_unknown'
    free = float(slot_free_gib)
    if check_gib > free + 1e-6:
        return False, check_gib, f'insufficient_vram: need={check_gib:g}G > free={free:g}G'
    margin = max(0.0, float(safety_margin_gib))
    if check_gib > free - margin + 1e-6:
        return True, check_gib, f'ok_tight_margin: need={check_gib:g}G <= free={free:g}G (margin={margin:g}G)'
    return True, check_gib, f'ok: need={check_gib:g}G <= free={free:g}G'


WRAP = '{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null; bash "$0"; echo $? > "$1"'
WRAP_ARRAY = '{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null; exec bash "$0"'


class RunnerMixin:
    def stage(self, c):
        """Stage an artifact onto this host via rate-limited rsync (host:path) or local copy, verifying tree sha256 if provided."""
        aid = c['artifact']
        dst = os.path.join(os.path.expandvars(self.job_environment({'name': 'stage', 'cpu': 1, 'gpu_gib': 0}).get('XP_DATA') or self.path('data')), aid)
        src, err = c['src'], ''
        try:
            if ':' in src.split('/')[0]:
                r = subprocess.run(['rsync', '-a', f'--bwlimit={c.get("bwlimit_kbps", 8000)}', src.rstrip('/') + ('/' if not src.endswith(('.gz', '.tar')) else ''), dst],
                                   capture_output=True, text=True)
                err = r.stderr[-300:] if r.returncode else ''
            elif os.path.isdir(src):
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
            if not err and c.get('sha256') and tree_sha256(dst) != c['sha256']:
                err = 'sha256 mismatch after transfer'
        except OSError as e:
            err = repr(e)[:300]
        with self.lock:
            self.stages[aid] = 'failed' if err else 'ok'
        self.emit('staged', artifact=aid, ok=not err, path=dst, error=err)

    def _checkpoint_identity(self, job):
        """Check a task-private regular file without reading GBs under the agent lock."""
        import stat
        rel, = job['checkpoint_files']
        root = os.path.realpath(job.get('cwd') or self.work)
        path = os.path.join(root, rel)
        if (not rel or rel.startswith(('~', '/')) or '\\' in rel or '..' in rel.split('/')
                or os.path.realpath(path) != path or os.path.commonpath((root, path)) != root):
            raise ValueError('unsafe checkpoint path')
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return path, None
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not os.access(path, os.R_OK):
            raise ValueError('checkpoint must be a readable private regular file')
        return path, [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    def request_yield(self, c):
        """Publish a single cooperative request. Never signal a PID or arm term_at."""
        j = self.jobs.get(c['attempt'])
        if (not j or not j.get('yield_id') or j['yield_id'] != c.get('token')
                or 'yield_before' in j or j.get('term_at') or j.get('draining')):
            return
        gpu = str(j['gpu'])
        s = (self.gs or {}).get(gpu) or {}
        if not ((s.get('ext') or 0) > 0 and s['used'] > self.gpus[gpu]['total_gib'] * c['fraction']):
            self.emit('yield_declined', attempt=j['attempt'], token=j['yield_id'], reason='GPU pressure cleared')
            return
        try:
            _, before = self._checkpoint_identity(j)
            j['yield_before'] = before
            # Persist the baseline before exposing the marker to a fast writer.
            if not self.save_job(j) or not self._persist_json(j['yield_file'], dict(attempt=j['attempt']), 'yield'):
                raise OSError('cannot persist yield request')
        except (OSError, ValueError) as exc:
            j.pop('yield_before', None)
            token = j.pop('yield_id')  # Do not retry a bad path or a failed request write in a loop.
            self.save_job(j)
            self.emit('yield_declined', attempt=j['attempt'], token=token, reason=str(exc))

    def _yield_proof(self, j):
        """Only a new, nonempty atomic replacement after the request can resume."""
        try:
            _, stamp = self._checkpoint_identity(j)
            before = j['yield_before']
            if (stamp and stamp[2] > 0 and (not before or stamp[:2] != before[:2])
                    and stamp[3] >= os.stat(j['yield_file']).st_mtime_ns):
                return dict(host=self.host, attempt=j['attempt'], token=j['yield_id'],
                            path=j['checkpoint_files'][0], stamp=stamp)
        except (OSError, ValueError):
            pass
        return None

    def _preflight_vram_check(self, c):
        """Validate dispatch VRAM against live slot free memory using standalone _preflight_vram_fits."""
        if self.cfg.get('exec_wrapper') or self.cfg.get('vram_preflight') is False:
            return True, float(c.get('gpu_gib') or 0.0), 'preflight_skipped'
        gids = _job_gpu_list(c)
        disp_gib = float(c.get('gpu_gib') or 0.0)
        decl_gib = float(c.get('declared_gpu_gib', disp_gib) or 0.0)
        if not gids or (disp_gib <= 0.0 and decl_gib <= 0.0):
            return True, 0.0, 'cpu_or_zero_vram'
        gpus_map = getattr(self, 'gpus', None) or {}
        gs_map = getattr(self, 'gs', None) or {}
        frees = []
        for gid in gids:
            g = gpus_map.get(gid)
            s = gs_map.get(gid)
            if not isinstance(g, dict) or not isinstance(s, dict):
                continue
            total = float(g.get('total_gib') or 0.0)
            if total <= 0.0 or s.get('used') is None:
                continue
            lim = float(g.get('limit_gib') or 0.0)
            cap = min(total, lim) if lim > 0.0 else total
            frees.append(max(0.0, cap - float(s.get('used') or 0.0)))
        slot_free = min(frees) if frees else None
        raw_margin = self._pol('gpu_margin_gib', None) if hasattr(self, '_pol') else (self.cfg or {}).get('gpu_margin_gib')
        margin = 1.0 if raw_margin is None else max(0.0, float(raw_margin))
        return _preflight_vram_fits(disp_gib, decl_gib, slot_free, safety_margin_gib=margin)

    def launch(self, c):
        """Start a job. If that fails, tell the Hub, which would otherwise count the job as running forever."""
        aid, cwd = c['attempt'], c.get('_dir') or self.work
        try:
            self._launch(c)
        except Exception as e:  # noqa: BLE001 - for example the directory was moved, or its disk is gone
            if (self.jobs.get(aid) or {}).get('pid'):
                raise
            self.jobs.pop(aid, None)
            why = f'cannot start the job: {type(e).__name__}: {str(e)[:160]}' if os.path.isdir(cwd) else f'workdir missing on host: {cwd}'
            self.emit('exit', attempt=aid, rc=None, reason='lost: ' + why)

    def _launch(self, c):
        aid, now = c['attempt'], time.time()
        fits, _, vram_why = self._preflight_vram_check(c)
        if not fits:
            if c.get('id'):
                self.acks.add(c['id'])
            self.emit('exit', attempt=aid, rc=None, reason=f'lost: vram preflight rejected ({vram_why})')
            return
        env, cwd = self.job_environment(c), c.get('_dir') or self.work
        self._use_submitted_env(env, c)
        script_text = c['script']
        aliases = c.get('path_aliases') or {}
        if aliases and env.get('XK_STAGE_PATHS') and not self.cfg.get('exec_wrapper'):
            try:
                sp_map = json.loads(env['XK_STAGE_PATHS'])
            except ValueError:
                sp_map = {}
            for phys, art_id in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
                dst = sp_map.get(art_id)
                if phys and dst and dst != phys and not os.path.exists(phys) and phys in script_text:
                    script_text = re.sub(
                        r'(?<![A-Za-z0-9_.\-/])' + re.escape(phys) + r'(?=$|[\s"\'/,:;)\]}])',
                        lambda _, d=dst: d,
                        script_text,
                    )
        sp = self.path('scripts', aid + '.sh')
        with open(sp, 'w') as f:
            f.write(script_text)
        if self.cfg.get('exec_wrapper'):
            # Remote-exec host (e.g. Colab): run local wrapper that ships script/inputs and fetches outputs.
            if c.get('array'):
                self.emit('exit', attempt=aid, rc=2, reason='array tasks are not supported on remote-exec host')
                return
            env['XK_NEEDS_FILES'] = json.dumps(sorted(set(c.get('needs_files') or []) | set(c.get('code') or [])))
            env['XK_DRIVE_INPUTS'] = ','.join(c.get('drive_inputs') or [])
            env['XK_EST_S'] = str(c.get('est_s') or '')
            env['XK_JOB_ENV'] = json.dumps(c.get('env_vars') or {})
            shim = self.path('scripts', aid + '.wrap.sh')
            with open(shim, 'w') as f:
                f.write('exec ' + ' '.join(shlex.quote(str(x)) for x in self.cfg['exec_wrapper']) + ' ' + shlex.quote(sp) + '\n')
            sp = shim
        j_gids = _job_gpu_list(c)
        j = dict(attempt=aid, task=c['task'], name=c['name'], t0=now, gpu=c.get('gpu'), gpus=j_gids, gpu_gib=c.get('gpu_gib', 0), cpu=c.get('cpu', 1),
                 line=c.get('line', ''), array=c.get('array', False), proto=c.get('item_proto', 'env'), resumable=c.get('resumable'),
                 filler=c.get('filler'), checkpoint_files=c.get('checkpoint_files') or [], script=sp, rcpt={}, cwd=cwd, code=self._code_sig(c), _cmd=c,
                 cpu_granted=c.get('cpu_granted'), cpu_extra=max(0.0, float(c.get('cpu_granted') or 0) - float(c.get('cpu', 1) or 1)))
        resume = c.get('resume_checkpoint')
        if c.get('elastic_yield') or resume:
            try:
                if (not j['resumable'] or j['array'] or len(j_gids) != 1 or self.cfg.get('exec_wrapper')):
                    raise ValueError('requires a local resumable single-GPU job')
                path, stamp = self._checkpoint_identity(j)
                if resume and (resume.get('host') != self.host or resume.get('path') != j['checkpoint_files'][0]
                               or not stamp or stamp != resume.get('stamp')):
                    raise ValueError('checkpoint missing or changed')
            except (OSError, ValueError) as exc:
                self.emit('exit', attempt=aid, rc=1, reason=f'elastic checkpoint rejected: {exc}')
                return
            j['yield_id'] = uuid.uuid4().hex
            j['yield_file'] = self.path('running', j['yield_id'] + '.yield')
            env.update(XK_YIELD_FILE=j['yield_file'], XK_RESUME_FROM=path if resume else '')
        self.jobs[aid] = j
        try:
            with open(self.path('logs', c['name'] + '.log'), 'a') as log:
                if not j['array']:
                    j['log_at'] = log.seek(0, 2)         # what comes before is from earlier runs, or from an earlier job of this name
                    if j['log_at']:
                        log.write(f"[x-sched] {c['name']} starts again at {time.strftime('%Y-%m-%d %H:%M:%S')}. The lines above are from an earlier run.\n")
                log.writelines(f'[x-sched] {note}\n' for note in c.get('_notes') or ())
        except OSError:
            pass
        if j['array']:
            j['_drain'] = threading.Event()
            threading.Thread(target=self.worker, args=(j, env), daemon=True).start()
            while 'pid' not in j and not j.get('ended'):
                time.sleep(0.005)
        else:
            rcf = self.path('running', aid + '.rc')
            try:
                with open(self.path('logs', c['name'] + '.log'), 'ab') as log:
                    p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as e:
                now_e = time.time()
                prev = getattr(self, '_disk_write_err', None)
                since = float(prev.get('since') or now_e) if isinstance(prev, dict) else now_e
                self._disk_write_err = dict(since=round(since, 1), ts=round(now_e, 1), label='job_log', errno=getattr(e, 'errno', None), err=str(e)[:180])
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP, sp, rcf], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            self.procs[aid], j['pid'], j['rcf'] = p, p.pid, rcf
            self._record_job_start_ticks(j, p.pid)
            self.watch_exit(p)
        self.save_job(j)
        self.emit('started', attempt=aid, pid=j.get('pid'), ts=now, cwd=cwd, **({'notes': c['_notes']} if c.get('_notes') else {}))

    def watch_exit(self, p):
        """Wake monitor immediately when a job exits (reaping still happens in monitor).
        One lightweight blocking wait() thread per active job."""
        def w():
            try:
                p.wait()
            except Exception:  # noqa: BLE001 — fall back to periodic sample_s polling on wait failure
                pass
            self.wake.set()
        threading.Thread(target=w, daemon=True).start()

    # ------------------------------------------------------------ TaskArray worker: persistent item puller
    def lease(self, j):
        while not j.get('draining') and not j.get('term_at'):
            try:
                r = self.client.call('GET', f"/v1/items/{j['task']}?worker={j['attempt']}", timeout=15)
                return r.get('item')
            except Exception:  # noqa: BLE001 — do not lease new items while disconnected; wait to reconnect
                time.sleep(1.0)
        return None

    def report_item(self, j, i, rc, elapsed):
        try:
            self.client.call('POST', f"/v1/items/{j['task']}/{i}", dict(worker=j['attempt'], rc=rc, elapsed=elapsed), timeout=15)
        except Exception:  # noqa: BLE001
            self.emit('item', task=j['task'], i=i, worker=j['attempt'], rc=rc, elapsed=elapsed)

    def worker(self, j, env):
        """stdin protocol: write item index per line, read '<item> <rc>' from $XK_ACK_FD while keeping worker alive.
        env protocol (legacy): invoke script once per item with XK_ITEM=<item>."""
        log = open(self.path('logs', j['name'] + '.log'), 'ab')
        rc = 0

        def ended(i, rc_i, t0):
            if rc_i:
                how = f'ended with exit code {rc_i}{self._signal_label(rc_i)}' if rc_i != -1 else 'did not finish, because its worker stopped'
                log.write(f'[x-sched] Item {i} {how}.\n'.encode())
                log.flush()
            self.report_item(j, i, rc_i, time.time() - t0)
        try:
            if j['proto'] == 'stdin':
                r_fd, w_fd = os.pipe()
                env = dict(env, XK_ACK_FD=str(w_fd), XK_ITEM_PROTO='stdin')
                p = subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', WRAP_ARRAY, j['script']], cwd=j['cwd'], env=env, stdin=subprocess.PIPE,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(w_fd,), text=True)
                os.close(w_fd)
                acks = os.fdopen(r_fd)
                self.procs[j['attempt']], j['pid'] = p, p.pid
                self._record_job_start_ticks(j, p.pid)
                while p.poll() is None:
                    i = self.lease(j)
                    if i is None:
                        break
                    t0 = j['item_t0'] = time.time()
                    try:
                        p.stdin.write(f'{i}\n')
                        p.stdin.flush()
                    except (BrokenPipeError, OSError):
                        ended(i, -1, t0)
                        break
                    line = acks.readline().split()
                    if not line:
                        ended(i, -1, t0)
                        break
                    ended(i, int(line[1]) if len(line) > 1 else 0, t0)
                try:
                    p.stdin.close()
                except OSError:
                    pass
                rc = p.wait()
                acks.close()
            else:
                j['pid'] = None
                while True:
                    i = self.lease(j)
                    if i is None:
                        break
                    p = self._start_item(j, dict(env, XK_ITEM=str(i)), log)
                    if p is None:                            # stopped in the meantime: the Hub gives the item to another worker
                        break
                    t0 = j['item_t0']
                    self.procs[j['attempt']], j['pid'] = p, p.pid
                    self._record_job_start_ticks(j, p.pid)
                    rc_i = p.wait()
                    ended(i, rc_i if rc_i >= 0 else 128 - rc_i, t0)      # as a shell would count a signal
                    if j.get('term_at'):
                        break
        finally:
            log.close()
            with self.lock:
                j['ended'] = True
                self.finish(j, rc, 'drained' if j.get('draining') else '')

    def _start_item(self, j, env, log):
        """Start the script of an array for one item, with the code of the array: another job may have replaced it since the last item."""
        def start(cwd, err):
            if err:
                log.write(f'[x-sched] {err}\n'.encode())
                log.flush()
            j['item_t0'] = time.time()
            return subprocess.Popen(self.nice_prefix(j) + ['bash', '-c', 'exit 1' if err else WRAP_ARRAY, j['script']], cwd=cwd or j['cwd'], env=env,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        if j['cwd'] != self._project_dir(j['_cmd']):         # it runs in place, where nothing is ever unpacked
            return start(j['cwd'], None)
        return self._with_code(dict(j['_cmd'], in_workspace=True, rerun=True), start, lambda: not (j.get('term_at') or j.get('draining')))

    @staticmethod
    def _record_job_start_ticks(j, pid, proc='/proc'):
        st = _proc_stat_fields(pid, proc) if pid and os.path.isdir(proc) else None
        if st is not None:
            j['pid_start_ticks'] = int(st[3])

    @staticmethod
    def _remember_job_desc(j, pid, proc='/proc'):
        if not j or not pid or int(pid) == int(j.get('pid') or 0) or int(pid) == os.getpid():
            return
        st = _proc_stat_fields(pid, proc) if os.path.isdir(proc) else None
        if st is None:
            return
        desc = j.setdefault('desc_pids', {})
        if not isinstance(desc, dict):
            desc = {}
            j['desc_pids'] = desc
        if len(desc) >= 256 and str(int(pid)) not in desc:
            return
        desc[str(int(pid))] = int(st[3])

    def _resolve_job_pid(self, pid, own, proc='/proc'):
        want = {int(x) for x in (own or ()) if isinstance(x, int) and x > 0}
        pg = job_group(pid, want, proc=proc)
        if pg in want:
            j = next((x for x in self.jobs.values() if x.get('pid') == pg), None)
            if j is not None and os.path.isdir(proc):
                st = _proc_stat_fields(pid, proc)
                if st is not None and st[1] != pg:
                    self._remember_job_desc(j, pid, proc=proc)
            return pg
        if os.path.isdir(proc) and want:
            st = _proc_stat_fields(pid, proc)
            if st is not None and _proc_uid(pid, proc) == os.getuid():
                spid, cur_ticks = str(int(pid)), int(st[3])
                for j in self.jobs.values():
                    jpid = j.get('pid')
                    if jpid not in want:
                        continue
                    desc = j.get('desc_pids')
                    if isinstance(desc, dict) and desc.get(spid) == cur_ticks:
                        return jpid
                owner = (self.path('checkpoints') + os.sep) if getattr(self, 'root', None) else None
                if owner is not None:
                    aid = _proc_attempt_env(pid, proc=proc, owner=owner)
                    if aid:
                        j = self.jobs.get(aid)
                        if j is not None and j.get('pid') in want:
                            rt = j.get('pid_start_ticks')
                            if rt is None or cur_ticks >= int(rt):
                                self._remember_job_desc(j, pid, proc=proc)
                                return j['pid']
        return pg

    def _signal_job(self, j, sig, proc='/proc'):
        root_pid = j.get('pid')
        if not root_pid:
            return
        my_uid = os.getuid()
        me = os.getpid()
        try:
            my_pgrp = os.getpgrp()
        except OSError:
            my_pgrp = -1
        other_live = {
            int(x['pid']) for x in self.jobs.values()
            if x is not j and isinstance(x.get('pid'), int) and x.get('pid') > 0
        }
        tree = collect_job_descendants(
            root_pid, proc=proc, uid=my_uid, tracked=j.get('desc_pids'),
            root_start_ticks=j.get('pid_start_ticks'), exclude_pids=other_live,
        )
        for dpid, (_, _, dticks) in tree.items():
            if dpid != root_pid:
                self._remember_job_desc(j, dpid, proc=proc)
        root_i = int(root_pid) if isinstance(root_pid, int) else 0
        root_ok = False
        if root_i > 1 and root_i != me and root_i != my_pgrp and root_i not in other_live:
            if os.path.isdir(proc):
                rst = _proc_stat_fields(root_i, proc)
                if rst is not None:
                    ruid = _proc_uid(root_i, proc)
                    exp_rt = j.get('pid_start_ticks')
                    root_ok = (ruid == my_uid) and (exp_rt is None or rst[3] == int(exp_rt))
                else:
                    root_ok = any(d_pgid == root_i for dpid, (d_pgid, _, _) in tree.items() if dpid != me and dpid not in other_live)
            else:
                root_ok = True
        if root_ok:
            try:
                os.killpg(root_i, sig)
            except (ProcessLookupError, PermissionError, TypeError, OSError):
                pass
        for dpid, (d_pgid, _, dticks) in tree.items():
            if dpid == root_pid or dpid == me or dpid in other_live or d_pgid == root_pid or d_pgid == my_pgrp:
                continue
            if _proc_uid(dpid, proc) != my_uid:
                continue
            st = _proc_stat_fields(dpid, proc)
            if st is None or st[3] != dticks:
                continue
            try:
                os.kill(dpid, sig)
            except OSError:
                pass
            if d_pgid == dpid and d_pgid not in other_live and d_pgid != my_pgrp:
                try:
                    os.killpg(d_pgid, sig)
                except OSError:
                    pass

    def finish(self, j, rc, reason=''):
        aid = j['attempt']
        rcpt = self.receipt(j, final=True)
        if rc == 85 and 'yield_before' in j and not (reason or j.get('oom') or j.get('term_at')):
            proof = self._yield_proof(j)
            if proof:
                rcpt['yield_checkpoint'] = proof
            reason = 'elastic yield' if proof else 'elastic checkpoint rejected: no fresh atomic replacement'
        if rc not in (0, None) and not reason and not j.get('oom') and not j.get('term_at'):
            ln = self.gpu_oom_line(j)
            if ln:
                tag = self.classify_gpu_oom(j, ln, peak_gib=float((rcpt or {}).get('vram_peak_gib') or 0.0))
                reason = f'GPU_OOM: {tag} {ln}'
            else:
                ln = self.import_err_line(j)
                if ln:
                    reason = 'IMPORT_ERR: ' + ln
                else:
                    fnf = self.missing_file_err_line(j)
                    if fnf:
                        reason = 'CODE_MISSING_FILE: ' + fnf
        if j.get('oom'):
            reason = 'HOST_OOM_PREVENTED'
        elif j.get('term_at'):
            reason = j.get('stop_reason', 'killed')
        elif rc == 75 and self.cfg.get('exec_wrapper'):
            # Remote-exec convention: exit code 75 means remote session unavailable (report as lost, not job failure).
            rc, reason = None, 'lost: remote session unavailable'
        if rc not in (0, None) and 'yield_checkpoint' not in rcpt:
            saved_log, tail_ex, last_ln, sig_s = self.retain_failure_log(j, rc, reason)
            if isinstance(rcpt, dict):
                if saved_log:
                    rcpt['fail_log'] = saved_log
                if tail_ex:
                    rcpt['stderr_tail'] = tail_ex
            if not reason:
                if last_ln:
                    reason = f'rc={rc}{sig_s}: {last_ln[:140]}'
                elif saved_log:
                    reason = f'rc={rc}{sig_s} [log: {saved_log}]'
                elif sig_s:
                    reason = f'rc={rc}{sig_s}'
        self.emit('exit', attempt=aid, rc=rc, reason=reason, receipt=rcpt, **({'oom': j['oom']} if j.get('oom') else {}))
        if 'yield_before' in j and not j.get('term_at'):
            # The old measurement still includes the departing process. Wait
            # for a new GPU sample before asking another worker to yield.
            self._yielded_sample = self.gs
        else:
            extra_desc = {}
            if j.get('pid') and not self.cfg.get('exec_wrapper') and self.cfg.get('reap_strays') is not False:
                other_live = {
                    int(x['pid']) for a2, x in self.jobs.items()
                    if a2 != aid and isinstance(x.get('pid'), int) and x.get('pid') > 0
                }
                tree = collect_job_descendants(
                    j['pid'], tracked=j.get('desc_pids'), root_start_ticks=j.get('pid_start_ticks'),
                    exclude_pids=other_live,
                )
                extra_desc = {dp: dt for dp, (_, _, dt) in tree.items() if dp != j.get('pid')}
            self.reap_strays({aid}, extra_desc=extra_desc) if extra_desc else self.reap_strays({aid})
        self.jobs.pop(aid, None)
        self.procs.pop(aid, None)
        cleanup = [self.path('running', aid + '.json'), self.path('running', aid + '.rc')]
        if j.get('yield_file'):
            cleanup.append(j['yield_file'])
        for p in cleanup:
            try:
                os.remove(p)
            except OSError:
                pass

    def reap_strays(self, aids=None, min_age=0.0, extra_desc=None):
        """Terminate detached processes carrying XK_ATTEMPT matching `aids` or verified descendant start_ticks."""
        if self.cfg.get('exec_wrapper') or self.cfg.get('reap_strays') is False:
            return []
        live = set(self.jobs) | set(self.waiting)
        owner = self.path('checkpoints') + os.sep
        other_live_pids = {
            int(x['pid']) for a2, x in self.jobs.items()
            if (a2 not in aids if aids is not None else True) and isinstance(x.get('pid'), int) and x.get('pid') > 0
        }
        hits = {p: a for p, (a, age) in attempt_procs(owner=owner).items()
                if (a in aids if aids is not None else a not in live) and age >= min_age and p not in other_live_pids}
        expected_ticks = {}
        my_uid = os.getuid()
        for p in list(hits):
            if _proc_uid(p) != my_uid:
                hits.pop(p, None)
                continue
            st = _proc_stat_fields(p)
            if st is not None:
                expected_ticks[p] = st[3]
            else:
                hits.pop(p, None)
        tag = next(iter(sorted(aids)), 'desc') if aids else 'desc'
        for raw_p, raw_ticks in (extra_desc or {}).items():
            try:
                p, tk = int(raw_p), int(raw_ticks)
            except (TypeError, ValueError):
                continue
            if p <= 1 or p == os.getpid() or p in other_live_pids:
                continue
            if _proc_uid(p) != my_uid:
                continue
            st = _proc_stat_fields(p)
            if st is not None and st[3] == tk:
                hits.setdefault(p, tag)
                expected_ticks[p] = tk
        if hits:
            threading.Thread(
                target=kill_strays,
                args=(sorted(hits),),
                kwargs={'expected_ticks': expected_ticks},
                daemon=True,
            ).start()
            for a in sorted(set(hits.values())):
                pids = sorted(p for p, x in hits.items() if x == a)
                self.emit('strays', attempt=a, pids=pids[:20], n=len(pids))
                print(json.dumps(dict(ts=time.time(), event='STRAYS_KILLED', attempt=a, pids=pids[:20])), flush=True)
        return sorted(hits)

    def reap(self):
        for aid, j in list(self.jobs.items()):
            if j.get('array'):
                continue
            p = self.procs.get(aid)
            if p is not None:
                if p.poll() is None:
                    continue
            else:
                try:
                    os.kill(j['pid'], 0)
                    try:
                        if os.waitpid(j['pid'], os.WNOHANG)[0] == 0:
                            continue
                    except ChildProcessError:
                        if not os.path.exists(j['rcf']) or group_alive(j['pid']):
                            continue
                except ProcessLookupError:
                    pass
            if (j.get('term_at') or 'yield_before' in j) and group_alive(j['pid']):
                continue                 # wrapper exited while child processes in the group are still shutting down
            try:
                rc = int(open(j['rcf']).read().strip())
            except (OSError, ValueError):
                rc = -signal.SIGKILL if j.get('kill_at') else -1
            self.finish(j, rc)
        for aid, c in list(self.waiting.items()):
            states = [self.stages.get(a) for a in c.get('wait_stage') or []]
            if 'failed' in states:
                del self.waiting[aid]
                self.emit('exit', attempt=aid, rc=-1, reason='stage failed: ' + ','.join(c['wait_stage']))
            elif all(s == 'ok' for s in states):
                del self.waiting[aid]
                self.handle({k: v for k, v in c.items() if k != '_dir'})      # another job may have replaced the code meanwhile
