"""Job environment construction, launch, TaskArray workers, exit reaping, failure logs, and OOM/import classification."""
from __future__ import annotations

import json, os, re, shlex, shutil, signal, subprocess, threading, time, uuid

from ._header import (
    FILE_NOT_FOUND_RE,
    GPU_OOM_RE,
    IMPORT_ERR_RE,
    TORCH_STARTUP,
    WRAP,
    WRAP_ARRAY,
    _CODE_MISSING_BLOB_RE,
    _FNF_PATH_RE,
    _job_gpu_list,
    _pick_master_port,
    _preflight_vram_fits,
    _proc_attempt_env,
    _proc_stat_fields,
    _proc_uid,
    _read_json,
    attempt_procs,
    collect_job_descendants,
    group_alive,
    job_group,
    kill_strays,
    tree_sha256,
)


class RunnerMixin:
    """Job execution environment, resource grants, launch/reap lifecycle, and failure diagnosis."""

    def nice_prefix(self, j):
        """Run CPU-only jobs at lower priority so GPU training and data loaders get CPU first. Set cfg cpu_job_nice=0 to disable."""
        n = int(self.cfg.get('cpu_job_nice', 15))
        return ['nice', '-n', str(n)] if n and j.get('gpu') in (None, '') else []

    def local_env_dirs(self):
        """Ordered search directories for local fast-disk venv mirrors: local_env_dirs, local_env_dir, then <root>/local_envs."""
        raw = []
        v_list = self.cfg.get('local_env_dirs')
        if isinstance(v_list, str):
            raw.extend(x.strip() for x in v_list.split(',') if x.strip())
        elif isinstance(v_list, (list, tuple)):
            raw.extend(str(x).strip() for x in v_list if str(x).strip())
        if self.cfg.get('local_env_dir'):
            raw.append(str(self.cfg['local_env_dir']).strip())
        raw.append(self.path('local_envs'))
        out = []
        for d in raw:
            ep = os.path.expanduser(d)
            if ep and ep not in out:
                out.append(ep)
        return out

    def env_python(self, c):
        """Resolve env interpreter: prefer verified local mirror (local_env_dirs/<tag>/bin/python + .env_ok), else env_path or $XP_DATA/<tag>."""
        tag = str(c.get('env') or '').strip()
        want_sha = str(c.get('env_sha') or '').strip()
        if tag:
            for ld in self.local_env_dirs():
                ed = os.path.join(ld, tag)
                py = os.path.join(ed, 'bin', 'python')
                ok_f = os.path.join(ed, '.env_ok')
                if not (os.path.isfile(py) and os.access(py, os.X_OK) and os.path.isfile(ok_f)):
                    continue
                try:
                    with open(ok_f, encoding='utf-8', errors='replace') as _of:
                        ok_txt = _of.read(4096)
                except OSError:
                    continue
                if 'lock_sha256=' not in ok_txt:
                    continue
                if want_sha and f'lock_sha256={want_sha}' not in ok_txt:
                    continue
                return py
        data = (self.cfg.get('env') or {}).get('XP_DATA') or self.path('data')
        cands = []
        if c.get('env_path'):
            cands.append(os.path.join(c['env_path'].replace('${XP_DATA}', data).replace('$XP_DATA', data), 'bin', 'python'))
        if tag:
            cands.append(os.path.join(data, tag, 'bin', 'python'))
        return next((x for x in cands if os.path.isfile(x) and os.access(x, os.X_OK)), '')

    def stage(self, c):
        """Stage an artifact onto this host via rate-limited rsync (host:path) or local copy, verifying tree sha256 if provided."""
        aid = c['artifact']
        dst = os.path.join(os.path.expandvars(self.job_env({'name': 'stage', 'cpu': 1, 'gpu_gib': 0}).get('XP_DATA') or self.path('data')), aid)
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

    def runtime_dir(self):
        # Write sitecustomize.py hook that enforces PyTorch memory fraction, thread limits, and VRAM sampling.
        d = self.path('runtime')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'sitecustomize.py')
        if not os.path.exists(p) or open(p).read() != TORCH_STARTUP:
            with open(p + '.tmp', 'w') as f:
                f.write(TORCH_STARTUP)
            os.replace(p + '.tmp', p)
        return d

    def cpu_grant(self, c):
        """Compute elastic CPU grant above the declared --cpu floor up to cpu_burst_max (default 16),
        sharing half of currently idle cores while deducting bursts granted in the last 120s.
        Disables bursting when 1m load >= cpu_burst_load_max * cores (default 0.75) and splits per-card share when co-locating GPU jobs."""
        cfg, declared = self.cfg, float(c.get('cpu', 1) or 1)
        c_gids = set(_job_gpu_list(c))
        gpu = (c.get('gpu_gib') or 0) > 0 and bool(c_gids)
        if gpu:                                       # GPU jobs get at least gpu_cpu_min cores (default 4)
            declared = max(declared, float(cfg.get('gpu_cpu_min', 4)))
        if c.get('cpu_calibrated') or not cfg.get('cpu_burst', True) or cfg.get('exec_wrapper'):
            return declared                           # skip bursting when CPU was already calibrated by hub or disabled
        busy, cores = getattr(self, 'cpu_view', (None, None))
        if busy is None or not cores:
            return declared
        load1m = getattr(self, 'host_load1m', None)
        load_max = float(cfg.get('cpu_burst_load_max', 0.75))
        now = time.time()
        with self.lock:
            recent = sum(j.get('cpu_extra', 0) for j in self.jobs.values() if now - j.get('t0', 0) < 120)
            same_card = (1 + sum(1 for j in self.jobs.values() if c_gids & set(_job_gpu_list(j)))) if gpu else 1
        if load1m is not None and load_max > 0 and load1m >= cores * load_max:
            free = 0.0
        else:
            free_busy = cores * (1 - busy / 100.0)
            free_load = (cores - load1m) if load1m is not None else free_busy
            free = min(free_busy, free_load) - float(cfg.get('cpu_margin', 4)) - recent
        burst_max = float(cfg.get('cpu_burst_max', 16))
        ngpus = len(getattr(self, 'gpus', None) or {})
        if gpu and same_card > 1 and ngpus > 0:
            card_share = max(float(cfg.get('gpu_cpu_min', 4)), float(int(cores / ngpus / same_card)))
            burst_max = min(burst_max, card_share)
        cap = max(declared, burst_max)
        want = max(free * 0.5, min(float(cfg.get('gpu_cpu_normal', 8)), free)) if gpu else free * 0.5
        return float(int(min(cap, max(declared, want))))

    def _card_safe_cap(self, g_id):
        """Safe VRAM ceiling on one GPU for all agent jobs (after subtracting external peak, safety margin, and gpus_file cap)."""
        g = (getattr(self, 'gpus', None) or {}).get(str(g_id)) or {}
        total = float(g.get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0)
        cap_ov = self._pol('gpu_cap_gib', None)
        lim = min(float(g.get('limit_gib', total)), float(cap_ov)) if cap_ov is not None else float(g.get('limit_gib', total))
        margin = float(self._pol('gpu_margin_gib', 2.0))
        s = (getattr(self, 'gs', None) or {}).get(str(g_id))
        mine = [j for j in (getattr(self, 'jobs', None) or {}).values() if str(g_id) in _job_gpu_list(j)]
        if s:
            own = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine)
            ext = s['ext'] if s.get('ext') is not None else max(s.get('ext_known') or 0.0, s['used'] - own)
            if self.cfg.get('slot_mode') == 'shared':
                ext = max(ext, self._share_ext_peak(str(g_id), None))
            lim = max(0.0, min(lim, total - ext - margin))
        if self.cfg.get('gpus_file'):
            listed = _read_json(self.cfg['gpus_file'], {}) or {}
            if str(g_id) in listed:
                lim = min(lim, float(listed[str(g_id)]))
        return lim, total, mine

    def vram_grant(self, c):
        """Dynamic transient VRAM burst cap: keeps XP_ALLOC_GIB at declared steady-state gib while allowing
        PyTorch memory fraction to absorb short spikes up to min(75% unreserved headroom, max(0.5*gib, min(8G, 0.25*total)))."""
        gib = float(c.get('gpu_gib') or 0.0)
        gids = _job_gpu_list(c)
        if gib <= 0 or not gids:
            return 0.0
        if c.get('vram_strict_cap') or self.cfg.get('vram_burst') is False:
            return gib
        caps = []
        for gid in gids:
            lim, total, mine = self._card_safe_cap(gid)
            other = sum(max(j.get('vram_gib') or 0, j.get('gpu_gib') or 0) for j in mine if j.get('attempt') != c.get('attempt'))
            avail_extra = max(0.0, (lim - other - gib) * 0.75)
            want_extra = max(gib * 0.5, min(8.0, 0.25 * total))
            caps.append(min(total, max(gib, min(lim, gib + min(want_extra, avail_extra)))))
        return round(min(caps), 2)

    def _write_vram_cap_file(self, name, cap_gib, total_gib):
        if not name or cap_gib <= 0 or total_gib <= 0:
            return
        try:
            mdir = self.path('memory', name)
            os.makedirs(mdir, exist_ok=True)
            p = os.path.join(mdir, '_cap.json')
            frac = round(min(1.0, cap_gib / total_gib), 4)
            with open(p + '.tmp', 'w') as f:
                json.dump(dict(frac=frac, cap_gib=round(cap_gib, 2), total_gib=round(total_gib, 2)), f)
            os.replace(p + '.tmp', p)
        except OSError:
            pass

    def _refresh_vram_caps(self):
        """Refresh per-job _cap.json files when co-located or external VRAM changes so runtime caps adjust smoothly."""
        if self.cfg.get('vram_burst') is False:
            return
        for j in list(self.jobs.values()):
            gib = float(j.get('gpu_gib') or 0.0)
            gids = _job_gpu_list(j)
            if gib <= 0 or not gids:
                continue
            gpus_map = getattr(self, 'gpus', None) or {}
            total = min(float((gpus_map.get(gid) or {}).get('total_gib', self.cfg.get('gpu_total_gib', 24.0)) or 24.0) for gid in gids)
            cap = self.vram_grant(j)
            if abs(cap - float(j.get('vram_cap_gib') or 0.0)) >= 0.25:
                j['vram_cap_gib'] = cap
                self._write_vram_cap_file(j.get('name'), cap, total)

    def job_environment(self, c):
        cfg, gib = self.cfg, c.get('gpu_gib', 0)
        cpu = c['cpu_granted'] = self.cpu_grant(c)
        env = dict(os.environ, **cfg.get('env', {}))
        env.update(cfg.get('env_by_line', {}).get(c.get('line', ''), {}))
        env.update(c.get('env_vars') or {})              # from `x-sched run --env`
        gpus_map = getattr(self, 'gpus', None) or {}
        gids = _job_gpu_list(c)
        gid0 = gids[0] if gids else ''
        total = (min((gpus_map.get(gi) or {}).get('total_gib', cfg.get('gpu_total_gib', 24.0)) for gi in gids)
                 if gids else cfg.get('gpu_total_gib', 24.0))
        cap_gib = c['vram_cap_gib'] = self.vram_grant(c) if (gib and gids) else float(gib or 0.0)
        frac_s = f'{min(1.0, cap_gib / total):.4f}' if (cap_gib and total) else '0.0000'
        if cap_gib > 0 and not cfg.get('exec_wrapper'):
            self._write_vram_cap_file(c.get('name'), cap_gib, total)
        cpu_s = str(int(cpu) if float(cpu).is_integer() else cpu)
        job_base = re.sub(r'-r\d+$', '', str(c['name'] or ''))
        cuda_vis = ','.join(gids)
        cwd = c.get('_dir') or self.work
        env.update(XP_MACHINE=cfg.get('job_machine', self.host), XP_WORK=cwd, PWD=cwd, XP_JOB=c['name'], XP_JOB_BASE=job_base, XP_CPU=cpu_s, XP_CPU_DECLARED=str(c.get('cpu', 1)), XP_GPU_GIB=str(gib),
                   XP_LOCAL_HOST=('127.0.0.2' if self._is_wsl_mirrored_loopback() else '127.0.0.1'),
                   XP_GPU_BURST_GIB=str(cap_gib), XP_GPU_FRACTION=frac_s, SM_GPU_FRACTION=frac_s, WIN_GPU_GIB=str(gib),
                   CUDA_VISIBLE_DEVICES=cuda_vis,
                   JOB_PROGRESS=self.path('progress', c['name'] + '.json'), XP_PEAK_FILE=self.path('peaks', c['name'] + '.peak.json'),
                   XP_MEMORY_DIR=self.path('memory', c['name']), XK_CHECKPOINT_FILE=self.path('checkpoints', c['name'] + '.json'),
                   XK_TASK=c.get('task', c['name']), XK_ATTEMPT=c.get('attempt', ''),
                   XK_GIT_COMMIT=str(c.get('git_commit') or ''), XK_GIT_DIFF_SHA=str(c.get('git_diff_sha') or ''))
        if len(gids) >= 2:
            env['XP_GPUS'] = str(len(gids))
            env['XP_GPU_INDICES'] = cuda_vis
            env['MASTER_ADDR'] = str(cfg.get('master_addr') or '127.0.0.1')
            env['MASTER_PORT'] = str(c.get('master_port') or cfg.get('master_port') or _pick_master_port())
        elif gids:
            env['XP_GPUS'] = '1'
            env['XP_GPU_INDICES'] = cuda_vis
        # Cap BLAS/OpenMP/NumExpr/tokenizer thread pools and use passive OMP waiting to prevent thread oversubscription.
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NUM_THREADS',
                  'OPENBLAS_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
            env.setdefault(k, cpu_s)
        env.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
        env.setdefault('TOKENIZERS_PARALLELISM', 'false')
        # Avoid cold-start recompilation on slow shared filesystems by clearing PYTHONDONTWRITEBYTECODE
        # and directing .pyc cache to a user-private local tmp dir (mode 0700). Opt out via keep_no_bytecode / XK_KEEP_NO_BYTECODE=1.
        if not cfg.get('keep_no_bytecode') and env.get('XK_KEEP_NO_BYTECODE') != '1':
            env.pop('PYTHONDONTWRITEBYTECODE', None)
            if not env.get('PYTHONPYCACHEPREFIX'):
                pc = os.path.join(cfg.get('local_tmp') or '/tmp', f'xk-pycache-{os.getuid()}')
                try:
                    os.makedirs(pc, mode=0o700, exist_ok=True)
                    env['PYTHONPYCACHEPREFIX'] = pc
                except OSError:
                    pass
        env.update(XP_ALLOC_GIB=str(gib), XP_ATTEMPT_ID=c.get('attempt', ''),
                   XP_CARD_TIER=self.gpus.get(gid0, {}).get('tier', ''))      # legacy job env contract
        if c.get('xp_py'):                    # resolved interpreter for requested env tag
            env['XP_PY'] = c['xp_py']
            # Prepend the env's bin/ to PATH (without dereferencing symlinks) so env CLI tools like ninja/nvcc resolve first.
            b = os.path.dirname(c['xp_py'])
            env['PATH'] = b + os.pathsep + env.get('PATH', '') if env.get('PATH') else b
            env['VIRTUAL_ENV'] = os.path.dirname(b)
        local_bin = os.path.expanduser('~/.local/bin')
        if os.path.isdir(local_bin) and local_bin not in env.get('PATH', '').split(os.pathsep):
            env['PATH'] = env['PATH'] + os.pathsep + local_bin if env.get('PATH') else local_bin
        if self._forbid_bwrap_netns() and not cfg.get('exec_wrapper'):
            try:
                gb = self._ensure_bwrap_netns_guard()
                if gb and gb not in env.get('PATH', '').split(os.pathsep):
                    env['PATH'] = gb + os.pathsep + env.get('PATH', '') if env.get('PATH') else gb
            except OSError:
                pass
        xp_data = os.path.expandvars(str(env.get('XP_DATA') or self.path('data')))
        raw_sp = dict(c.get('stage_paths') or {})
        for aid in c.get('wait_stage') or ():
            if isinstance(aid, str) and aid and not aid.startswith('code:') and aid not in raw_sp:
                raw_sp[aid] = os.path.join(xp_data, aid)
        if raw_sp:
            resolved_sp = {}
            for aid, raw_dst in sorted(raw_sp.items()):
                if not aid or not raw_dst:
                    continue
                dst = os.path.expanduser(str(raw_dst).replace('${XP_DATA}', xp_data).replace('$XP_DATA', xp_data))
                resolved_sp[str(aid)] = dst
                san = re.sub(r'[^A-Za-z0-9]+', '_', str(aid)).strip('_').upper()
                if san:
                    env[f'XK_STAGE_{san}'] = dst
            if resolved_sp:
                env['XK_STAGE_PATHS'] = json.dumps(resolved_sp, ensure_ascii=False, sort_keys=True)
        rt = self.runtime_dir()
        pp = [rt] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
        pp += [cwd] if cwd not in pp else []         # packages in the job's directory, not those of another project
        env['PYTHONPATH'] = os.pathsep.join(pp)
        return env
    job_env = job_environment

    def _use_submitted_env(self, env, c):
        """Put the virtual or conda environment that was active at submission first on PATH."""
        if not c.get('venv') or c.get('xp_py') or self.cfg.get('exec_wrapper'):
            return
        for p in c['venv']:                              # absolute, ~/..., or relative to the job's directory
            p = os.path.normpath(os.path.join(c.get('_dir') or self.work, os.path.expanduser(p)))
            if os.access(os.path.join(p, 'bin', 'python'), os.X_OK):
                for k in ('VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'PYTHONHOME'):
                    env.pop(k, None)
                env['PATH'] = os.path.join(p, 'bin') + os.pathsep + env.get('PATH', '')
                if os.path.isdir(os.path.join(p, 'conda-meta')):
                    env.update(CONDA_PREFIX=p, CONDA_DEFAULT_ENV='base' if os.path.isdir(os.path.join(p, 'condabin')) else os.path.basename(p))
                else:
                    env['VIRTUAL_ENV'] = p
                return
        self._note(c, f"{self.host} does not have the environment that was active when this job was submitted ({c['venv'][0]}). "
                      'The job uses the default PATH of this node.')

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

    RUN_LOG_RE = re.compile(r'Review (\S+)/run\.json and stdout-stderr\.log')

    def run_log_tail(self, tail, nbytes=65536):
        """Follow 'Review <run_dir>/run.json and stdout-stderr.log' pointers in wrapper logs to read the underlying traceback tail."""
        for m in reversed(list(self.RUN_LOG_RE.finditer(tail))):
            try:
                with open(os.path.join(m.group(1), 'stdout-stderr.log'), 'rb') as f:
                    f.seek(0, 2); f.seek(max(0, f.tell() - nbytes))
                    return f.read().decode(errors='replace')
            except OSError:
                continue
        return ''

    def job_log_tail(self, j, nbytes=65536):
        """The end of what this run has written to its log."""
        try:
            with open(self.path('logs', j['name'] + '.log'), 'rb') as f:
                size, begin = f.seek(0, 2), j.get('log_at') or 0
                f.seek(max(0, size - nbytes, begin if begin <= size else 0))
                tail = f.read().decode(errors='replace')
        except (OSError, KeyError):
            return ''
        return tail + '\n' + self.run_log_tail(tail, nbytes)

    def gpu_oom_line(self, j, nbytes=65536):
        """On non-zero exit, scan job and referenced run log tails for GPU OOM patterns (CUDA OOM / KV cache) and return the matching line."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed(tail.splitlines()):
            if GPU_OOM_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def import_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, return the last ModuleNotFoundError/ImportError line within the final `last` non-empty log lines, else ''."""
        tail = self.job_log_tail(j, nbytes)
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if IMPORT_ERR_RE.search(ln):
                return ln.strip()[:160]
        return ''

    def missing_file_err_line(self, j, nbytes=65536, last=40):
        """On non-zero exit, detect workspace-relative FileNotFoundError lines in the log tail (excluding data blobs) and return '<relpath> | <line>'."""
        tail = self.job_log_tail(j, nbytes)
        work_abs = os.path.abspath(getattr(self, 'work', '') or '')
        work_real = os.path.realpath(work_abs) if work_abs else ''
        for ln in reversed([x for x in tail.splitlines() if x.strip()][-last:]):
            if not FILE_NOT_FOUND_RE.search(ln):
                continue
            m = _FNF_PATH_RE.search(ln)
            if not m:
                continue
            raw_p = m.group(1).strip()
            if not raw_p:
                continue
            rel = ''
            if not os.path.isabs(raw_p):
                norm = os.path.normpath(raw_p).replace('\\', '/').lstrip('./')
                if norm and not norm.startswith('../'):
                    rel = norm
            else:
                for base in (work_abs, work_real):
                    if base and raw_p.startswith(base.rstrip('/') + '/'):
                        rel = raw_p[len(base.rstrip('/')) + 1:].lstrip('/')
                        break
                if not rel:
                    m_ws = re.search(r'(?:^|/)((?:topics|projects|experiments|src|proposal|configs)/[^\s\'"]+)', raw_p)
                    if m_ws:
                        rel = m_ws.group(1)
            if not rel or _CODE_MISSING_BLOB_RE.search(rel):
                continue
            return f'{rel} | {ln.strip()[:120]}'[:180]
        return ''

    OOM_ALLOWED_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:is\s+)?allowed', re.I)
    OOM_FREE_RE = re.compile(r'of which\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+is\s+free', re.I)
    OOM_TOTAL_RE = re.compile(r'total capacity of\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)', re.I)
    OOM_SELF_INUSE_RE = re.compile(r'(?:this process has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)|([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+allocated\s+by\s+PyTorch)', re.I)
    OOM_OTHER_PROC_RE = re.compile(r'Process\s+(\d+)\s+has\s+([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+memory\s+in\s+use', re.I)
    OOM_INUSE_RE = re.compile(r'([0-9]+(?:\.[0-9]+)?)\s*(GiB|MiB)\s+(?:memory\s+in\s+use|allocated\s+by\s+PyTorch)', re.I)

    @staticmethod
    def _to_gib(val_s, unit):
        v = float(val_s)
        return v / 1024.0 if str(unit).lower() == 'mib' else v

    def classify_gpu_oom(self, j, ln, peak_gib=0.0):
        """Distinguish CO_LOCATION_OOM (shared card contention), OOM_QUOTA (memory fraction cap), and OOM_PHYSICAL."""
        cap = float(j.get('gpu_gib') or 0.0)
        gpus = getattr(self, 'gpus', None) or {}
        total = float((gpus.get(str(j.get('gpu'))) or {}).get('total_gib') or 0.0)
        m_allow = self.OOM_ALLOWED_RE.search(ln or '')
        m_free = self.OOM_FREE_RE.search(ln or '')
        m_total = self.OOM_TOTAL_RE.search(ln or '')
        m_self = self.OOM_SELF_INUSE_RE.search(ln or '')
        allowed_gib = self._to_gib(*m_allow.groups()) if m_allow else 0.0
        free_gib = self._to_gib(*m_free.groups()) if m_free else 0.0
        parsed_total = self._to_gib(*m_total.groups()) if m_total else 0.0
        card_total = total or parsed_total
        my_pid = int(j.get('pid') or -1)
        other_proc_gib = 0.0
        for m_op in self.OOM_OTHER_PROC_RE.finditer(ln or ''):
            if int(m_op.group(1)) != my_pid:
                other_proc_gib += self._to_gib(m_op.group(2), m_op.group(3))
        used_gib = float(peak_gib or 0.0)
        if used_gib <= 0 and m_self:
            used_gib = self._to_gib(m_self.group(1) or m_self.group(3), m_self.group(2) or m_self.group(4))
        elif used_gib <= 0 and other_proc_gib <= 0:
            m_inuse = self.OOM_INUSE_RE.search(ln or '')
            if m_inuse:
                used_gib = self._to_gib(*m_inuse.groups())
        if not m_allow and cap > 0 and used_gib < 0.85 * cap:
            my_gids = set(_job_gpu_list(j))
            aid = j.get('attempt')
            peer_jobs = [
                oid for oid, oj in (getattr(self, 'jobs', None) or {}).items()
                if oid != aid and (my_gids & set(_job_gpu_list(oj))) and not oj.get('term_at')
            ]
            other_gib = max(other_proc_gib, max(0.0, card_total - used_gib - free_gib) if (card_total > 0 and m_free) else 0.0)
            card_crammed = bool(m_free) and free_gib < 4.0 and (
                (card_total > 0 and other_gib >= max(4.0, 0.20 * card_total)) or other_proc_gib >= 4.0
            )
            if peer_jobs or card_crammed:
                if other_gib >= 1.0:
                    return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G,other={other_gib:.1f}G)'
                return f'CO_LOCATION_OOM({used_gib:.1f}G/{cap:g}G)'
        is_quota = False
        if m_allow and (card_total <= 0 or allowed_gib < 0.95 * card_total):
            is_quota = True
        elif 0 < cap < 0.95 * card_total and (free_gib >= 1.0 or (0 < used_gib < 0.90 * card_total)):
            is_quota = True
        is_weights_cap = bool(re.search(r'No available memory for the cache blocks|larger than the available KV cache memory', ln or '', re.I))
        w_sfx = ',weights_exceed_cap' if is_weights_cap else ''
        if is_quota or (is_weights_cap and cap > 0 and (card_total <= 0 or cap < 0.95 * card_total)):
            lim = allowed_gib or cap
            if used_gib > 0 and lim > 0:
                return f'OOM_QUOTA({used_gib:.1f}G/{lim:g}G{w_sfx})'
            if lim > 0:
                return f'OOM_QUOTA(cap={lim:g}G{w_sfx})'
            return f'OOM_QUOTA({w_sfx.lstrip(",")})' if w_sfx else 'OOM_QUOTA'
        phys = card_total or cap
        if used_gib > 0 and phys > 0:
            return f'OOM_PHYSICAL({used_gib:.1f}G/{phys:g}G{w_sfx})'
        if phys > 0:
            return f'OOM_PHYSICAL(phys={phys:g}G{w_sfx})'
        return f'OOM_PHYSICAL({w_sfx.lstrip(",")})' if w_sfx else 'OOM_PHYSICAL'

    @staticmethod
    def _signal_label(rc):
        if not isinstance(rc, int) or rc <= 128 or rc > 192:
            return ''
        sig_num = rc - 128
        try:
            return f' ({signal.Signals(sig_num).name})'
        except ValueError:
            return f' (SIG{sig_num})'

    def retain_failure_log(self, j, rc, reason=''):
        """Persist a compact failure summary (rc, signal, last 50 log lines) on every non-zero exit."""
        aid = str(j.get('attempt') or 'unknown')
        name = str(j.get('name') or aid)
        sig_s = self._signal_label(rc)
        tail = ''
        try:
            tail = self.job_log_tail(j, nbytes=16384)
        except Exception:  # noqa: BLE001
            tail = ''
        non_empty = [ln.rstrip() for ln in tail.splitlines() if ln.strip()]
        last_50 = non_empty[-50:]
        own = [ln for ln in last_50 if not ln.startswith('[x-sched] ')]      # what x-sched says about the start is not why the job failed
        meaningful = [
            ln for ln in own
            if not re.match(r'\[colab\] \S+ \{"', ln.lstrip())  # bridge timing record: "[colab] <label> {json}"
        ] or own
        last_line = re.sub(r'^\S+/scripts/\S+: line \d+: ', '', meaningful[-1].strip()) if meaningful else ''      # bash puts the path of our script first
        tail_excerpt = '\n'.join(meaningful[-12:])[-1200:]
        elapsed = round(max(0.0, time.time() - float(j.get('t0') or time.time())), 1)
        src_log = ''
        try:
            src_log = self.path('logs', name + '.log')
        except Exception:  # noqa: BLE001
            src_log = ''
        body = (
            f"attempt: {aid}\n"
            f"task: {name}\n"
            f"host: {getattr(self, 'host', '')}\n"
            f"rc: {rc}{sig_s}\n"
            f"elapsed_s: {elapsed}\n"
            f"reason: {reason}\n"
            f"source_log: {src_log}\n"
            f"--- last {len(last_50)} lines ---\n"
            + '\n'.join(last_50) + '\n'
        )
        safe_aid = re.sub(r'[^A-Za-z0-9._~-]+', '_', aid)
        saved_path = ''
        targets = []
        try:
            targets.append(self.path('failed_logs', safe_aid + '.txt'))
        except Exception:  # noqa: BLE001
            pass
        work = getattr(self, 'work', '') or ''
        if work and os.path.isdir(work) and j.get('cwd', work) == work:      # keep other project directories clean
            targets.append(os.path.join(work, '.xk_failed_logs', safe_aid + '.txt'))
        for tp in targets:
            try:
                os.makedirs(os.path.dirname(tp), exist_ok=True)
                with open(tp, 'w', encoding='utf-8') as fh:
                    fh.write(body[:4096])
                if not saved_path:
                    saved_path = tp
            except OSError:
                continue
        return saved_path, tail_excerpt, last_line, sig_s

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
