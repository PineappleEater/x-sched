"""What a job gets: its Python, its environment variables, and its share of the CPU and of GPU memory."""
from __future__ import annotations

import json
import os
import re
import socket
import time

from .files import _read_json, _read_text
from .gpus import _job_gpu_list


def _pick_master_port() -> str:
    """Bind an ephemeral TCP port on 127.0.0.1 and release it for single-host DDP MASTER_PORT."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return str(s.getsockname()[1])


TORCH_STARTUP = r'''
# Limits + zero-overhead TF32 fast-path + multi-CUDA leak warning applied lazily when torch is imported.
import builtins, os, sys
_xp_import=builtins.__import__
_xp_busy=False
def _xp_limited_import(name, *args, **kwargs):
 global _xp_busy
 result=_xp_import(name,*args,**kwargs)
 if name=='torch' and not _xp_busy:
  module=sys.modules.get('torch')
  if module is not None and hasattr(module,'set_num_threads') and hasattr(module,'cuda') and not getattr(module,'_xp_limits_applied',False):
   _xp_busy=True
   try:
    module.set_num_threads(int(os.environ.get('TORCH_NUM_THREADS','1')))
    if os.environ.get('XP_STRICT_FP32','').lower() not in ('1','true','yes'):
     try:
      if hasattr(module,'set_float32_matmul_precision'):module.set_float32_matmul_precision('high')
      if hasattr(module.backends,'cuda') and hasattr(module.backends.cuda,'matmul'):module.backends.cuda.matmul.allow_tf32=True
      if hasattr(module.backends,'cudnn'):module.backends.cudnn.allow_tf32=True
     except Exception:pass
    frac=float(os.environ.get('XP_GPU_FRACTION','0'))
    if frac>0 and os.environ.get('CUDA_VISIBLE_DEVICES',''):
     import threading
     original_init=module.cuda._lazy_init
     init_lock=threading.RLock()
     def _xp_cuda_init():
      # No CUDA context at import time: preserve vLLM/worker fork behaviour.
      with init_lock:
       original_init()
       if getattr(module,'_xp_gpu_limit_pid',None)!=os.getpid():
        module._xp_gpu_limit_pid=os.getpid()
        try:module.cuda.set_per_process_memory_fraction(min(1.,frac))
        except Exception:
         module._xp_gpu_limit_pid=None
         raise
        mdir=os.environ.get('XP_MEMORY_DIR')
        if mdir:
         try:
          os.makedirs(mdir,exist_ok=True)
          of=os.path.join(mdir,'_owner.pid')
          pid_s=str(os.getpid())
          if not os.path.exists(of):
           try:
            fd=os.open(of,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
            os.write(fd,pid_s.encode());os.close(fd)
           except FileExistsError:pass
          owner=open(of).read().strip() if os.path.exists(of) else pid_s
          if owner and owner!=pid_s and os.environ.get('XP_ALLOW_MULTI_CUDA','').lower() not in ('1','true','yes') and 'vllm' not in sys.modules and not os.environ.get('LOCAL_RANK') and not os.environ.get('RANK'):
           sys.stderr.write(f'[XP_PERF_WARN] child pid={pid_s} initialized extra CUDA context (owner={owner}); use x_sched.perf_kit.run_cpu_gpu_pipeline to avoid VRAM/context bloat\n')
         except Exception:pass
         threading.Thread(target=_xp_sample,daemon=True).start()
     module.cuda._lazy_init=_xp_cuda_init
    module._xp_limits_applied=True
    if frac>0 and os.environ.get('XP_MEMORY_DIR'):
     import threading,time,json
     def _xp_sample():
      directory=os.environ['XP_MEMORY_DIR'];os.makedirs(directory,exist_ok=True)
      target=os.path.join(directory,str(os.getpid())+'.json')
      capf=os.path.join(directory,'_cap.json')
      cur_frac=min(1.,frac)
      while True:
       try:
        current=module.cuda.memory_reserved()/2**30;peak=module.cuda.max_memory_reserved()/2**30
        with open(target+'.tmp','w') as f:json.dump({'pid':os.getpid(),'ts':time.time(),'current_gib':current,'peak_gib':peak,'cap_frac':cur_frac},f)
        os.replace(target+'.tmp',target)
        if os.path.exists(capf):
         cd=json.load(open(capf))
         nf=float(cd.get('frac',0));tot=float(cd.get('total_gib',0))
         if 0<nf<=1.0 and abs(nf-cur_frac)>0.005 and (nf>cur_frac or (tot>0 and current/tot+0.02<nf)):
          module.cuda.set_per_process_memory_fraction(min(1.,nf));cur_frac=min(1.,nf)
       except Exception:pass
       time.sleep(5)
   finally:_xp_busy=False
 return result
builtins.__import__=_xp_limited_import
'''


class JobEnvMixin:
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
        data = os.path.expanduser(os.path.expandvars(str((self.cfg.get('env') or {}).get('XP_DATA') or self.path('data'))))
        cands = []
        if c.get('env_path'):
            cands.append(os.path.join(os.path.expanduser(c['env_path'].replace('${XP_DATA}', data).replace('$XP_DATA', data)), 'bin', 'python'))
        if tag:
            cands.append(os.path.join(data, tag, 'bin', 'python'))
        return next((x for x in cands if os.path.isfile(x) and os.access(x, os.X_OK)), '')

    def runtime_dir(self):
        # Write sitecustomize.py hook that enforces PyTorch memory fraction, thread limits, and VRAM sampling.
        d = self.path('runtime')
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, 'sitecustomize.py')
        if not os.path.exists(p) or _read_text(p) != TORCH_STARTUP:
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
