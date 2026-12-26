#!/usr/bin/env python3
"""Runtime GPU idle and inefficiency guard (invoked periodically via tick()).

1. Idle GPU detection: running GPU attempts with sufficient receipt window and runtime whose
   gpu_busy_ratio < 0.15, cpu_cores_avg < 2, and cpu_granted >= 8 are recorded in
   `_xpool/perf/idle_families.json` (keyed by `fam_root`), with per-line alerts (rate-limited
   to once per 60 min per family) and best-effort py-spy stack dumps.
2. The optional submission gate can require an updated performance receipt on resubmission.
3. Auto-clear: once any running attempt in the family reaches `gpu_busy_ratio >= 0.5`, the mark
   and any automatic pending-sibling holds are lifted automatically.
4. Additional runtime guards: over-core CPU usage, CPU-bound GPU (high CPU + low GPU), CUDA
   context bloat, kernel D-state / shared-storage IO stalls (excluded from idle marking),
   short-job batch inefficiency, and automatic family hold of pending siblings (never kills
   running jobs).

Read-only with respect to running processes; usage: x-sched guard [tick|list|clear <family>] [--dry-run]
"""
from contextlib import contextmanager, nullcontext
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time

WS = os.path.expanduser(os.environ.get('XK_STATE_DIR') or os.environ.get('PHD_WS') or '~/.xkernel')
IDLE_BUSY, IDLE_CORES, IDLE_GRANTED = 0.15, 2.0, 8.0
MIN_WINDOW_S, MIN_AGE_S = 180, 240
DEFAULT_GPU_STARTUP_S = 600
VLLM_WARMUP_AGE_S, VLLM_MIN_WINDOW_S = 900, 600  # Grace window for LLM/large-model weight loading before idle detection
COLD_CUDA_VRAM_GIB = 1.5
PREHEAT_MAX_AGE_S = VLLM_WARMUP_AGE_S
_LLM_COLDSTART_RE = re.compile(
    r'\b(vllm|sglang|llm[-_]?serve|nemotron|qwen|llama|deepseek|mistral|mixtral|gemma|baichuan|internlm)\b',
    re.I,
)
CLEAR_BUSY = 0.5
ALERT_COOLDOWN_MIN = 60
OVER_FRAC, OVER_MIN_EXTRA = 1.2, 2.0
# Thresholds for CPU-bound GPU (noisy neighbor) and multi-process CUDA context bloat.
CPU_BOUND_GPU_MAX = 0.25
CPU_BOUND_FRAC = 0.7
CPU_BOUND_MIN_CORES = 4.0
CUDA_PROCS_MAX = 4
CUDA_BLOAT_MIN_AGE_S = 120
# Thresholds for short-job batch detection and automatic pending-sibling holds.
CUDA_HOLD_PROCS = 8
SHORT_DONE_MIN_N = 3
SHORT_DONE_BUSY_MAX = 0.25
SHORT_DONE_WINDOW_S = 3600
SHORT_DONE_MIN_WIN_S = 30
AUTO_HOLD_MIN_TASKS = 2
# Kernel D-state or shared-storage stall thresholds; reported as IO stall rather than code idle.
IO_STALL_D_STREAK_S = 120.0
IO_STALL_D_FRAC = 0.35
# Require no recent log/progress/checkpoint movement and consecutive samples before alerting IO stall.
IO_STALL_PROGRESS_MIN = float(os.environ.get('XK_IO_STALL_PROGRESS_MIN', '10'))
IO_STALL_CONSECUTIVE = 2


def _xk_mod(mod_name, ws=None):
    """Lazily import a kernel module (x_sched.kernel.<mod_name>); `ws` is accepted for backward compatibility."""
    import importlib
    return importlib.import_module(f'..kernel.{mod_name}', __package__)


def _load_ssh_aliases():
    try:
        return _xk_mod('cluster').ssh_aliases()
    except Exception:  # noqa: BLE001
        try:
            return json.loads(os.environ.get('CS_SSH_ALIASES', '{}'))
        except ValueError:
            return {}


# Map hub slot hostnames to SSH aliases; unmapped hosts fall back to their raw name.
SSH_ALIAS = _load_ssh_aliases()
PYSPY_CANDIDATES = ('py-spy', '/root/miniconda3/bin/py-spy', '$HOME/.local/bin/py-spy', '/root/.local/bin/py-spy',
                    '$HOME/miniconda3/bin/py-spy')
_VER_TAIL = re.compile(r'(?:-(?:v|r|c)\d+[a-z]?)+$')


def fam_root(name):
    """Normalize a task name to its family root (strip version tails, then apply schema family normalization).

    Delegates to `perf_gate.fam_root` so runtime marking and submission gating stay identical.
    """
    try:
        from .perf_gate import fam_root as _pg_fam_root
        return _pg_fam_root(name)
    except Exception:                            # noqa: BLE001
        pass
    base = _VER_TAIL.sub('', name or '')
    try:
        return _xk_mod('schema').family(base)
    except Exception:                            # noqa: BLE001
        base = re.sub(r'(?:-(?:f|s|p|v|r|seed|fold|rep)\d+)+$', '', base)
        return '-'.join('N' if p.isdigit() else p for p in base.split('-'))


def state_path(ws=None):
    return os.path.join(ws or WS, '_xpool', 'perf', 'idle_families.json')


def load(ws=None):
    return _read(state_path(ws))


def save(st, ws=None):
    _write(state_path(ws), st)


@contextmanager
def _writer(ws):
    """Serialize manual and periodic updates, including Hub actions, without queuing ticks."""
    import fcntl
    directory = os.path.dirname(state_path(ws))
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'guard.lock'), 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


def _read(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(p, d):
    if _read(p) == d:
        return
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(d, f, ensure_ascii=False)
    os.replace(tmp, p)


def _in_model_coldstart(a, t, r, age, win):
    """Return True while a large/LLM job is still in its weight-loading or warmup grace window."""
    if age >= VLLM_WARMUP_AGE_S and win >= VLLM_MIN_WINDOW_S:
        return False
    hv = r.get('halving') if isinstance(r.get('halving'), dict) else {}
    if r.get('health_ready') is False or hv.get('health_ready') is False or str(hv.get('stage') or '').lower() in ('loading', 'warmup', 'init'):
        return age < VLLM_WARMUP_AGE_S
    kind = str((t or {}).get('kind') or '').strip().lower()
    caps = (t or {}).get('requires_cap') or ()
    ident = ' '.join([str(a.get('task') or ''), str((t or {}).get('family') or ''), str((t or {}).get('card') or '')])
    is_llm = (kind == 'llm-serve') or ('vllm' in caps) or bool(_LLM_COLDSTART_RE.search(ident))
    gpu_gib = float((t or {}).get('gpu_gib') or 0.0)
    vpeak = r.get('vram_peak_gib')
    vram_unloaded = gpu_gib >= 20.0 and isinstance(vpeak, (int, float)) and vpeak < max(4.0, 0.35 * gpu_gib)
    if is_llm:
        ready_and_serving = (
            (r.get('health_ready') is True or hv.get('health_ready') is True)
            and float(r.get('rate_per_s') or 0.0) > 0.0
            and not vram_unloaded
        )
        if not ready_and_serving:
            return True
    if vram_unloaded and age < VLLM_WARMUP_AGE_S:
        return True
    return False


def io_stalled_info(a, t, hosts, now):
    """Detect whether a running GPU job is blocked on kernel D-state or shared-storage IO rather than idle code."""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    # Never misattribute code-snapshot import or missing-file failures to storage IO stalls.
    if str(a.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE')):
        return None
    r = a.get('receipt') or {}
    busy = r.get('gpu_busy_ratio')
    if busy is not None and float(busy) >= CLEAR_BUSY:
        return None
    win = float(r.get('window_s') or 0.0)
    d_s = float(r.get('d_state_s') or 0.0)
    d_streak = float(r.get('d_state_streak_s') or 0.0)
    d_wchan = str(r.get('d_state_wchan') or '')
    host = str(a.get('host') or str(a.get('slot') or '').split('/')[0])
    hinfo = (hosts or {}).get(host) or {}
    for dz in (hinfo.get('d_zombies') or ()):
        if dz.get('kind') == 'd_state' and dz.get('job') == a.get('task'):
            dz_age = float(dz.get('age_s') or 0.0)
            if dz_age > d_streak:
                d_streak = dz_age
            if dz_age > d_s:
                d_s = dz_age
            if not d_wchan and dz.get('wchan'):
                d_wchan = str(dz.get('wchan'))
    ih = hinfo.get('io_health') if isinstance(hinfo.get('io_health'), dict) else {}
    sip = hinfo.get('shared_io_pause') if isinstance(hinfo.get('shared_io_pause'), dict) else {}
    host_io_stalled = bool(ih.get('stalled') or ih.get('paused') or sip)
    d_state_hit = (d_streak >= IO_STALL_D_STREAK_S) or (d_s >= IO_STALL_D_STREAK_S and (win <= 0 or d_s >= IO_STALL_D_FRAC * win))
    cores = r.get('cpu_cores_avg')
    host_stall_hit = host_io_stalled and busy is not None and float(busy) < IDLE_BUSY and (cores is None or float(cores) < IDLE_CORES)
    if not (d_state_hit or host_stall_hit):
        return None
    return dict(
        host=host,
        d_state_s=round(d_s, 1),
        d_state_streak_s=round(d_streak, 1),
        wchan=d_wchan,
        host_io_stalled=host_io_stalled,
        io_mb_s=ih.get('mb_s') if ih else sip.get('mb_s'),
        io_path=ih.get('path') or sip.get('path') or '',
        io_err=ih.get('err') or sip.get('err') or '',
    )


def io_progress_recent(a, now, win_min=None):
    """Return True if logs, progress files, or checkpoints advanced within the last `win_min` minutes."""
    lim = float(IO_STALL_PROGRESS_MIN if win_min is None else win_min) * 60.0
    r = a.get('receipt') or {}
    for k in ('log_age_s', 'progress_age_s'):
        v = r.get(k)
        if isinstance(v, (int, float)) and v < lim:
            return True
    ck = a.get('ckpt_ts')
    if isinstance(ck, (int, float)) and ck > 0 and now - float(ck) < lim:
        return True
    return False


def _recent_half_p50(a, r, key='recent_gpu_busy_p50', fallback_sm=True):
    """Return median GPU busy ratio over the recent half/steady window (falling back to samples['sm'])."""
    v = r.get(key)
    if isinstance(v, (int, float)):
        return float(v)
    if fallback_sm:
        sm = (a.get('samples') or {}).get('sm') or ()
        vals = [float(x) for x in sm if isinstance(x, (int, float)) and x >= 0]
        if len(vals) >= 4:
            half = sorted(vals[len(vals) // 2:])
            return half[len(half) // 2]
    return None


def _in_ram_preheat(a, t, r, age, now):
    """Skip idle classification during one-shot CPU/RAM preheating before substantial CUDA allocation settles."""
    gpu_gib = float((t or {}).get('gpu_gib') or 0.0)
    vpeak = r.get('vram_peak_gib')
    if gpu_gib >= 4.0 and isinstance(vpeak, (int, float)) and vpeak < COLD_CUDA_VRAM_GIB and age < PREHEAT_MAX_AGE_S:
        return True
    act_ts = r.get('cuda_active_ts')
    if isinstance(act_ts, (int, float)) and act_ts > 0 and now - float(act_ts) < MIN_WINDOW_S:
        return True
    return False


def _in_gpu_startup(a, now, startup_s):
    age = now - float(a.get('started_ts') or now)
    receipt = a.get('receipt') or {}
    return not receipt.get('first_gpu_busy_ts') and (
        age < startup_s or receipt.get('startup_activity') is True
    )


def _startup_window(task, stats):
    family = (stats.get('families') or {}).get(_xk_mod('runstats').fam_key_of(task)) or {}
    p90 = (family.get('gpu_startup_s') or {}).get('p90')
    return max(MIN_AGE_S, p90) if isinstance(p90, (int, float)) and p90 >= 0 else DEFAULT_GPU_STARTUP_S


def _gpu_window(r, minimum=MIN_WINDOW_S):
    """Return attributable utilization and duration. A shared card reading is diagnostic only."""
    if (r.get('gpu_busy_status') not in (None, '', 'ok', 'measured') or r.get('vram_unattributed')
            or r.get('gpu_busy_attributable') is False or r.get('samples') == 0):
        return None
    for prefix in ('steady_', ''):
        busy, win = r.get(prefix + 'gpu_busy_ratio'), r.get(prefix + 'window_s')
        if busy is None or win is None:
            continue
        if not (type(busy) in (int, float) and 0 <= busy <= 1
                and type(win) in (int, float) and math.isfinite(win)):
            return None
        if win >= minimum:
            return busy, win
    return None


def classify(a, t, now, startup_s=0):
    """Classify a running GPU attempt -> 'idle' | 'good' | None (insufficient data or non-GPU job)."""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    r = a.get('receipt') or {}
    measurement = _gpu_window(r)
    if not measurement or not a.get('started_ts'):
        return None
    eff_busy, eff_win = measurement
    rec_p50 = _recent_half_p50(a, r)
    if eff_busy >= CLEAR_BUSY or (rec_p50 is not None and CLEAR_BUSY <= rec_p50 <= 1):
        return 'good'
    cores, granted = r.get('cpu_cores_avg'), float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    age = now - float(a.get('started_ts') or now)
    if (_in_gpu_startup(a, now, startup_s) or _in_model_coldstart(a, t, r, age, eff_win)
            or _in_ram_preheat(a, t, r, age, now)):
        return None
    if rec_p50 is not None and rec_p50 >= IDLE_BUSY:
        return None
    if (age >= MIN_AGE_S and eff_busy < IDLE_BUSY and cores is not None and 0 <= cores < IDLE_CORES
            and granted >= IDLE_GRANTED and float(r.get('cpu_window_s', eff_win) or 0) >= MIN_WINDOW_S):
        return 'idle'
    return None


def over_cores(a, now):
    """Return (avg_cores, granted) when a running job exceeds OVER_FRAC * granted by >= OVER_MIN_EXTRA cores."""
    if a.get('state') != 'running':
        return None
    r = a.get('receipt') or {}
    cores, granted = r.get('cpu_cores_avg'), float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    if cores is None or granted <= 0 or float(r.get('cpu_window_s') or r.get('window_s') or 0) < MIN_WINDOW_S:
        return None
    if now - float(a.get('started_ts') or now) < MIN_AGE_S:
        return None
    if cores > OVER_FRAC * granted and cores - granted >= OVER_MIN_EXTRA:
        return float(cores), granted
    return None


def cpu_bound_gpu(a, t, now):
    """Detect GPU jobs saturating CPU cores while leaving the GPU underutilized (<25%); return evidence dict or None."""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    age = now - float(a.get('started_ts') or now)
    if age < MIN_AGE_S:
        return None
    r = a.get('receipt') or {}
    busy, bwin = r.get('gpu_busy_ratio'), float(r.get('window_s') or 0)
    ss_busy, sswin = r.get('steady_gpu_busy_ratio'), float(r.get('steady_window_s') or 0)
    cutil, cwin = r.get('card_util_avg'), float(r.get('card_util_window_s') or 0)
    if _in_model_coldstart(a, t, r, age, max(bwin, cwin, sswin)) or _in_ram_preheat(a, t, r, age, now):
        return None
    if ss_busy is not None and sswin >= MIN_WINDOW_S:
        util, uwin, stacked = float(ss_busy), sswin, False
    elif busy is not None and bwin >= MIN_WINDOW_S:
        util, uwin, stacked = float(busy), bwin, False
    elif cutil is not None and cwin >= MIN_WINDOW_S:
        util, uwin, stacked = float(cutil), cwin, (int(r.get('card_jobs') or 1) > 1)
    else:
        return None
    rec_p50 = _recent_half_p50(a, r)
    rec_cp50 = _recent_half_p50(a, r, key='recent_card_util_p50', fallback_sm=False)
    if util >= CPU_BOUND_GPU_MAX or (rec_p50 is not None and rec_p50 >= CPU_BOUND_GPU_MAX) or (rec_cp50 is not None and rec_cp50 >= CPU_BOUND_GPU_MAX):
        return None
    cores = r.get('cpu_cores_avg')
    granted = float(r.get('cpu_granted') or (a.get('booked') or {}).get('cpu') or 0)
    cpu_win = float(r.get('cpu_window_s') or r.get('window_s') or cwin or 0)
    if cores is None or granted <= 0 or cpu_win < MIN_WINDOW_S:
        return None
    if float(cores) >= max(CPU_BOUND_MIN_CORES, CPU_BOUND_FRAC * granted):
        return dict(util=util, stacked=stacked, card_jobs=int(r.get('card_jobs') or 1),
                    cores=float(cores), granted=granted, window_s=int(uwin))
    return None


def cuda_ctx_bloat(a, t, now):
    """Detect single-GPU jobs spawning excessive CUDA processes (e.g. DataLoader workers initializing CUDA)."""
    if (a.get('state') != 'running') or not float((t or {}).get('gpu_gib') or 0) > 0:
        return None
    if now - float(a.get('started_ts') or now) < CUDA_BLOAT_MIN_AGE_S:
        return None
    r = a.get('receipt') or {}
    jp = r.get('cuda_procs')
    if isinstance(jp, int) and jp > CUDA_PROCS_MAX:
        return dict(scope='job', procs=jp, card_jobs=int(r.get('card_jobs') or 1), limit=CUDA_PROCS_MAX)
    cp = r.get('card_own_procs')
    cj = max(1, int(r.get('card_jobs') or 1))
    lim = CUDA_PROCS_MAX * cj
    if isinstance(cp, int) and cp > lim:
        return dict(scope='card', procs=cp, card_jobs=cj, limit=lim)
    return None


def _ssh_alias(host):
    h = (host or '').split('/')[0]
    return SSH_ALIAS.get(h, h)


def pyspy_dump(slot, attempt_task, timeout=40):
    """Best-effort py-spy stack dump (top 20 lines) for the highest-CPU process matching XK_ATTEMPT."""
    alias = _ssh_alias(slot)
    pys = ' '.join(PYSPY_CANDIDATES)
    marker = shlex.quote(f'XK_ATTEMPT={attempt_task}')
    remote = (f'P=""; best=-1; for p in $(ls /proc | grep -E "^[0-9]+$"); do '
              f'grep -Fqxz -- {marker} /proc/$p/environ 2>/dev/null || continue; '
              f'c=$(ps -o pcpu= -p $p 2>/dev/null | tr -d " " | cut -d. -f1); [ -n "$c" ] && [ "$c" -gt "$best" ] && best=$c && P=$p; done; '
              f'[ -z "$P" ] && exit 0; for s in {pys}; do s=$(eval echo $s); x=$(command -v $s 2>/dev/null || ([ -x "$s" ] && echo $s)); '
              f'[ -n "$x" ] && {{ timeout 20 $x dump --pid $P 2>&1 | head -25; exit 0; }}; done')
    runner = _xk_mod('remote_exec')
    cmd = (['bash', '-c', remote] if alias is None else
           runner.ssh_argv(alias, remote, max(1, timeout - 8), options=('-n',)))
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:                            # noqa: BLE001
        return ''
    keep = [ln for ln in out.splitlines() if ln.strip() and not ln.startswith(('Process ', 'Python v'))]
    return '\n'.join(keep[:20])


def _log_op(text, ws=None):
    """Operations-log entry through the pluggable audit hook (`ws` kept for call-site compatibility)."""
    _hooks().audit_log('gpu_idle_guard', text)


def _hooks():
    from ..kernel import hooks
    return hooks


def _post(line, text, kind='job', **meta):
    """Per-line alert through the pluggable notify hook (default sink for tick() when no `post` is given)."""
    return _hooks().notify(kind, text, line=line, **meta)


def _hub_family(family, action, reason=None, kind=None):
    """Leave operator and breaker holds alone. None means the guard no longer owns the hold."""
    try:
        xctl = _xk_mod('xctl')
        current = xctl.post('/v1/family', {'action': 'list'}, actor='gpu_idle_guard')['holds'].get(family)
        if action == 'hold' and current is not None:
            return False
        if action == 'resume' and (not current or current.get('kind') != 'perf'
                                   or not str(current.get('reason')).startswith('gpu_idle_guard:')):
            return None
        body = dict(family=family, action=action, expected={"hold": current})
        if reason:
            body['reason'] = reason
        if kind:
            body['kind'] = kind
        result = xctl.post('/v1/family', body, actor='gpu_idle_guard')
        return bool(result.get('held' if action == 'hold' else 'resumed'))
    except Exception:                            # noqa: BLE001
        return False


def short_done_idle(atts, tasks, now):
    """Catch short completed GPU batches (>=3 jobs in 1h averaging <25% busy and max <50%) that finish before live checks."""
    by_root = {}
    for a in atts.values():
        if a.get('state') != 'done':
            continue
        tname = a.get('task') or ''
        t = tasks.get(tname) or {}
        if float(t.get('gpu_gib') or 0) <= 0:
            continue
        fin = float(a.get('finished_ts') or 0)
        if fin <= 0 or not 0 <= now - fin <= SHORT_DONE_WINDOW_S:
            continue
        r = a.get('receipt') or {}
        if r.get('startup_activity') is True and not r.get('first_gpu_busy_ts'):
            continue
        measurement = _gpu_window(r, SHORT_DONE_MIN_WIN_S)
        if not measurement:
            continue
        busy, win = measurement
        age = fin - float(a.get('started_ts') or fin)
        if age <= 0 or _in_model_coldstart(a, t, r, age, win):
            continue
        if float(r.get('d_state_streak_s') or 0) >= IO_STALL_D_STREAK_S or float(r.get('d_state_s') or 0) >= max(60.0, IO_STALL_D_FRAC * win):
            continue
        root = fam_root(tname)
        slot_map = by_root.setdefault(root, {})
        prev = slot_map.get(tname)
        if prev is None or fin > prev['fin']:
            slot_map[tname] = dict(task=tname, slot=a.get('slot'), busy=float(busy), cores=r.get('cpu_cores_avg'),
                                   granted=r.get('cpu_granted'), window_s=win, fin=fin,
                                   line=t.get('line') or a.get('line') or '', card=t.get('card') or '',
                                   family=t.get('family') or a.get('family') or '')
    out = {}
    for root, tmap in by_root.items():
        if len(tmap) < SHORT_DONE_MIN_N:
            continue
        rows = sorted(tmap.values(), key=lambda x: x['fin'])
        avg_busy = sum(x['busy'] for x in rows) / len(rows)
        if avg_busy < SHORT_DONE_BUSY_MAX and max(x['busy'] for x in rows) < CLEAR_BUSY:
            out[root] = dict(avg_busy=avg_busy, n=len(rows), rows=rows,
                             line=rows[-1]['line'], card=rows[-1]['card'], family=rows[-1]['family'])
    return out


def tick(snap=None, ws=None, now=None, post=None, dump=pyspy_dump, dry=False, hold_fn=None, startup_stats=None):
    """Run one guard cycle: mark idle families, detect short-batch waste, hold pending siblings, alert, and auto-clear."""
    out = dict(marked=[], cleared=[], alerted=[], over=[], cpu_bound=[], cuda_bloat=[], short_idle=[], held=[], resumed=[], io_stall=[])
    with (nullcontext(True) if dry else _writer(ws)) as acquired:
        if not acquired:
            return dict(out, skipped='guard busy')
        return _tick(out, snap, ws, now, post, dump, dry, hold_fn, startup_stats)


def _tick(out, snap, ws, now, post, dump, dry, hold_fn, startup_stats):
    ws, now = ws or WS, now or time.time()
    if snap is None:
        snap = _xk_mod('xctl').get('/v1/snapshot')
    if post is None:
        post = _post
    tasks, atts, hosts = snap.get('tasks') or {}, snap.get('attempts') or {}, snap.get('hosts') or {}
    if startup_stats is None:
        try:
            startup_stats = _xk_mod('runstats', ws).load_stats(remote='local')
        except (ImportError, OSError, ValueError):
            startup_stats = {}
    st = load(ws)
    good, severe, idle = {}, {}, []
    perf_dir = os.path.dirname(state_path(ws))
    over_path = os.path.join(perf_dir, 'cpu_over_alerts.json')
    bound_path = os.path.join(perf_dir, 'cpu_bound_alerts.json')
    bloat_path = os.path.join(perf_dir, 'cuda_bloat_alerts.json')
    io_path = os.path.join(perf_dir, 'io_stall_alerts.json')
    holds_path = os.path.join(perf_dir, 'perf_auto_holds.json')
    iop_path = os.path.join(perf_dir, 'io_prev_samples.json')
    io_prev, io_cur = _read(iop_path), {}  # Consecutive IO-stall hits per task; tasks not hit this tick reset automatically
    over_seen, bound_seen, bloat_seen, io_seen, auto_holds = (
        _read(over_path), _read(bound_path), _read(bloat_path), _read(io_path), _read(holds_path)
    )

    def _note_severe(root, tname, why, line):
        family = tasks[tname].get('family') or root
        sv = severe.setdefault((root, family, line or ''), dict(tasks=set(), reasons=set()))
        sv['tasks'].add(tname)
        sv['reasons'].add(why)

    code_fail_tasks = {
        a.get('task') for a in atts.values()
        if a.get('state') == 'failed' and str(a.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE'))
    }
    for a in atts.values():
        if a.get('state') != 'running' or not isinstance(a.get('receipt'), dict):
            continue
        host = a.get('host') or str(a.get('slot') or '').split('/')[0]
        if (('hosts' in snap and host not in hosts) or (hosts.get(host) or {}).get('stale')
                or a.get('draining') or a.get('stopping')):
            continue
        t = tasks.get(a.get('task')) or {}
        line = t.get('line') or a.get('line')
        ov = over_cores(a, now)
        if ov and line:
            oroot = fam_root(a.get('task'))
            if now - float(over_seen.get(oroot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                stack = '' if dry else dump(a.get('slot'), a.get('task'))
                txt = (f'[CPU_OVER_CORES] {a.get("task")} ({a.get("slot")}, running {round((now - float(a.get("started_ts") or now)) / 60)}m): '
                       f'avg {ov[0]:.1f} cores vs granted {ov[1]:g} (>{OVER_FRAC:g}x). Excess threads starve co-located jobs; '
                       f'common causes are setting OMP/MKL env vars after importing torch/numpy, ProcessPool workers spawning full thread pools, or libgomp spin-wait. '
                       f'Fix: set OMP_NUM_THREADS/MKL_NUM_THREADS before imports, call torch.set_num_threads(1) in workers, '
                       f'optionally set OMP_WAIT_POLICY=PASSIVE, or request accurate --cpu.'
                       + (f'\npy-spy (highest-CPU process):\n{stack}' if stack else ''))
                if not dry:
                    post(line, txt, dedup=f'cpu-over:{oroot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    over_seen[oroot] = round(now)
                out['over'].append(oroot)
        if not t.get('gpu_gib') or a.get('task') in code_fail_tasks:
            continue
        startup_s = _startup_window(dict(t, id=t.get('id') or a.get('task')), startup_stats)
        startup = _in_gpu_startup(a, now, startup_s)
        ios = io_stalled_info(a, t, hosts, now)
        measurement = _gpu_window(a['receipt'])
        cb = None if startup else cpu_bound_gpu(a, t, now)
        if cb and line:
            broot = fam_root(a.get('task'))
            if measurement and not ios:
                _note_severe(broot, a.get('task'), f'cpu_bound({cb["util"]:.0%})', line)
            if now - float(bound_seen.get(broot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                stack = '' if dry else dump(a.get('slot'), a.get('task'))
                where = (f'card busy avg {cb["util"]:.1%} ({cb["card_jobs"]} jobs on card, per-job upper bound <={cb["util"]:.1%})'
                         if cb['stacked'] else f'GPU busy {cb["util"]:.1%}')
                txt = (f'[GPU_WAITING_ON_CPU] {a.get("task")} ({a.get("slot")}, running {round((now - float(a.get("started_ts") or now)) / 60)}m): '
                       f'{where}, while CPU averages {cb["cores"]:.1f}/{cb["granted"]:g} cores (window {cb["window_s"]}s). '
                       f'High-CPU / low-GPU jobs waste GPU capacity and starve sibling cards. '
                       f'Fix: (1) move heavy decoding/preprocessing (e.g. PNG/video) to a CPU-only pre-decode stage or GPU hardware decode; '
                       f'(2) for LLM+sandbox workloads, increase inference concurrency or decouple sandbox execution onto CPU slots / shared vLLM.'
                       + (f'\npy-spy (highest-CPU process):\n{stack}' if stack else ''))
                if not dry:
                    post(line, txt, dedup=f'cpu-bound:{broot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    bound_seen[broot] = round(now)
                out['cpu_bound'].append(broot)
        bl = cuda_ctx_bloat(a, t, now)
        if bl and line:
            bl_root = fam_root(a.get('task'))
            age = now - float(a.get('started_ts') or now)
            if (bl['scope'] == 'job' and bl['procs'] >= CUDA_HOLD_PROCS and not ios and not startup
                    and measurement and measurement[0] < CPU_BOUND_GPU_MAX and age >= MIN_AGE_S
                    and not _in_model_coldstart(a, t, a['receipt'], age, measurement[1])
                    and not _in_ram_preheat(a, t, a['receipt'], age, now)):
                _note_severe(bl_root, a.get('task'), f'cuda_bloat({bl["procs"]})', line)
            kroot = bl_root if bl['scope'] == 'job' else f'{a.get("slot")}:{bl_root}'
            if now - float(bloat_seen.get(kroot) or 0) >= ALERT_COOLDOWN_MIN * 60:
                who = (f'job spawned {bl["procs"]} CUDA processes (expected <={bl["limit"]} for single-GPU job)'
                       if bl['scope'] == 'job' else
                       f'card {a.get("slot")} has {bl["procs"]} CUDA processes across {bl["card_jobs"]} managed jobs (expected <={bl["limit"]})')
                txt = (f'[CUDA_CTX_BLOAT] {a.get("task")} ({a.get("slot")}): {who}. '
                       f'Each extra process consumes 0.5-1 GiB VRAM and causes heavy context contention. '
                       f'Common bug: DataLoader workers touching CUDA (initializing CUDA before fork or calling .cuda() in Dataset.__getitem__). '
                       f'Fix: keep workers strictly CPU-only (use pin_memory=True and move tensors to GPU in the main process) and avoid CUDA init before fork.')
                if not dry:
                    post(line, txt, dedup=f'cuda-bloat:{kroot}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    bloat_seen[kroot] = round(now)
                out['cuda_bloat'].append(bl_root)
        if ios and io_progress_recent(a, now):
            continue  # Recent log/progress advancement: healthy job, do not flag IO stall or idle
        # Track consecutive IO-stall samples per task in io_prev_samples.json.
        _ipk = str(a.get('task'))
        if ios:
            io_cur[_ipk] = int(io_prev.get(_ipk) or 0) + 1
        if ios and io_cur[_ipk] < IO_STALL_CONSECUTIVE:
            continue  # First hit only records a sample; alert only on consecutive hits (never falls through to classify)
        if ios:
            iroot = fam_root(a.get('task'))
            out['io_stall'].append(iroot)
            ikey = f'{ios["host"]}:{iroot}'
            if line and now - float(io_seen.get(ikey) or 0) >= ALERT_COOLDOWN_MIN * 60:
                d_desc = (f'process stuck in kernel D-state for {round(ios["d_state_streak_s"] / 60, 1)}m'
                          + (f' (wchan={ios["wchan"]})' if ios['wchan'] else '')) if ios['d_state_streak_s'] >= IO_STALL_D_STREAK_S else ''
                nas_desc = (f'host {ios["host"]} shared-storage probe unhealthy ({ios["io_path"] or "NAS"}: {ios["io_mb_s"]} MB/s'
                            f'{(", " + ios["io_err"]) if ios["io_err"] else ""})') if ios['host_io_stalled'] else ''
                detail = '; '.join(x for x in (d_desc, nas_desc) if x) or 'kernel IO wait'
                txt = (f'[IO_STALL] {a.get("task")} ({a.get("slot")}, running {round((now - float(a.get("started_ts") or now)) / 60)}m): '
                       f'{detail}. GPU 0% is caused by storage/NAS IO blocking; NOT marked as code idle, no perf_receipt gate added for {iroot}, and pending siblings NOT held. '
                       f'No log/progress movement in the last {int(IO_STALL_PROGRESS_MIN)}m; inspect logs before deciding whether to migrate.')
                if not dry:
                    post(line, txt, dedup=f'io-stall:{ikey}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                    io_seen[ikey] = round(now)
                    _log_op(f'IO stall excluded from idle mark for {iroot}: {a.get("task")} @{a.get("slot")} ({detail})', ws)
            continue
        c = classify(a, t, now, startup_s)
        if not c:
            continue
        root = fam_root(a.get('task'))
        busy, win = measurement
        if c == 'good':
            if busy < CLEAR_BUSY:
                busy = _recent_half_p50(a, a['receipt'])
            good.setdefault(root, {})[t.get('family') or root, line or ''] = (a['task'], busy, win)
            continue
        idle.append((root, a, t, line, busy, win))

    # A healthy sibling wins regardless of snapshot order. Avoid marking and clearing on every tick.
    for root, a, t, line, busy, win in idle:
        if root in good:
            continue
        r = a['receipt']
        _note_severe(root, a.get('task'), f'idle({busy:.0%})', line)
        e = st.get(root)
        ev = dict(task=a.get('task'), slot=a.get('slot'), gpu_busy=busy, cores=r.get('cpu_cores_avg'),
                  granted=r.get('cpu_granted'), window_s=win, ts=round(now))
        if not e:
            e = st[root] = dict(line=t.get('line') or '', card=t.get('card') or '', family=a.get('family') or t.get('family') or '',
                                first_ts=round(now), last_alert_ts=0, evidence=[])
            out['marked'].append(root)
            if not dry:
                _log_op(f'Marked GPU family idle {root}: {ev["task"]} @{ev["slot"]} gpu_busy={ev["gpu_busy"]}, '
                        f'cpu={ev["cores"]}/{ev["granted"]}', ws)
        e['evidence'] = ([x for x in e.get('evidence', []) if x.get('task') != ev['task']] + [ev])[-5:]
        e['last_seen_ts'] = round(now)
        if now - float(e.get('last_alert_ts') or 0) >= ALERT_COOLDOWN_MIN * 60 and e.get('line'):
            stack = '' if dry else dump(a.get('slot'), a.get('task'))
            txt = (f'[GPU_IDLE] {ev["task"]} ({ev["slot"]}, running {round((now - float(a.get("started_ts") or now)) / 60)}m): '
                   f'GPU busy {ev["gpu_busy"]:.1%}, avg {ev["cores"]}/{ev["granted"]} cores (window {int(ev["window_s"] or 0)}s). '
                   f'The idle mark for {root} clears when a running job reaches {CLEAR_BUSY:.0%} GPU busy. '
                   f'Common causes: single-threaded decode/preprocessing, unvectorized numpy loops, DataLoader num_workers=0, or serial inference requests.'
                   + (f'\npy-spy (highest-CPU process):\n{stack}' if stack else ''))
            if not dry:
                post(e['line'], txt, dedup=f'gpu-idle:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                e['last_alert_ts'] = round(now)
            out['alerted'].append(root)

    # Catch short-running completed GPU batches that finished before live idle checks.
    for root, info in short_done_idle(atts, tasks, now).items():
        if root in good:
            continue
        out['short_idle'].append(root)
        for row in info['rows']:
            _note_severe(root, row['task'], f'short_idle(avg={info["avg_busy"]:.0%},n={info["n"]})', row['line'])
        e = st.get(root)
        last = info['rows'][-1]
        ev = dict(task=last['task'], slot=last['slot'], gpu_busy=round(info['avg_busy'], 4), cores=last['cores'],
                  granted=last['granted'], window_s=last['window_s'], ts=round(now), batch_n=info['n'])
        if not e:
            e = st[root] = dict(line=info['line'], card=info['card'], family=info['family'],
                                first_ts=round(now), last_alert_ts=0, evidence=[])
            out['marked'].append(root)
            if not dry:
                _log_op(f'Marked short-batch GPU family idle {root}: {info["n"]} jobs in 1h averaged {info["avg_busy"]:.1%} busy (e.g. {last["task"]})', ws)
        e['evidence'] = ([x for x in e.get('evidence', []) if x.get('task') != ev['task']] + [ev])[-5:]
        e['last_seen_ts'] = round(now)
        if now - float(e.get('last_alert_ts') or 0) >= ALERT_COOLDOWN_MIN * 60 and e.get('line'):
            names = ', '.join(x['task'] for x in info['rows'][-3:])
            txt = (f'[SHORT_BATCH_GPU_IDLE] family {root}: {info["n"]} completed GPU jobs in the last hour averaged {info["avg_busy"]:.1%} GPU busy '
                   f'(e.g. {names}). Individual runs finished too quickly for live checks, but the batch underutilized GPUs. '
                   f'Marked family idle; pack multiple small runs per process (`# packed=8-16`) or preload/share data before resubmitting.')
            if not dry:
                post(e['line'], txt, dedup=f'gpu-short-idle:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')
                e['last_alert_ts'] = round(now)
            out['alerted'].append(root)

    # Hub holds apply to a whole family. Skip mixed queues that would also block CPU or unrelated work.
    pending_fams = {}
    for tname, t in tasks.items():
        if severe and t.get('state') == 'pending':
            root = fam_root(tname)
            scope = (root, t.get('line') or '') if float(t.get('gpu_gib') or 0) > 0 else None
            pending_fams.setdefault(t.get('family') or root, set()).add(scope)
    hf = hold_fn or _hub_family
    for (root, fam, line), sv in severe.items():
        if root in good or len(sv['tasks']) < AUTO_HOLD_MIN_TASKS:
            continue
        if not fam or pending_fams.get(fam) != {(root, line)}:
            continue
        if fam in auto_holds.get(root, {}).get('families', []):
            continue
        why_s = ', '.join(sorted(sv['reasons']))
        hreason = f'gpu_idle_guard: {why_s} ({len(sv["tasks"])} tasks in {root})'
        if not dry and not hf(fam, 'hold', reason=hreason, kind='perf'):
            continue
        out['held'].append(fam)
        if not dry:
            rec = auto_holds.setdefault(root, dict(families=[], reasons=[]))
            rec['families'].append(fam)
            rec.setdefault('lines', {})[fam] = line
            rec['reasons'] = sorted(set(rec.get('reasons') or []) | sv['reasons'])
            rec['since'] = round(now)
            _log_op(f'Auto-held pending siblings for {root} -> family hold {fam} ({hreason}; running jobs untouched)', ws)
            if line:
                post(line,
                     f'[AUTO_HOLD] family {root} has {len(sv["tasks"])} distinct severely inefficient GPU jobs ({why_s}). '
                     f'Held pending siblings in {fam}. Running jobs are unchanged. '
                     f'Fix the pipeline then run `xctl family resume <family>`, or submit a fixed job achieving GPU busy >= {CLEAR_BUSY:.0%} to auto-resume.',
                     dedup=f'perf-hold:{root}', cooldown_min=ALERT_COOLDOWN_MIN, kind='job')

    for seen in (over_seen, bound_seen, bloat_seen, io_seen):
        for k in [k for k, v in seen.items() if now - float(v) > 7 * 86400]:
            seen.pop(k, None)
    for root, healthy in good.items():
        task, busy, win = next(iter(healthy.values()))
        if root in st:
            e = st.pop(root)
            out['cleared'].append(root)
            if not dry:
                _log_op(f'Cleared idle GPU mark for {root}: {task} measured gpu_busy={busy:.1%} (window {int(win or 0)}s) >= {CLEAR_BUSY:.0%}; '
                        f'marked since {time.strftime("%m-%d %H:%M", time.localtime(e.get("first_ts") or now))}', ws)
        if root in auto_holds:
            rec = auto_holds[root]
            retry = []
            for fam in rec.get('families') or []:
                # Older guard records tracked just the root and family names.
                line = rec.get('lines', {}).get(fam)
                if line is not None and (fam, line) not in healthy:
                    retry.append(fam)
                    continue
                if line is not None:
                    task, busy, win = healthy[fam, line]
                ok = True if dry else hf(fam, 'resume')
                if ok:
                    out['resumed'].append(fam)
                    if not dry:
                        _log_op(f'Auto-resumed {fam} ({task} busy {busy:.1%})', ws)
                elif ok is False:
                    retry.append(fam)
            if retry:
                rec['families'] = retry
            else:
                auto_holds.pop(root)
    if not dry:
        save(st, ws)
        _write(over_path, over_seen)
        _write(bound_path, bound_seen)
        _write(bloat_path, bloat_seen)
        _write(io_path, io_seen)
        _write(iop_path, io_cur)
        _write(holds_path, auto_holds)
    return out


def main(argv):
    dry = '--dry-run' in argv
    args = [a for a in argv[1:] if a != '--dry-run']
    cmd = args[0] if args else 'tick'
    if cmd == 'list':
        print(json.dumps(load(), ensure_ascii=False, indent=1))
    elif cmd == 'clear' and len(args) > 1:
        if dry:
            print('would clear' if args[1] in load() else 'not marked')
            return 0
        with _writer(WS) as acquired:
            if not acquired:
                print('guard busy', file=sys.stderr)
                return 1
            st = load()
            print('cleared' if st.pop(args[1], None) else 'not marked')
            save(st)
            _log_op(f'Manually cleared idle GPU mark for {args[1]}', WS)
    else:
        print(json.dumps(tick(dry=dry), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
