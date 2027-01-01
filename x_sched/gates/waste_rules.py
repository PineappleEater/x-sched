"""Whether a job wastes its GPU, or takes more CPU cores than it was given. gpu_idle_guard.py does something about it."""
import math
import os
import re

from .directives import fam_root

MIN_WINDOW_S, MIN_AGE_S = 180, 240       # nothing is said about a job that is younger or was measured for less time
GOOD_BUSY = 0.5                          # from here on, a job uses its GPU well
# An idle GPU: a job with many cores that uses neither them nor the GPU, for example because one thread reads all the data
IDLE_BUSY, IDLE_CORES, IDLE_GRANTED = 0.15, 2.0, 8.0
# A GPU that waits for the CPU: the job works on most of its cores
CPU_BOUND_GPU_MAX, CPU_BOUND_FRAC, CPU_BOUND_MIN_CORES = 0.25, 0.7, 4.0
# Too many cores: it has more threads than it asked for
OVER_FRAC, OVER_MIN_EXTRA = 1.2, 2.0
# Too many processes on a GPU: mostly the workers of a DataLoader, each with a CUDA context of its own
CUDA_PROCS_MAX, CUDA_HOLD_PROCS, CUDA_BLOAT_MIN_AGE_S = 4, 8, 120
# Short jobs that are over before the guard sees them: three in an hour that hardly used the GPU
SHORT_DONE_MIN_N, SHORT_DONE_BUSY_MAX, SHORT_DONE_WINDOW_S, SHORT_DONE_MIN_WIN_S = 3, 0.25, 3600, 30
# Storage that hangs: a process that the kernel does not let go on, and no news from the job for some minutes
IO_STALL_D_STREAK_S, IO_STALL_D_FRAC = 120.0, 0.35
IO_STALL_PROGRESS_MIN = float(os.environ.get('XK_IO_STALL_PROGRESS_MIN', '10'))
# The weights of a large model take minutes to load. Meanwhile the GPU has nothing to do
MODEL_LOADS_S, MODEL_LOADED_WINDOW_S = 900, 600
GPU_STARTUP_S = 600                      # if nothing is known about the family
_LLM = re.compile(r'\b(vllm|sglang|llm[-_]?serve|nemotron|qwen|llama|deepseek|mistral|mixtral|gemma|baichuan|internlm)\b', re.I)


def _is_number(v):
    return isinstance(v, (int, float))


def gpu_load(receipt, minimum_s=MIN_WINDOW_S):
    """(how busy the GPU was, for how many seconds), or None if that is not known of this job alone: other jobs may use the same GPU."""
    r = receipt
    if r.get('gpu_busy_status') not in (None, '', 'ok', 'measured') or r.get('vram_unattributed') or r.get('gpu_busy_attributable') is False or r.get('samples') == 0:
        return None
    for busy, window in ((r.get(part + 'gpu_busy_ratio'), r.get(part + 'window_s')) for part in ('steady_', '')):
        if busy is None or window is None:
            continue
        if not (type(busy) in (int, float) and 0 <= busy <= 1 and type(window) in (int, float) and math.isfinite(window)):
            return None
        if window >= minimum_s:
            return busy, window
    return None


def startup_s(family_stats):
    """How long the jobs of a family take until they use the GPU for the first time."""
    p90 = (family_stats.get('gpu_startup_s') or {}).get('p90')
    return max(MIN_AGE_S, p90) if _is_number(p90) and p90 >= 0 else GPU_STARTUP_S


class Usage:
    """How one run of a job uses what it has, by what its node had measured at the time `now`."""

    def __init__(self, attempt, task, now, startup_s=0):
        self.attempt, self.task, self.now = attempt, task, now
        self.receipt = attempt.get('receipt') or {}
        self.age = now - float(attempt.get('started_ts') or now)
        self.gpu_gib = float(task.get('gpu_gib') or 0)
        self.cores = self.receipt.get('cpu_cores_avg')
        self.granted = float(self.receipt.get('cpu_granted') or (attempt.get('booked') or {}).get('cpu') or 0)
        self.load = gpu_load(self.receipt)
        self.starts = not self.receipt.get('first_gpu_busy_ts') and (self.age < startup_s or self.receipt.get('startup_activity') is True)

    def _recent(self):
        """How busy the GPU was lately. Older agents send only the samples."""
        if _is_number(median := self.receipt.get('recent_gpu_busy_p50')):
            return float(median)
        samples = [float(x) for x in (self.attempt.get('samples') or {}).get('sm') or () if _is_number(x) and x >= 0]
        latest = sorted(samples[len(samples) // 2:])
        return latest[len(latest) // 2] if len(samples) >= 4 else None

    def _model_loads(self, window):
        """A model may still be loading: the job says so, or it looks like a language model that does not answer yet, or has little in the GPU's memory."""
        if self.age >= MODEL_LOADS_S and window >= MODEL_LOADED_WINDOW_S:
            return False
        r, more = self.receipt, self.receipt.get('halving')
        more = more if isinstance(more, dict) else {}
        if r.get('health_ready') is False or more.get('health_ready') is False or str(more.get('stage') or '').lower() in ('loading', 'warmup', 'init'):
            return self.age < MODEL_LOADS_S
        peak = r.get('vram_peak_gib')
        unloaded = self.gpu_gib >= 20 and _is_number(peak) and peak < max(4.0, 0.35 * self.gpu_gib)
        answers = (r.get('health_ready') is True or more.get('health_ready') is True) and float(r.get('rate_per_s') or 0) > 0 and not unloaded
        names = ' '.join(str(x or '') for x in (self.attempt.get('task'), self.task.get('family'), self.task.get('card')))
        is_llm = str(self.task.get('kind') or '').strip().lower() == 'llm-serve' or 'vllm' in (self.task.get('requires_cap') or ()) or _LLM.search(names)
        return bool(is_llm and not answers) or unloaded and self.age < MODEL_LOADS_S

    def _data_loads(self):
        """It has hardly any GPU memory yet, or got it just now, because it first reads its data into the main memory."""
        peak, since = self.receipt.get('vram_peak_gib'), self.receipt.get('cuda_active_ts')
        return self.gpu_gib >= 4 and _is_number(peak) and peak < 1.5 and self.age < MODEL_LOADS_S or _is_number(since) and since > 0 and self.now - since < MIN_WINDOW_S

    def verdict(self):
        """'good' or 'idle' for a job with a GPU, and None if it is in between, or too early to say."""
        if self.gpu_gib <= 0 or not self.load or not self.attempt.get('started_ts'):
            return None
        (busy, window), recent = self.load, self._recent()
        if busy >= GOOD_BUSY or recent is not None and GOOD_BUSY <= recent <= 1:
            return 'good'
        if recent is not None and recent >= IDLE_BUSY or self.starts or self._model_loads(window) or self._data_loads():
            return None
        idle = (busy < IDLE_BUSY and self.age >= MIN_AGE_S and self.cores is not None and 0 <= self.cores < IDLE_CORES and self.granted >= IDLE_GRANTED
                and float(self.receipt.get('cpu_window_s', window) or 0) >= MIN_WINDOW_S)
        return 'idle' if idle else None

    def good_load(self):
        """How busy a GPU is that is in good use: on average, or lately if it was idle at first."""
        return self.load[0] if self.load[0] >= GOOD_BUSY else self._recent()

    def too_many_cores(self):
        r = self.receipt
        if self.cores is None or self.granted <= 0 or self.age < MIN_AGE_S or float(r.get('cpu_window_s') or r.get('window_s') or 0) < MIN_WINDOW_S:
            return False
        return self.cores > OVER_FRAC * self.granted and self.cores - self.granted >= OVER_MIN_EXTRA

    def waits_for_cpu(self):
        """{'util', 'stacked', 'card_jobs', 'window_s'} if the GPU has little to do while the job is busy on the CPU. `stacked`: all jobs on this GPU together."""
        if self.starts or self.age < MIN_AGE_S:
            return None
        r, jobs = self.receipt, int(self.receipt.get('card_jobs') or 1)
        measured = [(r.get(ratio), float(r.get(window) or 0), whole_card) for ratio, window, whole_card in (
            ('steady_gpu_busy_ratio', 'steady_window_s', False), ('gpu_busy_ratio', 'window_s', False), ('card_util_avg', 'card_util_window_s', True))]
        if self._model_loads(max(window for _, window, _ in measured)) or self._data_loads():
            return None
        util, window, whole_card = next((m for m in measured if m[0] is not None and m[1] >= MIN_WINDOW_S), (None, 0, False))
        lately = [x for x in (self._recent(), r.get('recent_card_util_p50')) if _is_number(x)]
        if util is None or max(float(util), *lately, 0.0) >= CPU_BOUND_GPU_MAX or self.cores is None or self.granted <= 0:
            return None
        if float(r.get('cpu_window_s') or r.get('window_s') or measured[2][1]) < MIN_WINDOW_S or self.cores < max(CPU_BOUND_MIN_CORES, CPU_BOUND_FRAC * self.granted):
            return None
        return dict(util=float(util), stacked=whole_card and jobs > 1, card_jobs=jobs, window_s=int(window))

    def many_cuda_processes(self):
        """{'scope': 'job' or 'card', 'procs', 'card_jobs', 'limit'} if more processes use the GPU than a job needs."""
        if self.age < CUDA_BLOAT_MIN_AGE_S:
            return None
        own, on_card, jobs = self.receipt.get('cuda_procs'), self.receipt.get('card_own_procs'), int(self.receipt.get('card_jobs') or 1)
        if isinstance(own, int) and own > CUDA_PROCS_MAX:
            return dict(scope='job', procs=own, card_jobs=jobs, limit=CUDA_PROCS_MAX)
        if isinstance(on_card, int) and on_card > CUDA_PROCS_MAX * max(1, jobs):
            return dict(scope='card', procs=on_card, card_jobs=max(1, jobs), limit=CUDA_PROCS_MAX * max(1, jobs))
        return None

    def processes_slow_it_down(self, found):
        """Whether so many processes, in `found`, are the reason for a GPU that has little to do."""
        return (found['scope'] == 'job' and found['procs'] >= CUDA_HOLD_PROCS and self.load is not None and self.load[0] < CPU_BOUND_GPU_MAX and not self.starts
                and self.age >= MIN_AGE_S and not self._model_loads(self.load[1]) and not self._data_loads())

    def waits_for_storage(self, host, seen):
        """Evidence if the job hangs because storage does not answer, in which case its code is not at fault. `seen` is what `host` says about itself."""
        r, busy = self.receipt, self.receipt.get('gpu_busy_ratio')
        if busy is not None and float(busy) >= GOOD_BUSY or str(self.attempt.get('reason') or '').startswith(('IMPORT_ERR', 'CODE_MISSING_FILE')):
            return None
        hung = [z for z in seen.get('d_zombies') or () if z.get('kind') == 'd_state' and z.get('job') == self.attempt.get('task')]
        total, streak = (max(float(r.get(key) or 0), *(float(z.get('age_s') or 0) for z in hung), 0.0) for key in ('d_state_s', 'd_state_streak_s'))
        health, pause = (seen.get(key) if isinstance(seen.get(key), dict) else {} for key in ('io_health', 'shared_io_pause'))
        window, slow_host = float(r.get('window_s') or 0), bool(health.get('stalled') or health.get('paused') or pause)
        hangs = streak >= IO_STALL_D_STREAK_S or total >= max(IO_STALL_D_STREAK_S, IO_STALL_D_FRAC * window)
        if not hangs and not (slow_host and busy is not None and float(busy) < IDLE_BUSY and (self.cores is None or float(self.cores) < IDLE_CORES)):
            return None
        return dict(host=host, d_state_streak_s=round(streak, 1), wchan=str(r.get('d_state_wchan') or next((z['wchan'] for z in hung if z.get('wchan')), '')), host_io_stalled=slow_host,
                    io_mb_s=health.get('mb_s') if health else pause.get('mb_s'), io_path=health.get('path') or pause.get('path') or '', io_err=health.get('err') or pause.get('err') or '')

    def has_news(self):
        """Whether its log, progress file or checkpoint has changed within the last minutes."""
        ages = [self.receipt.get('log_age_s'), self.receipt.get('progress_age_s')]
        if _is_number(saved := self.attempt.get('ckpt_ts')) and saved > 0:
            ages.append(self.now - saved)
        return any(_is_number(age) and age < IO_STALL_PROGRESS_MIN * 60 for age in ages)


def _short_run(attempt, task, now):
    """What counts of a job with a GPU that has ended within the last hour, or None if nothing can be said against it."""
    ended = float(attempt.get('finished_ts') or 0)
    if attempt.get('state') != 'done' or ended <= 0 or not 0 <= now - ended <= SHORT_DONE_WINDOW_S:
        return None
    use = Usage(attempt, task, ended)
    r, load = use.receipt, gpu_load(use.receipt, SHORT_DONE_MIN_WIN_S)
    if use.gpu_gib <= 0 or use.age <= 0 or use.starts or not load or use._model_loads(load[1]):
        return None
    if float(r.get('d_state_streak_s') or 0) >= IO_STALL_D_STREAK_S or float(r.get('d_state_s') or 0) >= max(60.0, IO_STALL_D_FRAC * load[1]):
        return None
    return dict(task=attempt.get('task') or '', slot=attempt.get('slot'), busy=float(load[0]), cores=use.cores, granted=r.get('cpu_granted'), window_s=load[1], fin=ended,
                line=task.get('line') or attempt.get('line') or '', card=task.get('card') or '', family=task.get('family') or attempt.get('family') or '')


def short_idle_batches(attempts, tasks, now):
    """{family root: {'avg_busy', 'n', 'rows'}} for families whose short jobs hardly used the GPU. They are over before anybody could look at them."""
    families = {}
    for attempt in attempts.values():
        name = attempt.get('task') or ''
        if row := _short_run(attempt, tasks.get(name) or {}, now):
            runs = families.setdefault(fam_root(name), {})
            if name not in runs or row['fin'] > runs[name]['fin']:
                runs[name] = row
    found = {}
    for root, runs in families.items():
        rows = sorted(runs.values(), key=lambda row: row['fin'])
        average = sum(row['busy'] for row in rows) / len(rows)
        if len(rows) >= SHORT_DONE_MIN_N and average < SHORT_DONE_BUSY_MAX and max(row['busy'] for row in rows) < GOOD_BUSY:
            found[root] = dict(avg_busy=average, n=len(rows), rows=rows)
    return found
