"""Which jobs need a performance receipt, and what it has to show about the GPU, the CPU and the memory."""
import json
import os
import sys
import time
from collections import Counter

from ..cluster import cluster_json
from . import signed_receipts
from .directives import exempt_ok, fam_root, is_probe, job_gpu_h
from .kinds import KIND_RULES
from .receipts import ALL_KEYS, BUSY_MIN, KEYS, OPT_KEYS
from .vram_plan import recommend_vram_gib, size_for, size_label

GATE_GPU_H = 15.0                    # from here on, the receipts of a submission need more fields
PROBE_MAX_GPU_H, PROBE_MAX_PER_FAMILY, PROBE_WINDOW_S = 0.5, 2, 86400.0
CPU_UTIL_MIN = 0.7
CPU_BOUND_BUSY_MAX = 0.30            # A GPU that waits for the CPU this much disturbs its neighbors: from CPU_BOUND_EXEMPT_GPU_H on,
CPU_BOUND_EXEMPT_GPU_H = 5.0         # `# perf_exempt=` is not enough, and the receipt needs a `decouple_reason`
VRAM_OVER_X, VRAM_OVER_DIFF, VRAM_CROSS_X = 1.35, 6.0, 1.25        # this much more memory than the measured peak is too much
UNDERPACKED_VRAM_FRAC, UNDERPACKED_BUSY_MIN = 0.80, 0.65           # less than both is too little for a GPU that nobody else can use

RECEIPT_HOWTO = ('Write a performance receipt (`key: value` per line) with measured gpu_busy (>=0.5), '
                 'cpu_util (avg_cores/$XP_CPU; rejected if <0.7 while gpu_busy <0.5), vram_peak, step_s, and checklist '
                 + ' / '.join(OPT_KEYS) + ' (`on` or `n/a -- <reason>`); add `# perf_receipt=<path>` in the job header '
                 '(shared per family). Run a short probe first with `# perf_probe=1` (<=0.5 GPU-h, <=2 per family/card/day).')
HOWTO = ('Run an n=1 exclusive smoke test + torch.profiler (>=20 steps) and record results in a receipt file '
         '(one `key: value` per line):\n'
         '    n1_step_s: <step/s> @ <host/gpu>, bf16=on, compile=on, vram=<used/total>GB\n'
         '    top_ops: <op pct%>, <op pct%>, <op pct%>; cpu_gap <pct%>\n'
         '    fusion: no -- <reason, e.g. cuBLAS/cuDNN >=75% and cpu_gap <10%> | yes -- <before> -> <after> step/s, x<speedup>\n'
         '    equiv_test: <test_path> max_diff=<val> PASS (or `n/a -- <reason>` if no compile/Triton/CUDA kernel changes)\n'
         '    (train-large also requires bf16: on|off, compile: on|off; llm-serve requires n1_step_s, concurrency, prefix_cache: on|off, tp_instances)\n'
         '  Add `# perf_receipt=<path>` in the job header (or top-level "perf_receipt" in plan JSON / --perf-receipt in CLI).\n'
         '  For justified one-off jobs, set `# perf_exempt=<reason, >=4 chars>` (logged and alerted).')


def check(jobs, tasks, gpu_h, found):
    """`jobs` are those with a GPU, and `gpu_h` is what they and unfinished jobs of the same card need. `tasks` are from the Hub."""
    probes, idle, missing = _probes_today(tasks), idle_families(), []
    if (reason := signed_receipts.switched_off()) and not all(signed_receipts.is_offered(job) for job in jobs):
        print(f'perf_gate: WARNING signed probe receipt enforcement bypassed ({reason})', file=sys.stderr)
    for job in jobs:
        together = max(len(jobs), int(job.h.get('items') or 1))
        if is_probe(job.name, job.d):
            _check_probe(job, together, probes, found)
        elif not _check_job(job, together, gpu_h, idle.get(fam_root(job.name)), found):
            missing.append(job.name)
    if missing:
        found.problem(f'{len(missing)} GPU job(s) ({", ".join(missing[:4])}{"..." if len(missing) > 4 else ""}) missing `# perf_receipt=<path>`. ' + RECEIPT_HOWTO)


def check_large(jobs, gpu_h, prior_gpu_h, found):
    """A large submission needs receipts that say more, or a reason why it has none."""
    keys = tuple(dict.fromkeys(key for job in jobs for key in KIND_RULES.get(job.kind, {}).get('receipt') or KEYS))
    receipts = {job.receipt.name: job.receipt for job in jobs if job.receipt}
    problems = [text for name in sorted(receipts) if not signed_receipts.is_signed(receipts[name]) for text in receipts[name].problems(keys)]
    if receipts and not problems:
        return
    if reason := next((job.d['perf_exempt'] for job in jobs if exempt_ok(job.d.get('perf_exempt'))), ''):
        found.skip('perf_exempt', reason)
        return
    found.problems.append(f'GPU batch estimated {gpu_h:.1f}{f" + {prior_gpu_h:.1f} active on card" if prior_gpu_h else ""} GPU-h >= {GATE_GPU_H:.0f}; '
                          + ('receipt invalid:\n  ' + '\n  '.join(problems) if receipts else f'missing `# perf_receipt=<path>` (fields: {", ".join(keys)}).')
                          + '\n  ' + HOWTO)


def idle_families():
    """Whose jobs have kept a GPU idle, and when. gpu_idle_guard.py writes this."""
    try:
        with open(os.path.join(cluster_json.state_dir(), '_xpool', 'perf', 'idle_families.json'), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


# ---------- runs that only measure ----------

def _probes_today(tasks):
    """How many such runs there were for each card and family. One that was cancelled before it began does not count."""
    count, since = Counter(), time.time() - PROBE_WINDOW_S
    for name, task in (tasks or {}).items():
        if is_probe(name, task) and float(task.get('submit_ts') or 0) >= since and (task.get('state') != 'cancelled' or task.get('tries')):
            count[task.get('card') or '', fam_root(name)] += 1
    return count


def _check_probe(job, together, probes, found):
    """Such a run needs no receipt, but it has to be short, and a few of them are enough."""
    gpu_h, card, family = job_gpu_h(job.h), job.h.get('card') or '', fam_root(job.name)
    if gpu_h > PROBE_MAX_GPU_H + 1e-9:
        found.problem(f'{job.name}: perf probe estimated {gpu_h:.2f} GPU-h > {PROBE_MAX_GPU_H}: shorten the probe '
                      f'(fewer steps/samples) or submit a full job with `# perf_receipt=`')
    probes[card, family] += 1
    if probes[card, family] > PROBE_MAX_PER_FAMILY:
        if exempt_ok(job.d.get('probe_exempt')):
            found.skip('probe_exempt', job.d['probe_exempt'].strip())
        else:
            found.problem(f'{job.name}: family {family} on card {card or "-"} already used {probes[card, family] - 1} perf probes in 24h '
                          f'(limit {PROBE_MAX_PER_FAMILY}): write `# perf_receipt=` from probe results, or add `# probe_exempt=<reason >=4 chars>` if prior probes failed without metrics')
    if job.receipt and signed_receipts.is_offered(job):
        _check_signed(job, together, found)
    elif job.receipt:
        _check_use(job, found)


# ---------- all other jobs ----------

def _check_job(job, together, gpu_h, mark, found):
    """Returns whether the job has a receipt, or needs none. What is wrong with the receipt is in `found`."""
    signed = signed_receipts.is_signed(job.receipt)
    if mark and (problem := _still_idle(job, mark, signed)):
        found.problem(problem)
        return True
    must_be_signed = signed_receipts.is_offered(job) or job.kind != 'llm-serve' and not signed_receipts.switched_off()
    if signed or must_be_signed and not mark:
        result = _check_signed(job, together, found)
        if signed or not result['ok'] or result['verdict'] == 'EXEMPT_FAST_PROBE':
            return True
    if job.receipt:
        _check_written(job, gpu_h, found)
    return job.receipt is not None


def _check_signed(job, together, found):
    result = signed_receipts.check(job, together)
    found.receipt_warnings += result['warnings']
    for text in result['problems']:
        found.problem(text)
    return result


def _still_idle(job, mark, signed):
    """Another job of this family has kept a GPU idle. Returns why the receipt does not show that this is over, or ''."""
    since, last, receipt = float(mark.get('first_ts') or 0), (mark.get('evidence') or [{}])[-1], job.receipt
    why = (f'{job.name}: family {fam_root(job.name)} was flagged GPU-idle at {time.strftime("%m-%d %H:%M", time.localtime(since))} '
           f'({last.get("task", "?")}: gpu_busy={last.get("gpu_busy")}, cpu={last.get("cores")}/{last.get("granted")})')
    if not receipt:
        return (f'{why}; fix the bottleneck and include `# perf_receipt=<updated receipt>` with `gpu_busy >= {BUSY_MIN}`. '
                f'Measure the fix first using a short `# perf_probe=1` run.')
    if not os.path.isfile(receipt.path) or os.path.getmtime(receipt.path) < since:
        return (f'{why}; receipt {receipt.name} {"predates the idle mark" if os.path.isfile(receipt.path) else "does not exist"}, '
                f'so re-measure after fixing and update the receipt (gpu_busy >= {BUSY_MIN})')
    busy = receipt.busy
    many_slow_ones = (job.kind == 'eval' and (busy or 0.0) >= 0.15 and job.d.get('perf_exempt') and receipt.get('serial_reason')
                      and receipt.get('scale_out_ready').lower() == 'true')
    if signed or (busy or 0.0) >= BUSY_MIN or many_slow_ones:
        return ''
    return (f'{why}; receipt {receipt.name} has gpu_busy={busy} < {BUSY_MIN}: parallelize decoding/preprocessing, '
            f'move transforms to GPU/cache, tune DataLoader num_workers~=$XP_CPU or request concurrency until gpu_busy >= {BUSY_MIN}')


def _check_written(job, gpu_h, found):
    """A receipt that a user has written."""
    if problems := job.receipt.problems(ALL_KEYS + OPT_KEYS):
        for text in problems:
            found.problem(text)
        return
    busy, cpu = job.receipt.busy, job.receipt.cpu_util
    fine = busy >= BUSY_MIN or _may_wait(job, busy, cpu, gpu_h, found)
    if cpu is None:
        found.problem(f'{job.name}: receipt {job.receipt.name} is missing cpu_util (measured avg_cores/$XP_CPU, e.g. `cpu_util: 13.1/16`, '
                      f'from receipt cpu_cores_avg / cpu_granted)')
    elif cpu < CPU_UTIL_MIN and busy < BUSY_MIN and not job.receipt.explains('serial_reason'):
        found.problem(f'{job.name}: receipt {job.receipt.name} measures cpu_util={cpu:.2f} < {CPU_UTIL_MIN} and gpu_busy={busy} < {BUSY_MIN} '
                      f'(both CPU and GPU underutilized): parallelize CPU work with $XP_CPU workers, prefetch/vectorize, and batch GPU inference; '
                      f'if genuinely non-parallelizable, document `serial_reason: <reason >=8 chars>` in the receipt and add `# perf_exempt=`')
    if fine and _check_memory(job, found):
        _check_use(job, found)


def _may_wait(job, busy, cpu, gpu_h, found):
    """Whether there is a reason why the GPU of this job often waits."""
    exempt = job.d.get('perf_exempt')
    waits_for_cpu = busy < CPU_BOUND_BUSY_MAX and (cpu or 0.0) >= CPU_UTIL_MIN and gpu_h >= CPU_BOUND_EXEMPT_GPU_H
    if exempt_ok(exempt) and (not waits_for_cpu or job.receipt.explains('decouple_reason')):
        found.skip('perf_exempt', exempt)
        return True
    if waits_for_cpu:
        found.problem(f'{job.name}: receipt {job.receipt.name} measures gpu_busy={busy} < {CPU_BOUND_BUSY_MAX} with cpu_util={cpu:.2f} >= {CPU_UTIL_MIN} '
                      f'(CPU-bound GPU noisy neighbor) and batch is {gpu_h:.1f} GPU-h >= {CPU_BOUND_EXEMPT_GPU_H:g}: '
                      f'decouple GPU forward pass from CPU postprocessing/decoding via `x_sched/perf_kit/gpu_handoff.py` '
                      f'(two-stage or three-stage plan with --gpu-gib 0 CPU stages) or decouple LLM serving from CPU sandboxes; '
                      f'if physically inseparable, add `decouple_reason: <reason >=8 chars>` to the receipt and keep `# perf_exempt=`')
    else:
        found.problem(f'{job.name}: receipt {job.receipt.name} measures gpu_busy={busy} < {BUSY_MIN}: optimize per checklist first, '
                      f'or add `# perf_exempt=<reason>` if genuinely I/O-bound (logged and alerted)')
    return False


def _check_memory(job, found):
    """A job has to ask for about as much memory as the run has used. Returns whether this is all right."""
    receipt, asked, exempt = job.receipt.name, job.gpu_gib, job.d.get('vram_exempt')
    peak, weights, settings, unlike = job.receipt.memory_for(job)
    enough, problem = recommend_vram_gib(max(peak or 0.0, weights or 0.0)), ''
    if weights is not None and asked <= weights + 1e-6:
        problem = (f'{job.name}: model weights exceed request -- --gpu-gib {asked:g} <= receipt {receipt} weights_gib={weights:g} GiB '
                   f'(no headroom for KV cache/activations); raise --gpu-gib to >={enough:g} GiB')
    elif peak is not None:
        needs_larger_gpu = size_for(enough) < size_for(asked) and asked > peak * VRAM_CROSS_X
        if needs_larger_gpu or asked - enough >= VRAM_OVER_DIFF and asked > max(peak * VRAM_OVER_X, peak + VRAM_OVER_DIFF):
            if unlike and not exempt_ok(exempt):
                found.receipt_warnings.append(f'{job.name} [VRAM_RECEIPT_MISMATCH]: receipt {receipt} (vram_peak={peak:g} GiB) does not match this job '
                                    f'({unlike}); skipped clamping to {enough:g} GiB. '
                                    f'Add per-config `vram_peak[<model>/<dtype>/<max_len>]: ...` entries or measure a matching receipt')
            else:
                problem = (f'{job.name}: VRAM {"cross-tier" if needs_larger_gpu else "excessive"} overbook -- requested --gpu-gib {asked:g} ({size_label(asked)} tier), '
                           f'while receipt {receipt}{f" (profile {settings})" if settings else ""} measured vram_peak={peak:g} GiB; '
                           f'recommend {enough:g} GiB ({size_label(enough)} tier). '
                           f'The scheduler auto-escalates on GPU OOM (hub.gpu_oom_escalate without spending retries). '
                           f'For multi-config receipts use `vram_peak[<model>/<dtype>/<max_len>]: ...`, '
                           f'or add `# vram_exempt=<reason >=4 chars>` if full-scale batch/seq exceeds the probe')
        elif asked + 1e-6 < peak and not exempt_ok(exempt):
            found.receipt_warnings.append(f'{job.name}: requested --gpu-gib {asked:g} is below receipt {receipt} vram_peak={peak:g} GiB '
                                f'(recommend >={enough:g} GiB); co-location hard cap may trigger OOM_QUOTA retries')
    if problem and exempt_ok(exempt):
        found.skip('vram_exempt', exempt)
    elif problem:
        found.problem(problem)
        return False
    return peak is not None


def _check_use(job, found):
    """A job that has a GPU for itself must not leave much of its memory and of its time unused."""
    receipt = job.receipt
    peak, busy, size = receipt.vram_peak, receipt.busy, receipt.slot_gib
    if peak is None or busy is None or size is None or int(job.h.get('gpus') or 1) > 1:
        return
    exclusive = str(job.h.get('exclusive_gpu') or '').strip().lower() in ('1', 'true', 'yes')
    alone = exclusive or job.gpu_gib >= UNDERPACKED_VRAM_FRAC * size - 1e-9 or receipt.get('slot_gib') or is_probe(job.name, job.d)
    if not alone or peak >= UNDERPACKED_VRAM_FRAC * size - 1e-9 or busy >= UNDERPACKED_BUSY_MIN - 1e-9:
        return
    reasons = [job.d.get(key) for key in ('underpacked_waiver', 'perf_exempt', 'vram_exempt', 'pack_exempt')]
    reasons += [receipt.get(key) for key in ('underpacked_waiver', 'serial_reason', 'decouple_reason')]
    if reason := next(filter(exempt_ok, reasons), ''):
        found.skip('underpacked_waiver', reason.strip())
        return
    found.problem(f'{job.name} [UNDERPACKED_SINGLE_SLOT_PROBE]: single-slot receipt {receipt.name} uses '
                  f'vram_peak={peak:g}/{size:g} GiB ({peak / size:.0%} < {UNDERPACKED_VRAM_FRAC:.0%}) '
                  f'and gpu_busy={busy:.2f} < {UNDERPACKED_BUSY_MIN:.2f}; '
                  f'autotune micro-batch / eval chunk to fill usable VRAM (<=88%) or increase batching, '
                  f'or provide an explicit `# underpacked_waiver=<reason>` / receipt `underpacked_waiver: <reason>`')
