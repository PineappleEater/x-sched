"""What a job has to say about the kind of its work, and about how it fills its GPU or its cores."""
import re

from .directives import as_int, exempt_ok, is_probe
from .receipts import BUSY_MIN, KEYS
from .signed_receipts import dead_zone_problem

PACK_MIN, PACK_MAX = 8, 16
PACK_RNG = ('per-run', 'init-only')
ELASTIC_PACK_BUSY = 0.70             # a job that keeps a GPU this busy, or needs this much memory, may train fewer models at once
ELASTIC_PACK_VRAM_GIB = 12.0
CKPTS_MIN = 4
CONCURRENCY_MIN = 8

# `receipt`: what the receipts of a large submission have to say
KIND_RULES = {
    'train-small': dict(gpu=True, receipt=KEYS,
                        desc=f'Small-model training: # packed=K ({PACK_MIN}<=K<={PACK_MAX}) + # pack_rng=per-run|init-only, or # pack_exempt=; receipt required for >=15 GPU-h'),
    'train-large': dict(gpu=True, receipt=KEYS + ('bf16', 'compile'),
                        desc='Large-model training: >=15 GPU-h requires receipt including bf16 / compile / fusion'),
    'eval': dict(gpu=True, receipt=KEYS,
                 desc=f'Evaluation: # ckpts=N (N>={CKPTS_MIN} when batch has >={CKPTS_MIN} checkpoints, evaluating multiple checkpoints per process), or # ckpt_exempt='),
    'llm-serve': dict(gpu=True, receipt=('n1_step_s', 'concurrency', 'prefix_cache', 'tp_instances'),
                      desc='LLM serving: >=15 GPU-h requires receipt including concurrency / prefix_cache / tp_instances'),
    'cpu': dict(gpu=False, receipt=(), desc='CPU job: # workers= must match requested --cpu or be $XP_CPU'),
    'api': dict(gpu=False, receipt=(), desc=f'API job: # concurrency=N (N>={CONCURRENCY_MIN}) or # concurrency_exempt='),
}


def check(job, jobs, free_cards, found):
    """`jobs` is the whole submission, and `free_cards` is the number of GPUs that nobody uses, or None."""
    kind, alike = job.kind, sum(other.kind == job.kind for other in jobs)
    if not kind:
        if exempt_ok(job.d.get('kind_exempt')):
            found.skip('kind_exempt', job.d['kind_exempt'])
        else:
            likely = _likely_kind(job)
            found.problems.append(f'{job.name}: missing `# kind=` ({" | ".join(KIND_RULES)}; suggested `# kind={likely}`: {KIND_RULES[likely]["desc"]}). '
                                  f'Set `# kind_exempt=<reason>` only for justified exceptions (logged and alerted)')
        return
    if kind not in KIND_RULES:
        found.problems.append(f'{job.name}: invalid kind={kind}; must be one of {" | ".join(KIND_RULES)}')
        return
    if job.gpu_gib > 0 and not KIND_RULES[kind]['gpu']:
        found.problems.append(f'{job.name}: kind={kind} requested GPU (--gpu-gib {job.gpu_gib:g}); change kind or set --gpu-gib 0')
    if kind == 'train-small':
        _check_packing(job, alike, free_cards, found)
    elif KIND_RULES[kind]['gpu'] and exempt_ok(job.d.get('pack_exempt')) and (problem := dead_zone_problem(job)):
        found.problems.append(problem)
    if kind == 'eval':
        _check_checkpoints(job, alike, found)
    elif kind == 'cpu':
        _check_workers(job, found)
    elif kind == 'api':
        _check_requests(job, found)


def _likely_kind(job):
    text = f'{job.name}\n{job.script}'.lower()
    if re.search(r'vllm|sglang|serve', text):
        return 'llm-serve'
    if 'train' in text:
        return 'train-small' if 0 < job.gpu_gib <= 8 else 'train-large'
    if re.search(r'eval|infer|predict|export', text):
        return 'eval'
    if re.search(r'openai|deepseek|anthropic|\bapi\b', text):
        return 'api'
    return 'cpu' if job.gpu_gib <= 0 else 'train-large'


def _check_packing(job, alike, free_cards, found):
    """Small models have to be trained several at a time."""
    packed, rng = as_int(job.d.get('packed')) or 0, (job.d.get('pack_rng') or '').strip().lower()
    if packed >= PACK_MIN or packed >= 1 and _needs_no_packing(job, alike, free_cards):
        if packed >= 2 and rng not in PACK_RNG:
            found.problems.append(f'{job.name}: packed={packed} requires `# pack_rng=per-run` (independent per-run sampling/augmentation/dropout streams) '
                                  f'or `# pack_rng=init-only` (only initialization seeds differ)')
        if packed > PACK_MAX:
            found.warnings.append(f'{job.name}: packed={packed} > {PACK_MAX}; verify VRAM and per-run speed are not degraded')
    elif not exempt_ok(job.d.get('pack_exempt')):
        found.problems.append(f'{job.name}: kind=train-small must pack {PACK_MIN}-{PACK_MAX} runs per process: add `# packed=K` + `# pack_rng=per-run|init-only` '
                              f'(auto-allows `# packed=1..{PACK_MIN - 1}` when receipt measures gpu_busy>={ELASTIC_PACK_BUSY:.2f} or vram_peak>={ELASTIC_PACK_VRAM_GIB:g} GiB, '
                              f'or when free_cards >= shards with gpu_busy>={BUSY_MIN:.2f}); '
                              f'otherwise specify `# pack_exempt=<reason: dependent runs / dynamic shapes / card saturated>`')
    elif problem := dead_zone_problem(job):
        found.problems.append(problem)
    else:
        found.skip('pack_exempt', job.d['pack_exempt'])


def _needs_no_packing(job, alike, free_cards):
    """Whether a job fills a GPU with a few models, only measures, or can have a GPU that nobody else wants."""
    if is_probe(job.name, job.d):
        return True
    if not job.receipt:
        return False
    busy, peak = job.receipt.busy or 0.0, job.receipt.vram_peak or 0.0
    return busy >= ELASTIC_PACK_BUSY or peak >= ELASTIC_PACK_VRAM_GIB or busy >= BUSY_MIN and int(free_cards or 0) >= alike


def _check_checkpoints(job, alike, found):
    """One process has to evaluate several checkpoints if there are several. `# parent_ckpts=` says how many, or else each evaluation counts as one."""
    here, all_of_them = as_int(job.d.get('ckpts')), max(as_int(job.d.get('parent_ckpts')) or 0, alike)
    if exempt_ok(job.d.get('ckpt_exempt')):
        found.skip('ckpt_exempt', job.d['ckpt_exempt'])
    elif here is None:
        found.problems.append(f'{job.name}: kind=eval requires `# ckpts=N` (checkpoints evaluated per process) or `# ckpt_exempt=<reason>`')
    elif here < CKPTS_MIN <= all_of_them:
        found.problems.append(f'{job.name}: batch has {all_of_them} checkpoints but job evaluates only {here}; '
                              f'evaluate at least {CKPTS_MIN} per process (load model/data once) or add `# ckpt_exempt=<reason>`')


def _check_workers(job, found):
    workers, cpu = (job.d.get('workers') or '').strip(), as_int(job.h.get('cpu')) or 1
    if not workers:
        found.problems.append(f'{job.name}: kind=cpu requires `# workers=` (matching --cpu {cpu} or $XP_CPU)')
    elif re.fullmatch(r'\$?\{?XP_CPU\}?|auto', workers, re.I):
        return
    elif as_int(workers) != cpu:
        found.problems.append(f'{job.name}: # workers={workers} does not match requested --cpu {cpu}; align them or use $XP_CPU')
    elif cpu == 1:
        found.warnings.append(f'{job.name}: workers=1 single process; increase --cpu and scale with $XP_CPU if parallelizable')


def _check_requests(job, found):
    if (as_int(job.d.get('concurrency')) or 0) < CONCURRENCY_MIN:
        if exempt_ok(job.d.get('concurrency_exempt')):
            found.skip('concurrency_exempt', job.d['concurrency_exempt'])
        else:
            found.problems.append(f'{job.name}: kind=api requires `# concurrency=N` (N>={CONCURRENCY_MIN} async/thread pool) '
                                  f'or `# concurrency_exempt=<reason: rate limit / serial dependency>`')
    if not job.d.get('stream_predictions'):
        found.warnings.append(f'{job.name}: kind=api should declare `# stream_predictions=<predictions.jsonl>` '
                              f'and append+flush+fsync each response with resume-skip on startup to avoid losing paid API calls on interruption')
