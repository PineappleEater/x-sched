#!/usr/bin/env python3
"""Submission-side performance gate for GPU, CPU, and API jobs.

Enforces job-kind declarations (`# kind=`), packing/checkpoint/worker/concurrency rules,
performance receipts (`# perf_receipt=`) for GPU workloads, runtime-idle family re-verification,
VRAM overbooking bounds, ETA-vs-receipt cross-checks, and static source anti-pattern checks.

Escape hatches (`# <rule>_exempt=<reason >=4 chars>`) allow submission while logging an audit
entry and notifying the job's line. Passing jobs get `spec['kind'] = kind`.

Receipt file format (`key: value` per line, `#` starts a comment):
    n1_step_s: 2.49 @ gpu-node-a/A800-80G, bf16=on, compile=on, vram=18/80GB, micro_batch=32
    top_ops: aten::mm 41%, triton_scan_fwd 22%, cudnn_conv 12%; cpu_gap 6%
    fusion: no -- cuBLAS/cuDNN 78%, CPU gap 6%
    equiv_test: tests/test_scan_equiv.py max_diff=3e-5 PASS
"""
import ast
import json
import math
import time
import os
import re
import sys

from ..kernel import hooks
from . import probe_receipt_gate as _probe_gate

GATE_GPU_H = 15.0
GRACE_DIGEST = True  # Record receipt/rejection digests in daily digest; tests may disable
PROBE_MAX_GPU_H, PROBE_MAX_PER_FAMILY, PROBE_WINDOW_S = 0.5, 2, 86400.0
BUSY_MIN = 0.5       # Minimum measured gpu_busy in receipt without `# perf_exempt=`
ALL_KEYS = ('gpu_busy', 'vram_peak', 'step_s')
CPU_UTIL_MIN = 0.7
CPU_KEYS = ('cpu_util',)
# Guard against large high-CPU / low-GPU batches bypassing decoupling via perf_exempt.
CPU_BOUND_BUSY_MAX = 0.30
CPU_BOUND_EXEMPT_GPU_H = 5.0
DECOUPLE_OK = re.compile(r'.{8,}')
OPT_KEYS = ('amp', 'tf32', 'num_workers', 'pin_memory', 'prefetch', 'batch_fill', 'compile', 'no_thread_pin',
            'preprocess_parallel', 'request_concurrency')
KEYS = ('n1_step_s', 'top_ops', 'fusion', 'equiv_test')
PACK_MIN, PACK_MAX = 8, 16
ELASTIC_PACK_BUSY = 0.70  # Auto-allow packed=1..7 when probe busy>=70%, peak VRAM>=12GiB, or free cards>=shards
ELASTIC_PACK_VRAM_GIB = 12.0
PACK_RNG = ('per-run', 'init-only')
# Single source of truth for per-kind submission rules and large-batch receipt fields.
KIND_RULES = {
    'train-small': dict(gpu=True, pack=True, receipt=KEYS,
                        desc=f'Small-model training: # packed=K ({PACK_MIN}<=K<={PACK_MAX}) + # pack_rng=per-run|init-only, or # pack_exempt=; receipt required for >=15 GPU-h'),
    'train-large': dict(gpu=True, receipt=KEYS + ('bf16', 'compile'),
                        desc='Large-model training: >=15 GPU-h requires receipt including bf16 / compile / fusion'),
    'eval': dict(gpu=True, ckpts=4, receipt=KEYS,
                 desc='Evaluation: # ckpts=N (N>=4 when batch has >=4 checkpoints, evaluating multiple checkpoints per process), or # ckpt_exempt='),
    'llm-serve': dict(gpu=True, receipt=('n1_step_s', 'concurrency', 'prefix_cache', 'tp_instances'),
                      desc='LLM serving: >=15 GPU-h requires receipt including concurrency / prefix_cache / tp_instances'),
    'cpu': dict(gpu=False, workers=True, receipt=(),
                desc='CPU job: # workers= must match requested --cpu or be $XP_CPU'),
    'api': dict(gpu=False, concurrency=8, receipt=(),
                desc='API job: # concurrency=N (N>=8) or # concurrency_exempt='),
}
KINDS = tuple(KIND_RULES)
GATE_KEYS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
             'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
             'perf_lint_exempt', 'stream_predictions')
_SIGNED_PROBE_KEYS = ('perf_runner', 'signed_probe', 'probe_script')
_SCRIPT_GATE_KEYS = GATE_KEYS + ('cpu_phase_ok', 'serial_ok', 'underpacked_waiver') + _SIGNED_PROBE_KEYS
# VRAM overbooking thresholds (paired with hub.gpu_oom_escalate auto-escalation on OOM).
VRAM_TIERS = (22.0, 40.0, 78.0, 130.0)
VRAM_MARGIN_DEFAULT = 1.15
VRAM_MARGIN_RUNSTATS = 1.20
VRAM_TIGHT_MARGIN = 1.08
VRAM_OVER_X = 1.35
VRAM_CROSS_X = 1.25
VRAM_OVER_DIFF = 6.0
UNDERPACKED_VRAM_FRAC = 0.80
UNDERPACKED_BUSY_MIN = 0.65
ZERO_SYNC_GUARD_TOKEN = 'ZERO_SYNC_GUARD_OK'
HOWTO = ('Run an n=1 exclusive smoke test + torch.profiler (>=20 steps) and record results in a receipt file '
         '(one `key: value` per line):\n'
         '    n1_step_s: <step/s> @ <host/gpu>, bf16=on, compile=on, vram=<used/total>GB\n'
         '    top_ops: <op pct%>, <op pct%>, <op pct%>; cpu_gap <pct%>\n'
         '    fusion: no -- <reason, e.g. cuBLAS/cuDNN >=75% and cpu_gap <10%> | yes -- <before> -> <after> step/s, x<speedup>\n'
         '    equiv_test: <test_path> max_diff=<val> PASS (or `n/a -- <reason>` if no compile/Triton/CUDA kernel changes)\n'
         '    (train-large also requires bf16: on|off, compile: on|off; llm-serve requires n1_step_s, concurrency, prefix_cache: on|off, tp_instances)\n'
         '  Add `# perf_receipt=<path>` in the job header (or top-level "perf_receipt" in plan JSON / --perf-receipt in CLI).\n'
         '  For justified one-off jobs, set `# perf_exempt=<reason, >=4 chars>` (logged and alerted).')
PLACEHOLDER = re.compile(r'<[^>]*>|\bTODO\b|\bTBD\b|\?\?|^[-–—.…?]*$', re.I)
DIRECTIVE = re.compile(r'^\s*#\s*(' + '|'.join(_SCRIPT_GATE_KEYS) + r')\s*=\s*(.*?)\s*$', re.M)


def job_directives(script, extra=None):
    """Extract gate directives for a job: script header `# key=value` (first wins) with submission-level `extra` fallback."""
    d = {}
    for k, v in DIRECTIVE.findall(script or ''):
        d.setdefault(k, v)
    for k, v in (extra or {}).items():
        if k in GATE_KEYS + _SIGNED_PROBE_KEYS and v not in (None, '') and k not in d:
            d[k] = str(v)
    return d


def directives(specs, extra=None):
    """Collect batch-level perf_receipt paths and perf_exempt reasons -> ({receipt_paths}, [exempt_reasons])."""
    ds = [job_directives(sp.get('script'), extra) for sp in specs]
    rec = {d['perf_receipt'].split()[0] for d in ds if d.get('perf_receipt', '').strip()}
    ex = [d['perf_exempt'] for d in ds if d.get('perf_exempt', '').strip()]
    return rec, ex


def exempt_ok(v):
    return len((v or '').strip()) >= 4


EVAL_HINT_MAX_EST_H = 0.5
EVAL_HINT_CKPTS = 10
EVAL_HINT_RATIO = 3.0
_CKPT_TOKEN = re.compile(r'[\w./${}\-]+\.(?:pt|pth|ckpt|safetensors|bin)\b')


def _family_measurements(name, stats=None, *, exact=False):
    """Read the closest available family measurements from the local runstats cache."""
    try:
        from ..kernel import runstats
        if stats is None:
            stats = runstats.load_stats(remote='none')
        if exact:
            families = stats.get('families') or {}
            return families.get(name) or families.get(runstats.task_family(name)) or {}
        for lv, key in runstats.match_family(stats, name)[:1]:
            return runstats.family_entry(stats, lv, key)
    except Exception:  # noqa: BLE001  Hints are advisory; missing stats must not block submission
        pass
    return {}


def _family_run_h(name, stats=None):
    """Return local cached P50 runtime in hours for the job's family, or None if unavailable."""
    rec = _family_measurements(name, stats).get('recommend') or {}
    return _as_pos_float(rec.get('run_h_p50')) or None


def eval_exempt_hint(name, script, h=None, d=None, est_h=None, stats=None):
    """Non-blocking review hint when a perf_exempt eval job declares est_h < 0.5h.

    Triggers when kind=eval with perf_exempt and est_h < 0.5h, AND either family P50 >= 3*est_h
    or >= 10 checkpoints are referenced. Returns hint string or None.
    """
    d = d or job_directives(script)
    h = h or {}
    kind = str(h.get('kind') or d.get('kind') or '').strip()
    if kind != 'eval' or not exempt_ok(h.get('perf_exempt') or d.get('perf_exempt')):
        return None
    try:
        est = float(est_h if est_h is not None else (h.get('est_h') or (float(h.get('est_s') or 0) / 3600.0)))
    except (TypeError, ValueError):
        return None
    if not 0 < est < EVAL_HINT_MAX_EST_H:
        return None
    n_ck = as_int(h.get('ckpts') or d.get('ckpts')) or 0
    n_ck = max(n_ck, len(set(_CKPT_TOKEN.findall(script or ''))))
    fam_h = _family_run_h(name, stats)
    reasons = []
    if fam_h and fam_h >= EVAL_HINT_RATIO * est:
        reasons.append(f'family measured P50 {fam_h:.2f}h')
    if n_ck >= EVAL_HINT_CKPTS:
        reasons.append(f'{n_ck} checkpoints')
    if not reasons:
        return None
    return (f'eval job {name} est_h={est:g} may be underestimated ({", ".join(reasons)}; '
            f'perf_exempt skips receipt ETA cross-checking); please verify est_h')


def as_int(v):
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def suggest_kind(name, script, h):
    """Heuristic kind suggestion used only in error messages when `# kind=` is missing."""
    text = f'{name}\n{script or ""}'.lower()
    gpu = float(h.get('gpu_gib') or 0)
    if re.search(r'vllm|sglang|serve', text):
        return 'llm-serve'
    if re.search(r'train', text):
        return 'train-small' if 0 < gpu <= 8 else 'train-large'
    if re.search(r'eval|infer|predict|export', text):
        return 'eval'
    if re.search(r'openai|deepseek|anthropic|\bapi\b', text):
        return 'api'
    return 'cpu' if gpu <= 0 else 'train-large'


def job_gpu_h(h):
    """Estimated GPU-hours for a single job (0 for non-GPU jobs). Defaults to 1h when est is unset."""
    if float(h.get('gpu_gib') or 0) <= 0:
        return 0.0
    est = float(h.get('est_s') or 0) or float(h.get('est_h') or 0) * 3600 or 3600.0
    return est * max(1, int(h.get('items') or 0)) / 3600


def parse_receipt(text):
    out = {}
    for line in text.splitlines():
        s = line.strip()
        if s.startswith('#') or ':' not in s:
            continue
        k, _, v = s.partition(':')
        out[k.strip().lower().replace('/', '_')] = v.strip()  # e.g. tp/instances -> tp_instances
    return out


ONOFF = r'\s*(on|off|yes|no|true|false)\b'
RECEIPT_CHECKS = {
    'n1_step_s': (lambda v: re.search(r'\d', v), 'must include a measured rate (step/s @ host/gpu)'),
    'top_ops': (lambda v: '%' in v, 'must include operator share (%) and cpu_gap'),
    'fusion': (lambda v: re.match(r'\s*(no|yes)\b', v, re.I), 'must start with no/yes: no with reason, or yes with before/after step/s and speedup'),
    'equiv_test': (lambda v: not re.search(r'FAIL', v, re.I) and re.search(r'\bPASS\b|\bn/?a\b', v, re.I),
                   'must include test path, max_diff, and PASS (or `n/a -- reason` if no compile/Triton/CUDA changes)'),
    'bf16': (lambda v: re.match(ONOFF, v, re.I), 'must be on|off (explain if off)'),
    'compile': (lambda v: re.match(ONOFF, v, re.I), 'must be on|off (explain if off)'),
    'concurrency': (lambda v: re.search(r'\d', v), 'must include measured optimal concurrency'),
    'prefix_cache': (lambda v: re.match(ONOFF, v, re.I), 'must be on|off'),
    'tp_instances': (lambda v: re.search(r'\d', v), 'must specify tp and instances, e.g. tp=1 instances=4'),
    'gpu_busy': (lambda v: _busy_val(v) is not None, 'must include measured GPU busy ratio (0-1 or %, e.g. 0.83 @ job receipt; >=10m window for long jobs or 1s sampling for short jobs)'),
    'vram_peak': (lambda v: re.search(r'\d', v), 'must include measured peak VRAM (GiB / card total)'),
    'step_s': (lambda v: re.search(r'\d', v), 'must include measured time per step/sample with units'),
    'cpu_util': (lambda v: _ratio_val(v) is not None, 'must include measured avg_cores/$XP_CPU (0-1, %, or e.g. 13.1/16 from receipt cpu_cores_avg / cpu_granted)'),
}
_OPT_OK = re.compile(r'\s*(on|yes|done)\b', re.I)
_OPT_NA = re.compile(r'\s*(off|no|n/?a)\s*[—–:,\-]+\s*\S.{2,}', re.I)
for _k in OPT_KEYS:
    RECEIPT_CHECKS[_k] = (lambda v: _OPT_OK.match(v) or _OPT_NA.match(v),
                          'must be on/yes or `off/n/a -- <reason>` (reason >=3 chars)')


def _busy_val(v):
    m = re.search(r'(\d+(?:\.\d+)?)\s*(%)?', v or '')
    if not m:
        return None
    x = float(m.group(1)) / (100.0 if m.group(2) or float(m.group(1)) > 1 else 1.0)
    return x if 0 <= x <= 1 else None


def _ratio_val(v):
    """Parse cpu_util ('0.82', '82%', or '13.1/16') into a 0-1 ratio."""
    m = re.search(r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)', v or '')
    if m and float(m.group(2)) > 0:
        return min(1.0, float(m.group(1)) / float(m.group(2)))
    return _busy_val(v)


def receipt_field(path, root, key):
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            return parse_receipt(f.read()).get(key, '')
    except OSError:
        return ''


SERIAL_OK = re.compile(r'\S.{7,}')  # serial_reason must be at least 8 non-whitespace chars


def _resolve(path, root):
    return path if os.path.isabs(path) else os.path.join(root, path)


def receipt_busy(path, root):
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            return _busy_val(parse_receipt(f.read()).get('gpu_busy', ''))
    except OSError:
        return None


def _vram_peak_gib(v):
    """Parse receipt vram_peak (e.g. '29.11/40 GiB', '18.2 GiB', '14500 MiB', '14.5G') -> GiB float or None."""
    m = re.search(r'(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB|[GM])?\b', v or '', re.I)
    if not m:
        return None
    val = float(m.group(1))
    unit = (m.group(2) or '').lower()
    if unit in ('mib', 'mb', 'm'):
        val /= 1024.0
    return val if 0 < val <= 256.0 else None


def receipt_vram_peak(path, root):
    raw = receipt_field(path, root, 'vram_peak')
    return _vram_peak_gib(raw) if raw and not PLACEHOLDER.search(raw) else None


_DTYPE_GROUPS = (
    ('bf16', re.compile(r'\b(?:bf16|bfloat16)\b', re.I)),
    ('fp16', re.compile(r'\b(?:fp16|float16)\b', re.I)),
    ('fp8', re.compile(r'\b(?:fp8|float8)\b', re.I)),
    ('quant', re.compile(r'\b(?:awq|gptq|int4|int8|nf4|bnb|4bit|8bit|gguf|marlin)\b', re.I)),
)
_PROFILE_KEY_RE = re.compile(r'^(vram_peak|weights_gib|vram_weights)\[([^\]]+)\]$')
_HOST_ABS_JSON_RE = re.compile(r'/(?:storage|mnt/nas|data|home|opt|srv|scratch)/[^\s"\'`,;)]+')


def _detect_dtype_group(text):
    for grp, rx in _DTYPE_GROUPS:
        if rx.search(text or ''):
            return grp
    return ''


def receipt_vram_profile_for(path, root, *, name='', script='', h=None):
    """Resolve (peak_gib, weights_gib, matched_profile, mismatch_note) for a job against a receipt.

    Supports multi-config receipts keyed by (model x max_len x dtype), e.g.:
      vram_peak[phi4/bf16/8192]: 33.1/80 GiB
      weights_gib[phi4/bf16/8192]: 27.31 GiB
    and detects precision/model mismatches when a shared scalar receipt does not match the job.
    """
    try:
        with open(_resolve(path, root), encoding='utf-8', errors='replace') as f:
            parsed = parse_receipt(f.read())
    except OSError:
        return None, None, '', ''

    h = h or {}
    needs_s = ' '.join(h.get('needs') or ()) if isinstance(h.get('needs'), (list, tuple)) else str(h.get('needs') or '')
    ctx = f'{name}\n{needs_s}\n{script or ""}'.lower()
    ctx_norm = re.sub(r'[^a-z0-9]+', ' ', ctx)
    ctx_toks = set(ctx_norm.split())

    def _match_profile(prefix_set):
        best = None
        for k, v in parsed.items():
            m = _PROFILE_KEY_RE.match(k)
            if not m or m.group(1) not in prefix_set or not v or PLACEHOLDER.search(v):
                continue
            gib = _vram_peak_gib(v)
            if gib is None:
                continue
            prof = m.group(2).strip()
            toks = [t for t in re.split(r'[^a-z0-9]+', prof.lower()) if t]
            if not toks:
                continue
            if all((t in ctx_toks or t in ctx) for t in toks):
                cand = (len(toks), len(prof), gib, prof)
                if best is None or cand > best:
                    best = cand
        return (best[2], best[3]) if best else (None, '')

    pk, matched_prof = _match_profile({'vram_peak'})
    wt, _ = _match_profile({'weights_gib', 'vram_weights'})
    if wt is None:
        raw_wt = parsed.get('weights_gib') or parsed.get('vram_weights') or ''
        if raw_wt and not PLACEHOLDER.search(raw_wt):
            wt = _vram_peak_gib(raw_wt)
    if pk is not None:
        return pk, wt, matched_prof, ''

    raw_pk = parsed.get('vram_peak') or ''
    pk = _vram_peak_gib(raw_pk) if raw_pk and not PLACEHOLDER.search(raw_pk) else None
    notes = []
    rec_dtype = _detect_dtype_group(parsed.get('dtype') or parsed.get('precision') or parsed.get('quant') or '')
    job_dtype = _detect_dtype_group(f'{name}\n{needs_s}\n{h.get("vram_exempt") or ""}\n{script or ""}')
    if rec_dtype and job_dtype and rec_dtype != job_dtype:
        notes.append(f'dtype mismatch (receipt {rec_dtype} vs job {job_dtype})')
    rec_model = (parsed.get('model') or '').strip().lower()
    if rec_model:
        mtoks = [t for t in re.split(r'[^a-z0-9]+', rec_model) if len(t) >= 2]
        if mtoks and not any(t in ctx_toks or t in ctx for t in mtoks):
            notes.append(f'model mismatch (receipt model={parsed.get("model")})')
    return pk, wt, '', '; '.join(notes)


_UNIT_ALIASES = {
    'step': 'step', 'steps': 'step', 'it': 'step', 'iter': 'step', 'iters': 'step',
    'clip': 'clip', 'clips': 'clip', 'sample': 'clip', 'samples': 'clip', 'item': 'clip', 'items': 'clip',
    'video': 'clip', 'videos': 'clip', 'q': 'clip',
    'epoch': 'epoch', 'epochs': 'epoch',
    'run': 'run', 'runs': 'run',
    'trial': 'trial', 'trials': 'trial',
}
_TIME_SEC = {
    'ms': 1e-3, 'msec': 1e-3,
    's': 1.0, 'sec': 1.0, 'secs': 1.0, 'second': 1.0, 'seconds': 1.0,
    'm': 60.0, 'min': 60.0, 'mins': 60.0, 'minute': 60.0, 'minutes': 60.0,
    'h': 3600.0, 'hr': 3600.0, 'hrs': 3600.0, 'hour': 3600.0, 'hours': 3600.0,
}
_RATE_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*(steps?|its?|iters?|clips?|samples?|items?|epochs?|runs?|trials?)\s*/\s*'
    r'(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\b',
    re.I,
)
_DUR_PER_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\s*/\s*'
    r'(steps?|its?|iters?|clips?|samples?|items?|epochs?|runs?|trials?|videos?|q)\b',
    re.I,
)
_PLAIN_DUR_RE = re.compile(
    r'^\s*(\d+(?:\.\d+)?)\s*(?:(ms|msec|s|sec|secs|seconds?|min|mins|m|h|hr|hrs|hours?)\b)?'
    r'(?=\s*(?:$|[@(;,]))',
    re.I,
)
_REC_PACKED_RE = re.compile(
    r'(?<![A-Za-z0-9_])(?:packed|k)\s*[:=]\s*(\d+)\b',
    re.I,
)
_STEP_KEYS = ('steps', 'max_steps', 'total_steps', 'train_steps', 'num_steps', 'n_steps')
_HDR_STEPS_RE = re.compile(r'^\s*#\s*(?:max_|total_|train_|num_|n_)?steps\s*=\s*(\d+)\b', re.M | re.I)
_CLI_STEPS_RE = re.compile(
    r'(?<![A-Za-z0-9_-])--(?:(?:max|total|train|num|n)[-_])?(?:steps|iters)(?:=|\s+)(\d+)\b',
    re.I,
)
_WHY_STEPS_RE = re.compile(
    r'(?<!\w)(\d{2,8})\s*steps?\b(?!\s*/\s*(?:epoch|epochs|s|sec|min|m|h|hr)\b)',
    re.I,
)
_WHY_STEPS_IGNORE_PREFIX = re.compile(
    r'(?:every|eval|val|save|log|warmup|warm-up|ckpt|checkpoint|interval|per)\s*$',
    re.I,
)
_WHY_PACKED_RE = re.compile(r'(?:(?<![A-Za-z0-9_])k\s*=\s*(\d+)\s*packed\b|(?<![A-Za-z0-9_])packed\s*[:=]\s*(\d+)\b)', re.I)


def _as_pos_float(v):
    try:
        x = float(str(v).strip())
        return x if math.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None


def _parse_timing_line(raw, default_rate=False):
    if not raw or PLACEHOLDER.search(raw):
        return None
    m_dur = _DUR_PER_RE.search(raw)
    m_rate = _RATE_RE.search(raw)
    pick = None
    if m_dur and (not m_rate or m_dur.start() <= m_rate.start()):
        val = float(m_dur.group(1))
        t_sec = _TIME_SEC.get(m_dur.group(2).lower())
        unit = _UNIT_ALIASES.get((m_dur.group(3) or '').lower())
        if val > 0 and t_sec and unit:
            pick = (val * t_sec, unit)
    elif m_rate:
        val = float(m_rate.group(1))
        unit = _UNIT_ALIASES.get(m_rate.group(2).lower())
        t_sec = _TIME_SEC.get(m_rate.group(3).lower())
        if val > 0 and t_sec and unit:
            pick = (t_sec / val, unit)
    if pick is None:
        m_plain = _PLAIN_DUR_RE.match(raw)
        if m_plain:
            val = float(m_plain.group(1))
            u = (m_plain.group(2) or '').lower()
            if val > 0:
                if u:
                    pick = (val * _TIME_SEC[u], 'step')
                elif default_rate:
                    pick = (1.0 / val, 'step')
                else:
                    pick = (val, 'step')
    if pick is None:
        return None
    pk = None
    m_pk = _REC_PACKED_RE.search(raw)
    if m_pk:
        g = m_pk.group(1)
        if g and int(g) > 0:
            pk = int(g)
    return dict(sec_per_unit=pick[0], unit=pick[1], receipt_packed=pk, raw=raw)


def parse_receipt_timing(text):
    """Parse per-step/clip/epoch/run timing and packed factor K from a receipt (step_s preferred over n1_step_s)."""
    r = parse_receipt(text or '')
    pk_top = as_int(r.get('packed'))
    t = _parse_timing_line(r.get('step_s', ''), default_rate=False)
    if t:
        if t['receipt_packed'] is None and pk_top and pk_top > 0:
            t['receipt_packed'] = pk_top
        t['source'] = 'step_s'
        return t
    t = _parse_timing_line(r.get('n1_step_s', ''), default_rate=True)
    if t:
        if t['receipt_packed'] is None:
            t['receipt_packed'] = pk_top if (pk_top and pk_top > 0) else 1
        t['source'] = 'n1_step_s'
        return t
    return None


def extract_job_steps(script, h=None, raw_job=None):
    """Extract planned step count: explicit field > `# steps=` header > CLI `--steps`/`--max-steps` > `why` text."""
    for src in (raw_job, h):
        if isinstance(src, dict):
            for k in _STEP_KEYS:
                v = as_int(src.get(k))
                if v and v > 0:
                    return v
    if script:
        m = _HDR_STEPS_RE.search(script)
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
        code_only = re.sub(r'(?m)^\s*#.*$', '', script)
        m = _CLI_STEPS_RE.search(code_only)
        if m and int(m.group(1)) > 0:
            return int(m.group(1))
    why = ((raw_job or {}).get('why') if isinstance(raw_job, dict) else None) or ((h or {}).get('why') if isinstance(h, dict) else None) or ''
    if why:
        for m in _WHY_STEPS_RE.finditer(str(why)):
            prefix = str(why)[max(0, m.start() - 24):m.start()]
            if _WHY_STEPS_IGNORE_PREFIX.search(prefix):
                continue
            v = int(m.group(1))
            if v > 0:
                return v
    return None


def extract_job_packed(script, h=None, raw_job=None, d=None):
    """Extract packed run count K: explicit field > `# packed=` directive > `K=N packed` in `why` text."""
    for src in (raw_job, h, d):
        if isinstance(src, dict):
            v = as_int(src.get('packed'))
            if v and v > 0:
                return v
    if script:
        dd = job_directives(script)
        v = as_int(dd.get('packed'))
        if v and v > 0:
            return v
    why = ((raw_job or {}).get('why') if isinstance(raw_job, dict) else None) or ((h or {}).get('why') if isinstance(h, dict) else None) or ''
    if why:
        m = _WHY_PACKED_RE.search(str(why))
        if m:
            g = m.group(1) or m.group(2)
            if g and int(g) > 0:
                return int(g)
    return None


def estimate_receipt_eta_h(rec_path, root, *, packed=None, steps=None, epochs=None, clips=None, base_packed=None):
    """Estimate single-job runtime in hours from receipt step_s * count (scaled by packed); returns None if insufficient."""
    if not rec_path:
        return None
    p = _resolve(str(rec_path), root) if root else os.path.expanduser(str(rec_path))
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            timing = parse_receipt_timing(f.read(16384))
    except OSError:
        return None
    if not timing:
        return None
    unit = timing['unit']
    sec_u = float(timing['sec_per_unit'])
    rec_pk = _as_pos_float(timing.get('receipt_packed')) or _as_pos_float(base_packed)
    job_pk = _as_pos_float(packed)
    pack_factor = 1.0
    pack_note = ''
    if job_pk and rec_pk and abs(job_pk - rec_pk) > 1e-6:
        pack_factor = job_pk / rec_pk
        pack_note = f' x packed {job_pk:g}/{rec_pk:g}'
    if unit == 'step':
        cnt = _as_pos_float(steps)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"receipt {timing['source']}={sec_u:g} s/step{pack_note} x {cnt:g} steps = {expected_h:.2f}h"
    elif unit == 'clip':
        cnt = _as_pos_float(clips)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"receipt {timing['source']}={sec_u:g} s/clip{pack_note} x {cnt:g} clips = {expected_h:.2f}h"
    elif unit == 'epoch':
        cnt = _as_pos_float(epochs)
        if not cnt:
            return None
        expected_h = (sec_u * pack_factor * cnt) / 3600.0
        basis = f"receipt {timing['source']}={sec_u:g} s/epoch{pack_note} x {cnt:g} epochs = {expected_h:.2f}h"
    elif unit == 'run':
        expected_h = (sec_u * pack_factor) / 3600.0
        basis = f"receipt {timing['source']}={sec_u:g} s/run{pack_note} = {expected_h:.2f}h"
    else:
        return None
    if expected_h <= 0:
        return None
    return dict(
        expected_h=expected_h,
        unit=unit,
        sec_per_unit=sec_u,
        receipt_packed=rec_pk,
        job_packed=job_pk,
        pack_factor=pack_factor,
        source=timing['source'],
        basis=basis,
    )


def receipt_eta_mismatch(name, est_h, rec_path, root, *, packed=None, steps=None, epochs=None, clips=None,
                         base_packed=None, ratio_thresh=2.0, allow_run_both_sides=False):
    """Compare declared est_h against receipt-derived duration; return mismatch dict if ratio > ratio_thresh, else None."""
    est_f = _as_pos_float(est_h)
    if not est_f or not rec_path:
        return None
    est = estimate_receipt_eta_h(
        rec_path, root, packed=packed, steps=steps, epochs=epochs, clips=clips, base_packed=base_packed,
    )
    if not est:
        return None
    expected_h = est['expected_h']
    up_ratio = expected_h / est_f
    dn_ratio = est_f / expected_h
    if expected_h > est_f:
        if expected_h < 0.10 or up_ratio <= ratio_thresh:
            return None
        direction = 'underestimate'
        ratio = up_ratio
    else:
        if est['unit'] == 'run' and not allow_run_both_sides:
            return None
        if est_f <= 0.25 or dn_ratio <= ratio_thresh:
            return None
        direction = 'overestimate'
        ratio = dn_ratio
    return dict(
        job=name,
        kind='receipt_eta_mismatch',
        direction=direction,
        declared_est_h=round(est_f, 3),
        receipt_est_h=round(expected_h, 3),
        recommended_est_h=round(expected_h, 2),
        ratio=round(ratio, 2),
        scale_factor=round(expected_h / est_f, 2),
        receipt=str(rec_path),
        basis=est['basis'],
        hint=(
            f"{name} [ETA_RECEIPT_MISMATCH]: declared est_h={est_f:g}h differs by {ratio:.1f}x ({direction}) "
            f"from receipt {rec_path} estimate {expected_h:.2f}h ({est['basis']}); verify and update est_h"
        ),
    )


def _vram_tier(gib, tiers=VRAM_TIERS):
    for t in tiers:
        if gib <= t + 1e-9:
            return float(t)
    return float('inf')


def _tier_label(gib, tiers=VRAM_TIERS):
    t = _vram_tier(gib, tiers)
    return f'{int(t)}G' if t != float('inf') else f'>{int(tiers[-1])}G'


def _next_vram_tier(tier_gib, tiers=VRAM_TIERS):
    for t in tiers:
        if t > tier_gib + 1e-9:
            return float(t)
    return float('inf')


def recommend_vram_plan(
    peak_gib,
    *,
    margin=VRAM_MARGIN_DEFAULT,
    tight_margin=VRAM_TIGHT_MARGIN,
    tiers=VRAM_TIERS,
    weights_gib=None,
    ceil_int=True,
):
    """Jointly compute tier-usable peak cap and reserve margin across perf_gate, runstats, and xctl."""
    pk = float(peak_gib)
    if not math.isfinite(pk):
        raise ValueError("Peak VRAM must be finite")
    if not tiers or any(not math.isfinite(t) or t <= 0 for t in tiers) or tuple(tiers) != tuple(sorted(set(tiers))):
        raise ValueError("VRAM tiers must be positive ascending capacities")
    if any(not math.isfinite(m) or m < 1 for m in (margin, tight_margin)):
        raise ValueError("VRAM reserve factors must be finite and at least 1")
    if weights_gib is not None and (not math.isfinite(weights_gib) or weights_gib < 0):
        raise ValueError("Measured weight memory must be finite and nonnegative")
    if pk <= 0:
        return dict(
            peak_gib=0.0, margin=float(margin), tight_margin=float(tight_margin),
            raw_gpu_gib=0.0, raw_120_gib=0.0, recommended_gib=0.0,
            admitted_tier_gib=float(tiers[0]), admitted_tier_label=_tier_label(tiers[0], tiers),
            tier_usable_peak_max=round(float(tiers[0]) / float(tight_margin), 2),
            tier_clamped=False, headroom_ratio=None,
            next_tier_gib=_next_vram_tier(tiers[0], tiers),
            next_tier_label=_tier_label(_next_vram_tier(tiers[0], tiers), tiers),
        )
    raw = max(1.0, float(math.ceil(pk * float(margin))) if ceil_int else round(pk * float(margin), 1))
    raw_120 = round(pk * float(VRAM_MARGIN_RUNSTATS), 1)
    pt = _vram_tier(pk, tiers)
    wt_ok = weights_gib is None or (pt != float('inf') and pt > float(weights_gib) + 1e-6)
    clamped = bool(pt != float('inf') and raw > pt and pk * float(tight_margin) <= pt + 1e-9 and wt_ok)
    rec = float(pt) if clamped else raw
    if weights_gib is not None and rec <= float(weights_gib) + 1e-6:
        rec = float(math.ceil(float(weights_gib) * float(VRAM_MARGIN_DEFAULT)))
        clamped = False
    adm_tier = _vram_tier(rec, tiers)
    usable_max = round(adm_tier / float(tight_margin), 2) if adm_tier != float('inf') else None
    nxt = _next_vram_tier(adm_tier, tiers) if adm_tier != float('inf') else float('inf')
    return dict(
        peak_gib=round(pk, 3),
        margin=float(margin),
        tight_margin=float(tight_margin),
        raw_gpu_gib=raw,
        raw_120_gib=raw_120,
        recommended_gib=rec,
        admitted_tier_gib=adm_tier,
        admitted_tier_label=_tier_label(rec, tiers),
        tier_usable_peak_max=usable_max,
        tier_clamped=clamped,
        headroom_ratio=round(rec / pk, 3),
        next_tier_gib=nxt,
        next_tier_label=_tier_label(nxt, tiers) if nxt != float('inf') else f'>{int(tiers[-1])}G',
    )


def recommend_vram_gib(peak_gib, *, weights_gib=None):
    """Recommend ceil(peak * 1.15), clamped to the current card tier when peak * 1.08 still fits within it."""
    return recommend_vram_plan(peak_gib, weights_gib=weights_gib)['recommended_gib']


def format_vram_tier_advice(plan):
    """Render concise joint tier-cap x margin admission advice for submitter/receipt/gate messages."""
    if not isinstance(plan, dict) or not plan.get('peak_gib'):
        return ''
    pk = float(plan['peak_gib'])
    rec = float(plan['recommended_gib'])
    lbl = plan.get('admitted_tier_label') or _tier_label(rec)
    umax = plan.get('tier_usable_peak_max')
    hr = plan.get('headroom_ratio')
    pct_s = f'+{(hr - 1.0) * 100:.1f}%' if isinstance(hr, (int, float)) and hr >= 1.0 else ''
    nxt = plan.get('next_tier_label') or ''
    if plan.get('tier_clamped'):
        return (
            f"admitted tier {lbl} (--gpu-gib {rec:g}): peak {pk:g} GiB, 1.15x/1.2x={plan['raw_gpu_gib']:g}/{plan['raw_120_gib']:g} GiB "
            f"crosses {lbl}, clamped inside safe peak cap {umax:g} GiB (headroom {pct_s}); "
            f"if longer sequences need {nxt}, record vram_peak[seq=<len>] in receipt"
        )
    umax_s = f" (in-tier safe peak cap {umax:g} GiB)" if umax else ''
    return f"admitted tier {lbl} (--gpu-gib {rec:g}): peak {pk:g} GiB x {plan['margin']:g} -> {rec:g} GiB{umax_s}"


def receipt_effective_busy(path, root, *, for_concurrency_inference=False):
    """Return effective receipt GPU busy fraction (compatible with xctl telemetry attachment)."""
    _ = for_concurrency_inference
    return receipt_busy(path, root)


_SLOT_DENOM_RE = re.compile(r'/\s*(\d+(?:\.\d+)?)\s*(GiB|GB|G)?\b', re.I)
_VRAM_KV_DENOM_RE = re.compile(r'vram\s*=\s*\d+(?:\.\d+)?\s*/\s*(\d+(?:\.\d+)?)\s*(GiB|GB|G)?\b', re.I)
_ZERO_SYNC_RE = re.compile(r'(?:(?:sync_guard|zero_sync_guard)\s*[:=]\s*)?ZERO_SYNC_GUARD_OK')


def receipt_slot_gib(path, root, *, explicit_only=False):
    """Extract GPU slot capacity in GiB from receipt (`slot_gib:`, `vram_peak: X/Y`, or `n1_step_s: ... vram=X/Y`)."""
    raw_slot = receipt_field(path, root, 'slot_gib')
    if raw_slot:
        m = re.search(r'(\d+(?:\.\d+)?)', raw_slot)
        if m:
            val = float(m.group(1))
            if 0 < val <= 1024.0:
                return val
    if explicit_only:
        return None
    raw_vp = receipt_field(path, root, 'vram_peak')
    if raw_vp:
        m = _SLOT_DENOM_RE.search(raw_vp)
        if m:
            val = float(m.group(1))
            if 0 < val <= 1024.0:
                return val
    raw_n1 = receipt_field(path, root, 'n1_step_s')
    if raw_n1:
        m = _VRAM_KV_DENOM_RE.search(raw_n1)
        if m:
            val = float(m.group(1))
            if 0 < val <= 1024.0:
                return val
    return None


def receipt_has_zero_sync_guard(path, root):
    """Return True if receipt records runtime `ZERO_SYNC_GUARD_OK` (from `torch.cuda.set_sync_debug_mode(2)`)."""
    if not path:
        return False
    p = path if os.path.isabs(path) else (os.path.join(root, path) if root else path)
    try:
        with open(p, encoding='utf-8', errors='replace') as f:
            return any(_ZERO_SYNC_RE.fullmatch(line.strip()) for line in f)
    except OSError:
        return False


def validate_probe_receipt_zero_valley(receipt_path, root=None, *, slot_gib=None, waiver=None, name='perf_probe'):
    """Check single-slot probe receipt against zero-valley packing bounds:
    fail when vram_peak < 0.80 * slot_gib AND gpu_busy < 0.65 unless justified by explicit waiver.
    """
    base = root or (os.path.dirname(os.path.abspath(receipt_path)) if receipt_path else '')
    rel = receipt_path
    pk = receipt_vram_peak(rel, base)
    busy = receipt_effective_busy(rel, base)
    sg = float(slot_gib) if isinstance(slot_gib, (int, float)) and slot_gib > 0 else receipt_slot_gib(rel, base)
    has_sync = receipt_has_zero_sync_guard(rel, base)
    probs, exempts = [], []
    eff_waiver = (waiver or '').strip()
    if not exempt_ok(eff_waiver):
        for rk in ('underpacked_waiver', 'serial_reason', 'decouple_reason'):
            rv = (receipt_field(rel, base, rk) or '').strip()
            if exempt_ok(rv) and not PLACEHOLDER.search(rv):
                eff_waiver = rv
                break
    if (pk is not None and sg is not None and sg > 0 and busy is not None
            and pk < UNDERPACKED_VRAM_FRAC * sg - 1e-9 and busy < UNDERPACKED_BUSY_MIN - 1e-9):
        if exempt_ok(eff_waiver):
            exempts.append(('underpacked_waiver', eff_waiver))
        else:
            probs.append(
                f'{name} [UNDERPACKED_SINGLE_SLOT_PROBE]: single-slot receipt {rel} uses '
                f'vram_peak={pk:g}/{sg:g} GiB ({pk / sg:.0%} < {UNDERPACKED_VRAM_FRAC:.0%}) '
                f'and gpu_busy={busy:.2f} < {UNDERPACKED_BUSY_MIN:.2f}; '
                f'autotune micro-batch / eval chunk to fill usable VRAM (<=88%) or increase batching, '
                f'or provide an explicit `# underpacked_waiver=<reason>` / receipt `underpacked_waiver: <reason>`'
            )
    return dict(
        ok=not probs,
        problems=probs,
        exempts=exempts,
        vram_peak=pk,
        slot_gib=sg,
        gpu_busy=busy,
        zero_sync_guard=has_sync,
    )


_VER_TAIL = re.compile(r'(?:-(?:v|r|c)\d+[a-z]?)+$')  # Strip resubmission suffixes (-v3a, -r30b, -c4) before family normalization
_SMOKE = re.compile(r'(^|[-_.])smoke($|[-_.])', re.I)


def fam_root(name):
    """Family root shared with gpu_idle_guard: strip trailing version suffixes, then apply schema family rules."""
    return _family(_VER_TAIL.sub('', name or ''))


def is_probe(name, d):
    return str(d.get('perf_probe') or '').strip().lower() in ('1', 'yes', 'true', 'on') or bool(_SMOKE.search(name or ''))


def state_dir():
    """Where x-sched keeps its records."""
    return os.path.expanduser(os.environ.get('XK_STATE_DIR') or '~/.xkernel')


def idle_families(ws=None):
    try:
        with open(os.path.join(ws or state_dir(), '_xpool', 'perf', 'idle_families.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def receipt_problems(path, root, keys=KEYS):
    p = path if os.path.isabs(path) else os.path.join(root, path)
    if not os.path.isfile(p):
        return [f'receipt file {path} does not exist on submission host (resolved relative to {root})']
    with open(p, encoding='utf-8', errors='replace') as f:
        r = parse_receipt(f.read())
    bad = {k: 'missing or still a placeholder' for k in keys if not r.get(k) or PLACEHOLDER.search(r[k])}
    for k in keys:
        ok, msg = RECEIPT_CHECKS.get(k, (lambda v: True, ''))
        if k not in bad and not ok(r[k]):
            bad[k] = msg
    return [f'{path}: {k} {msg}' for k, msg in bad.items()]


def _elastic_pack_allowed(name, d, root, free_cards=None, n_train_small=0):
    """Allow packed=1..7 without pack_exempt when single-process GPU saturation or idle card headroom is proven.

    Allowed when any condition holds:
    1) Job is a perf probe (`# perf_probe=1` or `-smoke`);
    2) Receipt measures `gpu_busy >= 0.70` or `vram_peak >= 12.0 GiB`;
    3) Completely free GPUs `free_cards >= n_train_small` and receipt measures `gpu_busy >= BUSY_MIN`.
    """
    if is_probe(name, d):
        return True
    rec = (d.get('perf_receipt') or '').split()[0] if (d.get('perf_receipt') or '').strip() else ''
    if not rec or not root:
        return False
    b = receipt_busy(rec, root)
    pk = receipt_vram_peak(rec, root)
    if (b is not None and b >= ELASTIC_PACK_BUSY) or (pk is not None and pk >= ELASTIC_PACK_VRAM_GIB):
        return True
    if free_cards is not None and n_train_small >= 1 and int(free_cards) >= int(n_train_small) and b is not None and b >= BUSY_MIN:
        return True
    return False


def kind_problems(name, h, d, n_eval, root=None, free_cards=None, n_train_small=0):
    """Validate per-kind job rules -> (problems, exempts[(rule, reason)], warnings, kind|None)."""
    probs, ex, warn = [], [], []
    kind = (d.get('kind') or '').strip().lower()
    if not kind:
        if exempt_ok(d.get('kind_exempt')):
            return probs, [('kind_exempt', d['kind_exempt'])], warn, None
        sug = suggest_kind(name, h.get('_script', ''), h)
        return [f'{name}: missing `# kind=` ({" | ".join(KINDS)}; suggested `# kind={sug}`: {KIND_RULES[sug]["desc"]}). '
                f'Set `# kind_exempt=<reason>` only for justified exceptions (logged and alerted)'], ex, warn, None
    if kind not in KIND_RULES:
        return [f'{name}: invalid kind={kind}; must be one of {" | ".join(KINDS)}'], ex, warn, None
    rule, gpu = KIND_RULES[kind], float(h.get('gpu_gib') or 0)
    if not rule['gpu'] and gpu > 0:
        probs.append(f'{name}: kind={kind} requested GPU (--gpu-gib {gpu:g}); change kind or set --gpu-gib 0')
    if rule.get('pack'):
        k, rng = as_int(d.get('packed')), (d.get('pack_rng') or '').strip().lower()
        if k is not None and k >= PACK_MIN:
            if rng not in PACK_RNG:
                probs.append(f'{name}: packed={k} requires `# pack_rng=per-run` (independent per-run sampling/augmentation/dropout streams) '
                             f'or `# pack_rng=init-only` (only initialization seeds differ)')
            if k > PACK_MAX:
                warn.append(f'{name}: packed={k} > {PACK_MAX}; verify VRAM and per-run speed are not degraded')
        elif k is not None and 1 <= k < PACK_MIN and _elastic_pack_allowed(name, d, root, free_cards, n_train_small):
            if k >= 2 and rng not in PACK_RNG:
                probs.append(f'{name}: packed={k} requires `# pack_rng=per-run` or `# pack_rng=init-only`')
        elif exempt_ok(d.get('pack_exempt')):
            dz_prob = _dead_zone_pack_exempt_problem(name, d, root, h)
            if dz_prob:
                probs.append(dz_prob)
            else:
                ex.append(('pack_exempt', d['pack_exempt']))
        else:
            probs.append(f'{name}: kind=train-small must pack {PACK_MIN}-{PACK_MAX} runs per process: add `# packed=K` + `# pack_rng=per-run|init-only` '
                         f'(auto-allows `# packed=1..{PACK_MIN - 1}` when receipt measures gpu_busy>={ELASTIC_PACK_BUSY:.2f} or vram_peak>={ELASTIC_PACK_VRAM_GIB:g} GiB, '
                         f'or when free_cards >= shards with gpu_busy>={BUSY_MIN:.2f}); '
                         f'otherwise specify `# pack_exempt=<reason: dependent runs / dynamic shapes / card saturated>`')
    elif rule.get('gpu') and exempt_ok(d.get('pack_exempt')):
        dz_prob = _dead_zone_pack_exempt_problem(name, d, root, h)
        if dz_prob:
            probs.append(dz_prob)
    if rule.get('ckpts'):
        n, parent = as_int(d.get('ckpts')), max(as_int(d.get('parent_ckpts')) or 0, n_eval)
        if exempt_ok(d.get('ckpt_exempt')):
            ex.append(('ckpt_exempt', d['ckpt_exempt']))
        elif n is None:
            probs.append(f'{name}: kind=eval requires `# ckpts=N` (checkpoints evaluated per process) or `# ckpt_exempt=<reason>`')
        elif parent >= rule['ckpts'] and n < rule['ckpts']:
            probs.append(f'{name}: batch has {parent} checkpoints but job evaluates only {n}; '
                         f'evaluate at least {rule["ckpts"]} per process (load model/data once) or add `# ckpt_exempt=<reason>`')
    if rule.get('workers'):
        w, cpu = (d.get('workers') or '').strip(), as_int(h.get('cpu')) or 1
        if not w:
            probs.append(f'{name}: kind=cpu requires `# workers=` (matching --cpu {cpu} or $XP_CPU)')
        elif not re.fullmatch(r'\$?\{?XP_CPU\}?|auto', w, re.I):
            if as_int(w) != cpu:
                probs.append(f'{name}: # workers={w} does not match requested --cpu {cpu}; align them or use $XP_CPU')
            elif cpu == 1:
                warn.append(f'{name}: workers=1 single process; increase --cpu and scale with $XP_CPU if parallelizable')
    if rule.get('concurrency'):
        c = as_int(d.get('concurrency'))
        if c is not None and c >= rule['concurrency']:
            pass
        elif exempt_ok(d.get('concurrency_exempt')):
            ex.append(('concurrency_exempt', d['concurrency_exempt']))
        else:
            probs.append(f'{name}: kind=api requires `# concurrency=N` (N>={rule["concurrency"]} async/thread pool) '
                         f'or `# concurrency_exempt=<reason: rate limit / serial dependency>`')
    # Warn API jobs without incremental output streaming so interruptions do not lose paid responses.
    if 'api' in re.split(r'[,\s]+', kind) and not d.get('stream_predictions'):
        warn.append(f'{name}: kind=api should declare `# stream_predictions=<predictions.jsonl>` '
                    f'and append+flush+fsync each response with resume-skip on startup to avoid losing paid API calls on interruption')
    return probs, ex, warn, kind


def merged_headers(specs, header_fn):
    """Overlay submission parameters onto parsed script headers so checks match what the hub receives."""
    out = []
    for sp in specs:
        h = dict(header_fn(sp.get('script') or ''))
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        out.append(h)
    return out


RECEIPT_HOWTO = ('Write a performance receipt (`key: value` per line) with measured gpu_busy (>=0.5), '
                 'cpu_util (avg_cores/$XP_CPU; rejected if <0.7 while gpu_busy <0.5), vram_peak, step_s, and checklist '
                 + ' / '.join(OPT_KEYS) + ' (`on` or `n/a -- <reason>`); add `# perf_receipt=<path>` in the job header '
                 '(shared per family). Run a short probe first with `# perf_probe=1` (<=0.5 GPU-h, <=2 per family/card/day).')


def _probe_count(tasks, card, root, now):
    n = 0
    for name, t in (tasks or {}).items():
        if (t.get('card') or '') == card and fam_root(name) == root and now - float(t.get('submit_ts') or 0) <= PROBE_WINDOW_S \
                and (str(t.get('perf_probe') or '') in ('1', 'True', 'true') or _SMOKE.search(name)):
            # Do not charge cancelled probes that never ran a single attempt against the daily quota.
            if t.get('state') == 'cancelled' and not t.get('tries'):
                continue
            n += 1
    return n


def _job_est_h(h, *, is_probe_job=False):
    raw_h = h.get('est_h')
    if raw_h is not None and str(raw_h).strip() != '':
        try:
            return float(raw_h)
        except (TypeError, ValueError):
            pass
    raw_s = h.get('est_s')
    if raw_s is not None and str(raw_s).strip() != '':
        try:
            return float(raw_s) / 3600.0
        except (TypeError, ValueError):
            pass
    return None if is_probe_job else 1.0


def _signed_probe_bypass_reason():
    if os.environ.get('XSCHED_REQUIRE_SIGNED_PROBE', '1').strip() == '0':
        return 'XSCHED_REQUIRE_SIGNED_PROBE=0'
    leg = os.environ.get('XSCHED_ALLOW_LEGACY_RECEIPT', '').strip().lower()
    if leg in ('1', 'true', 'yes', 'on'):
        return f'XSCHED_ALLOW_LEGACY_RECEIPT={leg}'
    return ''


def _signed_probe_enforced(d, rec, root, kind=''):
    rec_abs = _resolve(rec, root) if (rec and root) else rec
    is_json = bool(rec and _probe_gate.is_signed_receipt_candidate(rec_abs))
    opted_in = (
        str(d.get('perf_runner') or '').strip().lower() == 'train_runner'
        or str(d.get('signed_probe') or '').strip().lower() in ('1', 'true', 'yes', 'on')
    )
    kind_s = str(kind or d.get('kind') or '').strip().lower()
    # kind=llm-serve runs HTTP serving engines (vLLM/SGLang) rather than PyTorch train_runner,
    # so it uses the serving receipt gate unless a signed JSON receipt or opt-in is supplied.
    default_req = (kind_s != 'llm-serve') and (not _signed_probe_bypass_reason())
    return (is_json or opted_in or default_req), is_json, rec_abs, opted_in


def _check_signed_probe_for_job(name, h, d, rec, root, *, batch_count=1):
    rec_abs = _resolve(rec, root) if (rec and root) else (rec or None)
    is_json = bool(rec and _probe_gate.is_signed_receipt_candidate(rec_abs))
    sp_raw = (d.get('probe_script') or '').strip()
    sp_abs = _resolve(sp_raw, root) if (sp_raw and root) else (sp_raw or None)
    slot_raw = _as_pos_float(h.get('slot_gib'))
    res = _probe_gate.check_probe_receipt(
        rec_abs,
        script_path=sp_abs,
        est_h=_job_est_h(h, is_probe_job=is_probe(name, d)),
        batch_count=batch_count,
        gpu_count=max(1, int(h.get('gpus') or 1)),
        pack_exempt=d.get('pack_exempt'),
        slot_gib=slot_raw,
        require_signed=True,
    )
    code_tag = ','.join(res['codes']) if res['codes'] else 'PROBE_RECEIPT'
    formatted = [f'{name} [{code_tag}]: {msg}' for msg in res['problems']]
    return res, is_json, formatted


def _dead_zone_pack_exempt_problem(name, d, root, h):
    rec = (d.get('perf_receipt') or '').split()[0] if (d.get('perf_receipt') or '').strip() else ''
    if not rec or not root:
        return None
    if _probe_gate.is_signed_receipt_candidate(_resolve(rec, root)):
        return None
    pk = receipt_vram_peak(rec, root)
    sg = _as_pos_float(h.get('slot_gib')) or receipt_slot_gib(rec, root)
    if pk is not None and sg is not None and sg > 0:
        frac = pk / sg
        lo, hi = _probe_gate.DEAD_ZONE
        if lo <= frac <= hi:
            return (
                f'{name} [PACK_DEAD_ZONE_UNPROVEN]: vram_frac={frac:.3f} is in packing dead zone '
                f'[{lo:.2f}, {hi:.2f}]; free-text # pack_exempt={d.get("pack_exempt")!r} is rejected '
                f'(requires signed JSON receipt with valid two_slot_evidence)'
            )
    return None


def all_gpu_problems(specs, hs, ds, root, tasks=None, now=None, ws=None, batch_gpu_h=None):
    """Validate performance receipts, probe quotas, idle-family re-verification, CPU utilization, and VRAM bounds.

    Returns (problems, warnings, exempts).
    """
    now = now or time.time()
    tot_gpu_h = float(batch_gpu_h) if batch_gpu_h is not None else sum(job_gpu_h(h) for h in hs)
    n_gpu_jobs = sum(1 for hh in hs if float(hh.get('gpu_gib') or 0) > 0)
    probs, grace, ex = [], [], []
    idle = idle_families(ws)
    cache, probes, missing = {}, {}, []
    bypass_reason = _signed_probe_bypass_reason()
    bypass_warned = False
    for sp, h, d in zip(specs, hs, ds):
        name = sp.get('name', '?')
        if float(h.get('gpu_gib') or 0) <= 0:
            continue
        froot, card = fam_root(name), (h.get('card') or '')
        rec = (d.get('perf_receipt') or '').split()
        rec = rec[0] if rec else ''
        mark = idle.get(froot)
        job_batch = max(n_gpu_jobs, max(1, int(h.get('items') or 1)))
        job_kind = (d.get('kind') or h.get('kind') or '').strip().lower()
        enforced, is_json, rec_abs, opted_in = _signed_probe_enforced(d, rec, root, kind=job_kind)
        if bypass_reason and not bypass_warned and not is_json and not opted_in:
            print(f'perf_gate: WARNING signed probe receipt enforcement bypassed ({bypass_reason})', file=sys.stderr)
            bypass_warned = True
        if is_probe(name, d):
            gh = job_gpu_h(h)
            if gh > PROBE_MAX_GPU_H + 1e-9:
                probs.append(f'{name}: perf probe estimated {gh:.2f} GPU-h > {PROBE_MAX_GPU_H}: shorten the probe '
                             f'(fewer steps/samples) or submit a full job with `# perf_receipt=`')
            k = (card, froot)
            if k not in probes:
                probes[k] = _probe_count(tasks, card, froot, now)
            probes[k] += 1
            if probes[k] > PROBE_MAX_PER_FAMILY:
                px = str(d.get('probe_exempt') or '').strip()
                if exempt_ok(px):
                    ex.append(('probe_exempt', px))
                else:
                    probs.append(f'{name}: family {froot} on card {card or "-"} already used {probes[k] - 1} perf probes in 24h '
                                 f'(limit {PROBE_MAX_PER_FAMILY}): write `# perf_receipt=` from probe results, or add `# probe_exempt=<reason >=4 chars>` if prior probes failed without metrics')
            if rec and (is_json or opted_in):
                res, _, s_probs = _check_signed_probe_for_job(name, h, d, rec, root, batch_count=job_batch)
                grace.extend(w for w in res['warnings'] if w not in grace)
                probs.extend(x for x in s_probs if x not in probs)
            elif rec and int(h.get('gpus') or 1) <= 1:
                waiver = (d.get('underpacked_waiver') or d.get('perf_exempt') or d.get('vram_exempt') or d.get('pack_exempt') or '').strip()
                pv = validate_probe_receipt_zero_valley(rec, root, waiver=waiver, name=name)
                probs.extend(pv['problems'])
                for item in pv['exempts']:
                    if item not in ex:
                        ex.append(item)
            continue
        if enforced and (not mark or is_json):
            res, is_json_r, s_probs = _check_signed_probe_for_job(name, h, d, rec, root, batch_count=job_batch)
            grace.extend(w for w in res['warnings'] if w not in grace)
            if mark and is_json_r:
                first = float(mark.get('first_ts') or 0)
                if not os.path.isfile(rec_abs) or os.path.getmtime(rec_abs) < first:
                    probs.append(f'{name}: family {froot} was flagged GPU-idle; signed receipt {rec} predates idle mark or is missing')
                    continue
            if not res['ok']:
                probs.extend(x for x in s_probs if x not in probs)
                continue
            if is_json_r or res['verdict'] == 'EXEMPT_FAST_PROBE':
                continue
        if mark:  # Families flagged idle at runtime must provide a receipt updated after the idle mark.
            first = float(mark.get('first_ts') or 0)
            ev = (mark.get('evidence') or [{}])[-1]
            why = (f'family {froot} was flagged GPU-idle at {time.strftime("%m-%d %H:%M", time.localtime(first))} '
                   f'({ev.get("task", "?")}: gpu_busy={ev.get("gpu_busy")}, cpu={ev.get("cores")}/{ev.get("granted")})')
            p = _resolve(rec, root) if rec else ''
            if not rec:
                probs.append(f'{name}: {why}; fix the bottleneck and include `# perf_receipt=<updated receipt>` with `gpu_busy >= {BUSY_MIN}`. '
                             f'Measure the fix first using a short `# perf_probe=1` run.')
                continue
            if not os.path.isfile(p) or os.path.getmtime(p) < first:
                probs.append(f'{name}: {why}; receipt {rec} {"does not exist" if not os.path.isfile(p) else "predates the idle mark"}, '
                             f'so re-measure after fixing and update the receipt (gpu_busy >= {BUSY_MIN})')
                continue
            b = receipt_busy(rec, root)
            kind_s = str(h.get('kind') or '').strip().lower()
            exempt_s = str(h.get('perf_exempt') or '').strip()
            serial_s = receipt_field(rec, root, 'serial_reason') if rec else ''
            scale_ready = str(receipt_field(rec, root, 'scale_out_ready') or '').strip().lower() == 'true' if rec else False
            eval_ok = (kind_s == 'eval' and b is not None and b >= 0.15 and bool(exempt_s) and bool(serial_s) and scale_ready)
            if (b is None or b < BUSY_MIN) and not eval_ok:
                probs.append(f'{name}: {why}; receipt {rec} has gpu_busy={b} < {BUSY_MIN}: parallelize decoding/preprocessing, '
                             f'move transforms to GPU/cache, tune DataLoader num_workers~=$XP_CPU or request concurrency until gpu_busy >= {BUSY_MIN}')
                continue
        bad = []
        if not rec:
            missing.append(name)
        else:
            if rec not in cache:
                cache[rec] = receipt_problems(rec, root, ALL_KEYS + OPT_KEYS)
            bad = list(cache[rec])
            b = receipt_busy(rec, root)
            cu = None
            cpu_bad = []
            if not bad:
                cu_raw = receipt_field(rec, root, 'cpu_util')
                cu = _ratio_val(cu_raw) if cu_raw and not PLACEHOLDER.search(cu_raw) else None
                serial = receipt_field(rec, root, 'serial_reason')
                if cu is None:
                    cpu_bad = [f'{name}: receipt {rec} is missing cpu_util (measured avg_cores/$XP_CPU, e.g. `cpu_util: 13.1/16`, '
                               f'from receipt cpu_cores_avg / cpu_granted)']
                elif cu < CPU_UTIL_MIN and (b is None or b < BUSY_MIN) and not (serial and SERIAL_OK.match(serial)):
                    cpu_bad = [f'{name}: receipt {rec} measures cpu_util={cu:.2f} < {CPU_UTIL_MIN} and gpu_busy={b} < {BUSY_MIN} '
                               f'(both CPU and GPU underutilized): parallelize CPU work with $XP_CPU workers, prefetch/vectorize, and batch GPU inference; '
                               f'if genuinely non-parallelizable, document `serial_reason: <reason >=8 chars>` in the receipt and add `# perf_exempt=`']
            if not bad and b is not None and b < BUSY_MIN:
                cpu_bound_big = (b < CPU_BOUND_BUSY_MAX
                                 and cu is not None and cu >= CPU_UTIL_MIN and tot_gpu_h >= CPU_BOUND_EXEMPT_GPU_H)
                if cpu_bound_big:
                    dec = receipt_field(rec, root, 'decouple_reason')
                    dec_ok = bool(dec and not PLACEHOLDER.search(dec) and DECOUPLE_OK.match(dec.strip()))
                    if exempt_ok(d.get('perf_exempt')) and dec_ok:
                        if ('perf_exempt', d['perf_exempt']) not in ex:
                            ex.append(('perf_exempt', d['perf_exempt']))
                    else:
                        bad = [f'{name}: receipt {rec} measures gpu_busy={b} < {CPU_BOUND_BUSY_MAX} with cpu_util={cu:.2f} >= {CPU_UTIL_MIN} '
                               f'(CPU-bound GPU noisy neighbor) and batch is {tot_gpu_h:.1f} GPU-h >= {CPU_BOUND_EXEMPT_GPU_H:g}: '
                               f'decouple GPU forward pass from CPU postprocessing/decoding via `x_sched/perf_kit/gpu_handoff.py` '
                               f'(two-stage or three-stage plan with --gpu-gib 0 CPU stages) or decouple LLM serving from CPU sandboxes; '
                               f'if physically inseparable, add `decouple_reason: <reason >=8 chars>` to the receipt and keep `# perf_exempt=`']
                elif exempt_ok(d.get('perf_exempt')):
                    if ('perf_exempt', d['perf_exempt']) not in ex:
                        ex.append(('perf_exempt', d['perf_exempt']))
                else:
                    bad = [f'{name}: receipt {rec} measures gpu_busy={b} < {BUSY_MIN}: optimize per checklist first, '
                           f'or add `# perf_exempt=<reason>` if genuinely I/O-bound (logged and alerted)']
            vram_bad = []
            if not bad:
                req_gib = float(h.get('gpu_gib') or 0)
                pk, wt_gib, matched_prof, mismatch_note = receipt_vram_profile_for(
                    rec, root, name=name, script=sp.get('script', ''), h=h,
                )
                if wt_gib is not None and req_gib > 0 and req_gib <= wt_gib + 1e-6:
                    min_req = max(recommend_vram_gib(pk) if pk is not None else 0.0, float(math.ceil(wt_gib * 1.15)))
                    if exempt_ok(d.get('vram_exempt')):
                        if ('vram_exempt', d['vram_exempt']) not in ex:
                            ex.append(('vram_exempt', d['vram_exempt']))
                    else:
                        vram_bad = [
                            f'{name}: model weights exceed request -- --gpu-gib {req_gib:g} <= receipt {rec} weights_gib={wt_gib:g} GiB '
                            f'(no headroom for KV cache/activations); raise --gpu-gib to >={min_req:g} GiB'
                        ]
                elif pk is not None and req_gib > 0:
                    sug = recommend_vram_gib(pk)
                    if wt_gib is not None and sug <= wt_gib + 1e-6:
                        sug = float(math.ceil(wt_gib * 1.15))
                    big_over = (req_gib > max(pk * VRAM_OVER_X, pk + VRAM_OVER_DIFF)) and (req_gib - sug >= VRAM_OVER_DIFF)
                    cross_tier = (_vram_tier(sug) < _vram_tier(req_gib)) and (req_gib > pk * VRAM_CROSS_X)
                    if big_over or cross_tier:
                        if exempt_ok(d.get('vram_exempt')):
                            if ('vram_exempt', d['vram_exempt']) not in ex:
                                ex.append(('vram_exempt', d['vram_exempt']))
                        elif mismatch_note:
                            warn_m = (
                                f'{name} [VRAM_RECEIPT_MISMATCH]: receipt {rec} (vram_peak={pk:g} GiB) does not match this job '
                                f'({mismatch_note}); skipped clamping to {sug:g} GiB. '
                                f'Add per-config `vram_peak[<model>/<dtype>/<max_len>]: ...` entries or measure a matching receipt'
                            )
                            if warn_m not in grace:
                                grace.append(warn_m)
                        else:
                            why_tag = 'cross-tier overbook' if cross_tier else 'excessive overbook'
                            prof_s = f' (profile {matched_prof})' if matched_prof else ''
                            vram_bad = [
                                f'{name}: VRAM {why_tag} -- requested --gpu-gib {req_gib:g} ({_tier_label(req_gib)} tier), '
                                f'while receipt {rec}{prof_s} measured vram_peak={pk:g} GiB; recommend {sug:g} GiB ({_tier_label(sug)} tier). '
                                f'The scheduler auto-escalates on GPU OOM (hub.gpu_oom_escalate without spending retries). '
                                f'For multi-config receipts use `vram_peak[<model>/<dtype>/<max_len>]: ...`, '
                                f'or add `# vram_exempt=<reason >=4 chars>` if full-scale batch/seq exceeds the probe'
                            ]
                    elif req_gib + 1e-6 < pk and not exempt_ok(d.get('vram_exempt')):
                        warn_u = (f'{name}: requested --gpu-gib {req_gib:g} is below receipt {rec} vram_peak={pk:g} GiB '
                                  f'(recommend >={sug:g} GiB); co-location hard cap may trigger OOM_QUOTA retries')
                        if warn_u not in grace:
                            grace.append(warn_u)
                if not vram_bad and int(h.get('gpus') or 1) <= 1 and b is not None and pk is not None:
                    expl_slot = receipt_slot_gib(rec, root, explicit_only=True)
                    any_slot = expl_slot or receipt_slot_gib(rec, root)
                    is_excl = str(h.get('exclusive_gpu') or '0').strip().lower() in ('1', 'true', 'yes')
                    whole_slot = bool(expl_slot) or (
                        any_slot is not None and any_slot > 0
                        and (is_excl or req_gib >= UNDERPACKED_VRAM_FRAC * any_slot - 1e-9)
                    )
                    if whole_slot and any_slot is not None:
                        waiver = (d.get('underpacked_waiver') or d.get('perf_exempt') or d.get('vram_exempt') or d.get('pack_exempt') or '').strip()
                        pv = validate_probe_receipt_zero_valley(rec, root, slot_gib=any_slot, waiver=waiver, name=name)
                        vram_bad.extend(pv['problems'])
                        for item in pv['exempts']:
                            if item not in ex:
                                ex.append(item)
            bad = bad + cpu_bad + vram_bad
        if bad:
            probs.extend(x for x in bad if x not in probs)
    if missing:
        msg = (f'{len(missing)} GPU job(s) ({", ".join(missing[:4])}{"..." if len(missing) > 4 else ""}) missing `# perf_receipt=<path>`. '
               + RECEIPT_HOWTO)
        probs.append(msg)
    return probs, grace, ex


def _nas_cp_regex():
    extra = []
    try:
        from ..kernel import cluster as cl
        for r in (cl.load_cluster_profile().get('extra_abs_roots') or ()):
            s = str(r).strip('/')
            if s and '\\' not in s:
                extra.append(f'/{re.escape(s)}/')
    except Exception:  # noqa: BLE001
        pass
    parts = ['/storage/', '/mnt/nas/', *extra, 'site-packages', 'toolbox', r'\.envpack', r'\.venv\b']
    return re.compile(r'\bcp\s+-[a-zA-Z]*[arR][a-zA-Z]*\s+[^\n]*(?:' + '|'.join(parts) + r')')


# Fast (<50ms) static source anti-pattern checks run at submission time.
_PY_REF_RE = re.compile(r'(?:^|[\s"\'])([A-Za-z0-9_./-]+\.py)\b')
_ANTIPATTERNS = (
    (
        'no_bytecode',
        re.compile(r'\bPYTHONDONTWRITEBYTECODE\s*=\s*["\']?1\b'),
        'Do not set PYTHONDONTWRITEBYTECODE=1 (causes slow cold starts on shared filesystems; the agent already redirects .pyc to local /tmp)',
    ),
    (
        'video_auto_threads',
        re.compile(r'thread_type\s*=\s*["\'](?:AUTO|FRAME)["\']'),
        'Avoid thread_type="AUTO" or "FRAME" in video decode (causes CPU spin or FFmpeg av_log GIL deadlocks on early close); use single-threaded decode, x_sched.perf_kit.video_roi.iter_nvdec_roi_frames, or run_dynamic_pool',
    ),
    (
        'fullframe_rgb48_rot90',
        re.compile(r'rgb48le.{0,1200}rot90|rot90.{0,1200}rgb48le', re.S),
        'Full-frame rgb48le conversion combined with np.rot90 wastes >90% background pixel work; crop ROI first with x_sched.perf_kit.video_roi.yuv420_roi_to_rgb8',
    ),
    (
        'nas_cp_tree',
        _nas_cp_regex(),
        'Do not run recursive cp -a/-r over shared storage or virtualenv trees at runtime (NFS metadata storm); pre-pack as .tar.zst and stream-extract via x_sched.perf_kit.shared_vllm.stage_bundle_to_local_tmp',
    ),
)


_VLLM_INVOKE_RE = re.compile(r'\bvllm\s+serve\b|\bvllm\.entrypoints\b|\bvllm\.LLM\s*\(')
_VLLM_EXPLICIT_KV_RE = re.compile(r'--kv-cache-memory-bytes\b|\bkv_cache_memory_bytes\b|\bnum_gpu_blocks_override\b|\bbuild_vllm_cmd\b')
_PYAV_DECODE_RE = re.compile(r'\b(?:import\s+av\b|from\s+av\s+import\b|av\.open\s*\()')
_NVDEC_ROI_RE = re.compile(r'\b(?:video_roi|iter_nvdec_roi_frames|nvdec)\b', re.I)
_STAGE_ENV_RE = re.compile(r'\b(?:XK_STAGE_[A-Za-z0-9_]*|XK_STAGE_PATHS|XP_DATA)\b')


def _collect_script_sources(script, root):
    sources = [('job_script', script or '')]
    if root and script:
        seen = set()
        for m in _PY_REF_RE.finditer(script):
            rel = m.group(1)
            if rel in seen or rel.startswith('-'):
                continue
            seen.add(rel)
            cand = rel if os.path.isabs(rel) else os.path.join(root, rel)
            if os.path.isfile(cand):
                try:
                    if os.path.getsize(cand) <= 262144:
                        with open(cand, encoding='utf-8', errors='replace') as fh:
                            sources.append((rel, fh.read()))
                except OSError:
                    pass
    return sources


_CPU_PHASE_RE = re.compile(
    r'\b(?:av\.open|cv2\.VideoCapture|ProcessPoolExecutor|'
    r'(?:\w+\.)?(?:cluster_)?(?:bootstrap|permutation_test)\w*)\s*\('
    r'|\bfor\s+[^\n]+\s+in\s+(?:tqdm\()?range\([^\n]*(?:boot|resampl|permut)'
    r'|\b(?:libx264|libx265)\b', re.I)


def _cpu_phase_submission(name, code_map, d, h):
    if float(h.get('gpu_gib') or 0) <= 0:
        return [], [], []
    src = next((src for src, code in code_map.items() if _CPU_PHASE_RE.search(code)), None)
    if src is None:
        return [], [], []
    waiver = (d.get('cpu_phase_ok') or d.get('perf_lint_exempt') or '').strip()
    if exempt_ok(waiver):
        return [], [], [('cpu_phase_ok', waiver)]
    busy = (_family_measurements(name, exact=True).get('gpu_busy') or {}).get('p50')
    if isinstance(busy, (int, float)) and busy >= BUSY_MIN:
        return [], [], []
    evidence = f'Family measured GPU busy P50 is {busy:.0%}.' if isinstance(busy, (int, float)) else 'No family GPU busy measurement yet.'
    message = (f'{name} ({src}) [LINT_GPU_CPU_PHASE]: detected CPU decode/encode/bootstrap phase inside a GPU job. '
               f'{evidence} Split CPU work into a `--gpu-gib 0` stage chained with `--after` '
               f'(see x_sched/perf_kit/gpu_handoff.py), or add `# cpu_phase_ok=<reason>` if inseparable.')
    return ([message], [], []) if isinstance(busy, (int, float)) and busy < BUSY_MIN else ([], [message], [])


def _loop_antipatterns(node, in_loop=False):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
        in_loop = False
    if in_loop and isinstance(node, ast.Call):
        fn = ast.unparse(node.func)
        if fn.rsplit('.', 1)[-1] in ('argsort', 'roc_auc_score', 'spearmanr'):
            yield node.lineno, fn, 'x_sched/perf_kit/paired_stats.py'
        elif fn.startswith(('requests.', 'httpx.')) or fn.endswith(('.completions.create', '.responses.create')):
            yield node.lineno, fn, 'x_sched/perf_kit/api_eval_runner.py (bounded concurrency)'
        elif re.search(r'(?:^|\.)(?:model|net|predict|forward)\w*$', fn) and any(
            (isinstance(arg, ast.Subscript) and isinstance(arg.slice, ast.Constant) and arg.slice.value is None)
            or (isinstance(arg, ast.Call) and isinstance(arg.func, ast.Attribute) and arg.func.attr == 'unsqueeze'
                and arg.args and isinstance(arg.args[0], ast.Constant) and arg.args[0].value == 0)
            for arg in node.args
        ):
            yield node.lineno, fn, 'x_sched/perf_kit/torch_fast.py (batched inference)'
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        for statement in node.body:
            yield from _loop_antipatterns(statement, True)
        for statement in node.orelse:
            yield from _loop_antipatterns(statement, in_loop)
        return
    if isinstance(node, ast.Await):
        return  # Concurrent async workers are checked separately by the API concurrency gate.
    for child in ast.iter_child_nodes(node):
        yield from _loop_antipatterns(child, in_loop)


def _serial_batch_submission(name, sources, d, h):
    if not (float(h.get('gpu_gib') or 0) > 0 or (d.get('kind') or h.get('kind')) in ('eval', 'cpu', 'api')):
        return [], [], []
    warnings = []
    for src, code in sources:
        if not re.search(r'argsort|roc_auc_score|spearmanr|requests\.|httpx\.|\.create|\[None\]|\.unsqueeze\(', code):
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:  # Shell entry points are scanned through their referenced Python files.
            continue
        for line, fn, fix in _loop_antipatterns(tree):
            warnings.append(f'{name} ({src}:{line}) [LINT_SERIAL_BATCH]: serial call to {fn} inside loop; '
                            f'consider {fix}, or add `# serial_ok=<reason>` if required.')
            if len(warnings) == 4:
                break
        if len(warnings) == 4:
            break
    waiver = (d.get('serial_ok') or d.get('perf_lint_exempt') or '').strip()
    if warnings and exempt_ok(waiver):
        return [], [], [('serial_ok', waiver)]
    if warnings and float(h.get('gpu_gib') or 0) > 0:
        tail = (_family_measurements(name, exact=True).get('gpu_zero_tail_s') or {}).get('p50')
        if isinstance(tail, (int, float)) and tail > 300:
            return [f'{message} Family measured median GPU 0%-busy tail is {tail:g}s.' for message in warnings], [], []
    return [], warnings, []


def submission_lint_warnings(name, script, d, root, h=None, batch_by_name=None, tasks=None):
    """Non-blocking pre-submission lint warnings printed to stderr."""
    ex = (d.get('perf_lint_exempt') or '').strip()
    if exempt_ok(ex):
        return []
    h = h or {}
    sources = _collect_script_sources(script, root)
    code_map = {src: re.sub(r'(?m)^\s*#.*$', '', txt or '') for src, txt in sources if txt}
    joined = '\n'.join(code_map.values())
    warns = []

    # 1) Warn when # needs= is declared but neither the script nor referenced .py files read staging env vars.
    raw_needs = h.get('needs') or ()
    needs = [x.strip() for x in (raw_needs.split(',') if isinstance(raw_needs, str) else raw_needs) if str(x).strip()]
    if needs and not _STAGE_ENV_RE.search(joined):
        warns.append(
            f"{name} [LINT_NEEDS_STAGE_ENV]: declared # needs={','.join(needs)}, but script and referenced .py files do not read "
            f"XK_STAGE_<TAG> / XK_STAGE_PATHS / XP_DATA; hardcoded paths will break on cross-pool dispatch (prefer ${{XK_STAGE_<TAG>:-default}})"
        )
        if root:
            raw_code = h.get('code') or ()
            code_items = [x.strip() for x in (raw_code.split(',') if isinstance(raw_code, str) else raw_code) if str(x).strip()]
            json_refs = [c for c in code_items if c.endswith(('.json', '.yaml', '.yml'))]
            json_refs += [m.group(1) for m in re.finditer(r'(?:^|[\s"\'=])([A-Za-z0-9_./-]+\.(?:json|ya?ml))\b', script or '')]
            seen_j = set()
            for jf in json_refs:
                if jf in seen_j:
                    continue
                seen_j.add(jf)
                cand = jf if os.path.isabs(jf) else os.path.join(root, jf)
                if not os.path.isfile(cand):
                    continue
                try:
                    if os.path.getsize(cand) > 65536:
                        continue
                    jtxt = open(cand, encoding='utf-8', errors='replace').read()
                except OSError:
                    continue
                m_abs = _HOST_ABS_JSON_RE.search(jtxt)
                if m_abs:
                    warns.append(
                        f"{name} [LINT_NEEDS_HARDCODED_PATH]: bundled config {jf} contains host absolute path {m_abs.group(0)}, "
                        f"which will be missing when dispatched to another node holding # needs={','.join(needs)}; read XK_STAGE_<TAG> instead"
                    )
                    break

    # 2) Warn when an upstream --after dependency declares outputs and a pool pin, but downstream declares neither needs nor pin.
    raw_after = h.get('after') or ()
    after_ids = [x.strip() for x in (raw_after.split(',') if isinstance(raw_after, str) else raw_after) if str(x).strip()]
    has_own_pin = bool(h.get('pools')) or (
        bool(h.get('machines')) and str(h.get('anywhere') or '').strip().lower() not in ('1', 'true', 'yes')
    )
    if after_ids and not needs and not has_own_pin:
        for pid in after_ids:
            par = (batch_by_name or {}).get(pid) or (tasks or {}).get(pid) or {}
            p_outs = par.get('outputs') or ()
            if isinstance(p_outs, str):
                p_outs = [x.strip() for x in p_outs.split(',') if x.strip()]
            p_pins = par.get('pools') or par.get('pins') or par.get('machines') or ()
            if isinstance(p_pins, str):
                p_pins = [x.strip() for x in p_pins.split(',') if x.strip()]
            if p_outs and p_pins:
                warns.append(
                    f"{name} [LINT_AFTER_POOL_OR_NEEDS]: upstream {pid} is pinned to {list(p_pins)} with outputs={list(p_outs)[:2]}, "
                    f"but downstream declares neither # needs= nor a pool pin; without portable staging it may dispatch to a node lacking upstream outputs"
                )
                break

    # 3) Warn when GPU eval jobs use CPU PyAV decoding instead of NVDEC ROI decoding.
    kind = str(d.get('kind') or h.get('kind') or '').strip().lower()
    gpu_gib = float(h.get('gpu_gib') or 0.0)
    if kind == 'eval' and gpu_gib > 0 and not _NVDEC_ROI_RE.search(joined):
        pyav_src = next((src for src, c in code_map.items() if _PYAV_DECODE_RE.search(c)), None)
        if pyav_src is not None:
            warns.append(
                f"{name} ({pyav_src}) [LINT_EVAL_PYAV_DECODE]: GPU eval job uses PyAV CPU video decoding, which often stalls GPU utilization near ~20%; "
                f"consider x_sched/perf_kit/video_roi.py (NVDEC + ROI crop) or pre-decoding to .npz in a CPU job"
            )
    return warns


_FFT_TRANSFORMS = frozenset({
    'fft', 'ifft', 'rfft', 'irfft', 'hfft', 'ihfft',
    'fft2', 'ifft2', 'rfft2', 'irfft2', 'fftn', 'ifftn', 'rfftn', 'irfftn',
    'fftshift', 'ifftshift',
})
_MODULE_NAME_RE = re.compile(
    r'(?:^|_)(?:bridge|encoder|enc|decoder|dec|model|net|backbone|head|proj|mlp|cnn|conv|attn|layer|block|module|stem|neck|tower|embed|embedder)$',
    re.I,
)
_SELF_NON_MODULE_METHODS = frozenset({
    'get', 'set', 'items', 'keys', 'values', 'append', 'extend', 'update', 'pop', 'clear',
    'log', 'info', 'warning', 'error', 'debug', 'print', 'write', 'format',
    'parameters', 'named_parameters', 'buffers', 'named_buffers', 'modules', 'named_modules', 'children', 'named_children',
    'state_dict', 'load_state_dict', 'train', 'eval', 'zero_grad', 'to', 'cuda', 'cpu', 'float', 'half', 'bfloat16',
    'requires_grad_', 'register_buffer', 'register_parameter', 'add_module', 'apply', 'type', 'extra_repr',
})


def _ast_dotted_name(node):
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return '.'.join(reversed(parts))


def _is_fft_call(node):
    if not isinstance(node, ast.Call):
        return False
    fn = _ast_dotted_name(node.func)
    parts = fn.split('.')
    return len(parts) >= 2 and parts[-2] == 'fft' and parts[-1] in _FFT_TRANSFORMS


def _is_module_call(node, defined_self_methods=frozenset()):
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == 'self':
        attr = func.attr
        if attr.startswith('_') or attr in _SELF_NON_MODULE_METHODS or attr in defined_self_methods:
            return False
        return True
    if isinstance(func, ast.Name):
        return bool(_MODULE_NAME_RE.search(func.id))
    if isinstance(func, ast.Attribute):
        return bool(_MODULE_NAME_RE.search(func.attr))
    return False


def _call_uses_loop_item(node, loop_vars):
    if not loop_vars:
        return True
    for arg in list(node.args) + [kw.value for kw in node.keywords]:
        for sub in ast.walk(arg):
            if isinstance(sub, ast.Name) and sub.id in loop_vars:
                return True
            if isinstance(sub, ast.Subscript):
                return True
    return False


def _loop_target_names(target):
    names = set()
    if target is None:
        return names
    for n in ast.walk(target):
        if isinstance(n, ast.Name):
            names.add(n.id)
    return names


def _body_has_optimizer_step(stmts):
    # A surrounding epoch loop does not own the optimizer step inside its batch loop.
    pending = list(stmts)
    while pending:
        n = pending.pop()
        if isinstance(n, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'step':
            base = _ast_dotted_name(n.func.value).lower()
            if any(tok in base for tok in ('opt', 'scaler', 'adam', 'sgd', 'lion', 'sched')):
                if 'lr_sched' not in base and 'scheduler' not in base:
                    return True
        pending.extend(ast.iter_child_nodes(n))
    return False


def _body_has_backward(stmts):
    for st in stmts:
        for n in ast.walk(st):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'backward':
                return True
    return False


def _count_direct_backwards(stmts):
    """Count sequential standalone `.backward()` calls in a step body outside nested loops and nested defs."""
    total = 0
    for st in stmts:
        if isinstance(st, (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, ast.If):
            total += max(_count_direct_backwards(st.body), _count_direct_backwards(st.orelse))
            continue
        if isinstance(st, (ast.With, ast.AsyncWith)):
            total += _count_direct_backwards(st.body)
            continue
        if isinstance(st, ast.Try):
            normal = _count_direct_backwards(st.body) + _count_direct_backwards(st.orelse)
            recovery = max((_count_direct_backwards(h.body) for h in st.handlers), default=0)
            total += max(normal, recovery) + _count_direct_backwards(st.finalbody)
            continue
        for n in ast.walk(st):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'backward':
                total += 1
    return total


def _is_periodic_guard(test_node):
    """Recognize a periodic equality or an explicit logging-step flag, not arbitrary modulo."""
    for n in ast.walk(test_node):
        if (isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], ast.Eq)
                and len(n.comparators) == 1):
            left, right = n.left, n.comparators[0]
            if isinstance(left, ast.Constant) and left.value == 0:
                left, right = right, left
            if (isinstance(left, ast.BinOp) and isinstance(left.op, ast.Mod)
                    and isinstance(right, ast.Constant) and right.value == 0):
                period = left.right
                if (isinstance(period, ast.Constant) and isinstance(period.value, (int, float))
                        and period.value > 1):
                    return True
                if isinstance(period, ast.Name) and re.search(r'log|interval|every|print', period.id, re.I):
                    return True
        if isinstance(n, ast.Name) and re.fullmatch(r'(?:is_log_step|should_log|log_step)', n.id, re.I):
            return True
    return False


def _sync_calls(node):
    return [(n.lineno, n.func.attr) for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr in ('item', 'tolist') and not n.args and not n.keywords]


def _logging_branch(stmts):
    if _body_has_backward(stmts) or _body_has_optimizer_step(stmts):
        return False
    return any(isinstance(n, ast.Call) and _ast_dotted_name(n.func).split('.')[-1] in
               ('print', 'log', 'info', 'debug', 'warning', 'report', 'add_scalar', 'add_scalars')
               for st in stmts for n in ast.walk(st))


def _find_inner_step_syncs(stmts, *, in_inner_loop=False):
    """Find `.item()` / `.tolist()` host-sync calls inside a training step loop."""
    hits = []
    for st in stmts:
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
            hits.extend(_sync_calls(st.test if isinstance(st, ast.While) else st.iter))
            hits.extend(_find_inner_step_syncs(st.body, in_inner_loop=True))
            hits.extend(_find_inner_step_syncs(st.orelse, in_inner_loop=in_inner_loop))
            continue
        if isinstance(st, ast.If):
            hits.extend(_sync_calls(st.test))
            if not (not in_inner_loop and _is_periodic_guard(st.test) and _logging_branch(st.body)):
                hits.extend(_find_inner_step_syncs(st.body, in_inner_loop=in_inner_loop))
            hits.extend(_find_inner_step_syncs(st.orelse, in_inner_loop=in_inner_loop))
            continue
        if isinstance(st, (ast.With, ast.AsyncWith)):
            for item in st.items:
                hits.extend(_sync_calls(item.context_expr))
            hits.extend(_find_inner_step_syncs(st.body, in_inner_loop=in_inner_loop))
            continue
        if isinstance(st, ast.Try):
            hits.extend(_find_inner_step_syncs(st.body, in_inner_loop=in_inner_loop))
            for handler in st.handlers:
                hits.extend(_find_inner_step_syncs(handler.body, in_inner_loop=in_inner_loop))
            hits.extend(_find_inner_step_syncs(st.orelse, in_inner_loop=in_inner_loop))
            hits.extend(_find_inner_step_syncs(st.finalbody, in_inner_loop=in_inner_loop))
            continue
        hits.extend(_sync_calls(st))
    return hits


def _zero_valley_ast_problems(code_text, *, allow_sync_calls=False):
    """Mechanical AST checks for GPU-valley anti-patterns:
    1) `per_item_module_or_fft_loop`: per-item nn.Module or torch.fft.* calls in comprehensions or inner/forward loops;
    2) `unfused_multi_backbone_backward`: >=2 standalone `.backward()` calls per step outside a micro-batch loop;
    3) `inner_step_gpu_sync`: unguarded `.item()`/`.tolist()` inside training step loops (waived by receipt `ZERO_SYNC_GUARD_OK`).
    Returns list of `(rule_id, lineno, advice)`.
    """
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return []
    found = []
    seen_rules = set()

    def add(rule_id, lineno, advice):
        if rule_id not in seen_rules:
            seen_rules.add(rule_id)
            found.append((rule_id, lineno, advice))

    def walk_node(node, *, loop_depth=0, in_forward=False, class_methods=frozenset(), loop_vars=frozenset(), in_step=False):
        if isinstance(node, ast.ClassDef):
            cm = frozenset(n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
            for child in node.body:
                walk_node(child, loop_depth=loop_depth, in_forward=False, class_methods=cm, loop_vars=loop_vars)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_fwd = node.name == 'forward'
            for child in node.body:
                walk_node(child, loop_depth=0, in_forward=is_fwd, class_methods=class_methods, loop_vars=frozenset())
            return
        if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)):
            comp_vars = set()
            for gen in node.generators:
                comp_vars |= _loop_target_names(gen.target)
            elt_nodes = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for en in elt_nodes:
                for sub in ast.walk(en):
                    if _is_fft_call(sub):
                        add(
                            'per_item_module_or_fft_loop', sub.lineno,
                            'comprehension executes per-item torch.fft.* calls causing GPU valleys; '
                            'pad/stack inputs and run batched torch.fft.* instead',
                        )
                    elif _is_module_call(sub, class_methods) and _call_uses_loop_item(sub, comp_vars):
                        add(
                            'per_item_module_or_fft_loop', sub.lineno,
                            'comprehension executes per-item nn.Module forward calls causing GPU valleys; '
                            'batch inputs through a vectorized forward_batch() call instead',
                        )
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            new_depth = loop_depth + 1
            lvars = loop_vars | (_loop_target_names(node.target) if isinstance(node, (ast.For, ast.AsyncFor)) else set())
            has_opt = _body_has_optimizer_step(node.body)
            has_bwd = _body_has_backward(node.body)
            owns_step = has_opt or _count_direct_backwards(node.body) > 0
            if has_opt and has_bwd:
                direct_bwds = _count_direct_backwards(node.body)
                if direct_bwds >= 2:
                    add(
                        'unfused_multi_backbone_backward', node.lineno,
                        f'training step executes {direct_bwds} standalone .backward() passes outside a micro-batch loop; '
                        'fuse auxiliary/KL losses into a single forward+backward pass or unify inside the micro-batch accumulation loop',
                    )
            if not allow_sync_calls and owns_step and not in_step:
                syncs = _find_inner_step_syncs(node.body, in_inner_loop=False)
                if syncs:
                    ln, attr = syncs[0]
                    add(
                        'inner_step_gpu_sync', ln,
                        f'inner training step calls .{attr}() which forces a CUDA host sync and creates GPU utilization valleys; '
                        'accumulate on GPU and read scalars only on periodic log steps, or verify steady steps with '
                        'torch.cuda.set_sync_debug_mode(2) and record ZERO_SYNC_GUARD_OK in perf_receipt',
                    )
            if in_forward or (new_depth >= 2 and not has_bwd and not has_opt):
                for st in node.body:
                    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        continue
                    for sub in ast.walk(st):
                        if _is_fft_call(sub):
                            add(
                                'per_item_module_or_fft_loop', sub.lineno,
                                'loop executes per-item torch.fft.* calls causing GPU valleys; '
                                'pad/stack inputs and run batched torch.fft.* instead',
                            )
                        elif _is_module_call(sub, class_methods) and _call_uses_loop_item(sub, lvars):
                            add(
                                'per_item_module_or_fft_loop', sub.lineno,
                                'loop executes per-item nn.Module forward calls causing GPU valleys; '
                                'batch inputs through a vectorized forward_batch() call instead',
                            )
            for st in node.body:
                walk_node(st, loop_depth=new_depth, in_forward=in_forward, class_methods=class_methods, loop_vars=lvars,
                          in_step=in_step or owns_step)
            for st in node.orelse:
                walk_node(st, loop_depth=loop_depth, in_forward=in_forward, class_methods=class_methods, loop_vars=loop_vars,
                          in_step=in_step)
            return
        for child in ast.iter_child_nodes(node):
            walk_node(child, loop_depth=loop_depth, in_forward=in_forward, class_methods=class_methods, loop_vars=loop_vars,
                      in_step=in_step)

    walk_node(tree)
    return found


def static_antipattern_problems(name, script, d, root, h=None):
    """Run fast static source anti-pattern checks (exemptible via `# perf_lint_exempt=<reason >=4 chars>`)."""
    ex = (d.get('perf_lint_exempt') or '').strip()
    sources = _collect_script_sources(script, root)
    probs, exempts = [], []
    all_code = []
    vllm_src = None
    h = h or {}
    gpu_gib = float(h.get('gpu_gib') or 0.0)
    kind_s = str(d.get('kind') or h.get('kind') or '').strip().lower()
    is_gpu_job = gpu_gib > 0 or kind_s in ('train-small', 'train-large', 'eval', 'llm-serve')
    rec_raw = (d.get('perf_receipt') or h.get('perf_receipt') or '').strip()
    rec_path = rec_raw.split()[0] if rec_raw else ''
    allow_sync_calls = bool(rec_path and receipt_has_zero_sync_guard(rec_path, root))
    for src_name, text in sources:
        if not text:
            continue
        code_only = re.sub(r'(?m)^\s*#.*$', '', text)
        all_code.append(code_only)
        if vllm_src is None and _VLLM_INVOKE_RE.search(code_only):
            vllm_src = src_name
        for rule_id, rx, advice in _ANTIPATTERNS:
            if rx.search(code_only):
                if exempt_ok(ex):
                    exempts.append((f'perf_lint_exempt({rule_id})', ex))
                else:
                    probs.append(f'{name} ({src_name}) matched static anti-pattern [{rule_id}]: {advice}; add `# perf_lint_exempt=<reason>` if required')
        if is_gpu_job:
            for rule_id, lineno, advice in _zero_valley_ast_problems(text, allow_sync_calls=allow_sync_calls):
                if exempt_ok(ex):
                    exempts.append((f'perf_lint_exempt({rule_id})', ex))
                else:
                    probs.append(f'{name} ({src_name}:{lineno}) matched static anti-pattern [{rule_id}]: {advice}; add `# perf_lint_exempt=<reason>` if required')
    # Require explicit --kv-cache-memory-bytes when launching vLLM on a shared (non-exclusive) GPU.
    excl = str(h.get('exclusive_gpu') or '0').strip().lower() in ('1', 'true', 'yes')
    if vllm_src is not None and gpu_gib > 0 and not excl:
        joined_code = '\n'.join(all_code)
        if not _VLLM_EXPLICIT_KV_RE.search(joined_code):
            rule_id = 'vllm_shared_no_kv_bytes'
            advice = (
                'Launching vLLM on a shared GPU (not exclusive_gpu=1) without --kv-cache-memory-bytes: '
                'relying only on --gpu-memory-utilization subtracts neighbor VRAM and crashes with Available KV cache memory < 0. '
                'Use x_sched.perf_kit.shared_vllm.build_vllm_cmd / recommend_kv_cache_gib to pass --kv-cache-memory-bytes, '
                'or set # exclusive_gpu=1 if whole-card access is required'
            )
            if exempt_ok(ex):
                exempts.append((f'perf_lint_exempt({rule_id})', ex))
            else:
                probs.append(f'{name} ({vllm_src}) matched static anti-pattern [{rule_id}]: {advice}; add `# perf_lint_exempt=<reason>` if required')
    return probs, exempts


def check_hard_pin_soften_diagnostics(specs, hs, ds):
    """Return structured pin diagnostics shared by submission and read-only preview."""
    problems, warnings = [], []
    # Prevent formal multi-shard jobs from inheriting `# pools=... + # pin_reason=debug_single_host` from probes,
    # which hub.soften_pin would silently soften across pools.
    dbg_pin_specs = []
    for sp, h, d in zip(specs, hs, ds):
        has_pin = bool(h.get('pools')) or (
            bool(h.get('machines')) and str(h.get('anywhere') or '').strip().lower() not in ('1', 'true', 'yes')
        )
        r_str = str(h.get('pin_reason') or '').strip()
        toks = {x.strip() for x in re.split(r'[,+:]', r_str.split(':', 1)[0]) if x.strip()}
        if has_pin and 'debug_single_host' in toks and not (toks & {'sealed_data', 'checkpoint_resume', 'vllm_whole_card', 'huge_data'}):
            dbg_pin_specs.append((sp, h, d))
        elif has_pin and 'vram_physical_min' in toks and float(h.get('gpu_gib') or 0.0) <= 22.0:
            warnings.append((sp.get('name', '?'),
                f"{sp.get('name', '?')} declared hard pin pools/machines + vram_physical_min with gpu_gib={float(h.get('gpu_gib') or 0):g}<=22G: "
                f"hub.soften_pin will downgrade this to soft prefer and allow cross-pool dispatch"
            ))
    for sp, h, d in dbg_pin_specs:
        nm = sp.get('name', '?')
        est_s = float(h.get('est_s') or 0) or (float(h.get('est_h') or 0) * 3600.0) or 3600.0
        probe_like = is_probe(nm, d) or bool(re.search(r'(?:^|[-_])(smoke|probe|preflight|dbg|debug|repro|canary)(?:[-_]|$)', nm, re.I))
        why_bits = []
        if not probe_like:
            why_bits.append('not a probe job (no # perf_probe=1 and name has no smoke/probe/debug)')
        if est_s > 3600.0:
            why_bits.append(f'est {est_s / 3600.0:.2g}h > 1h limit')
        if len(dbg_pin_specs) > 2:
            why_bits.append(f'{len(dbg_pin_specs)} jobs in batch > 2 limit')
        if why_bits:
            problems.append((nm,
                f"{nm} declared hard pin (pools/machines) + pin_reason=debug_single_host, but {', '.join(why_bits)}: "
                f"hub.soften_pin will strip pools and dispatch cross-pool. "
                f"Use the accurate reason instead: (1) hw_timing_fairness for fair same-hardware comparisons; "
                f"(2) sealed_data / vram_physical_min / vllm_whole_card / huge_data / checkpoint_resume when genuinely pinned; "
                f"(3) if portable, remove # pools=/# machines= and declare # needs=<tag> / # env= / # outputs="
            ))
    return problems, warnings


def check(specs, header_fn, root, extra=None, prior_gpu_h=0.0, tasks=None, now=None, ws=None, free_cards=None):
    """Evaluate all submission gates -> dict(problems, exempts[(rule, reason)], warnings, grace, kinds{name: kind}, gpu_h). Read-only."""
    hs = merged_headers(specs, header_fn)
    ds = [job_directives(sp.get('script'), extra) for sp in specs]
    n_eval = sum((d.get('kind') or '').strip().lower() == 'eval' for d in ds)
    n_train_small = sum((d.get('kind') or '').strip().lower() == 'train-small' for d in ds)
    out = dict(problems=[], exempts=[], warnings=[], grace=[], kinds={}, gpu_h=sum(job_gpu_h(h) for h in hs))
    p, g, e = all_gpu_problems(specs, hs, ds, root, tasks, now, ws, batch_gpu_h=out['gpu_h'] + prior_gpu_h)
    out['problems'] += p
    out['grace'] += g
    out['exempts'] += e
    pin_probs, pin_warnings = check_hard_pin_soften_diagnostics(specs, hs, ds)
    out['problems'] += [message for _, message in pin_probs]
    out['warnings'] += [message for _, message in pin_warnings]
    batch_by_name = {sp.get('name', '?'): h for sp, h in zip(specs, hs)}
    for sp, h, d in zip(specs, hs, ds):
        p, e, w, kind = kind_problems(sp.get('name', '?'), dict(h, _script=sp.get('script') or ''), d, n_eval,
                                      root=root, free_cards=free_cards, n_train_small=n_train_small)
        out['problems'] += p
        out['exempts'] += [x for x in e if x not in out['exempts']]
        out['warnings'] += w
        out['kinds'][sp.get('name', '?')] = kind
        lp, le = static_antipattern_problems(sp.get('name', '?'), sp.get('script') or '', d, root, h=h)
        out['problems'] += lp
        out['exempts'] += [x for x in le if x not in out['exempts']]
        out['warnings'] += submission_lint_warnings(
            sp.get('name', '?'), sp.get('script') or '', d, root,
            h=dict(h, kind=kind or d.get('kind') or h.get('kind')),
            batch_by_name=batch_by_name, tasks=tasks,
        )
        sources = _collect_script_sources(sp.get('script') or '', root)
        code_map = {src: re.sub(r'(?m)^\s*#.*$', '', code) for src, code in sources}
        p, w, e = _cpu_phase_submission(sp.get('name', '?'), code_map, d, h)
        out['problems'] += p
        out['warnings'] += w
        out['exempts'] += e
        p, w, e = _serial_batch_submission(sp.get('name', '?'), sources, d, h)
        out['problems'] += p
        out['warnings'] += w
        out['exempts'] += e
        # Cross-check declared est_h against receipt step_s * total steps (scaled by packed).
        rec_p = (d.get('perf_receipt') or '').split()[0] if (d.get('perf_receipt') or '').strip() else ''
        decl_h = _as_pos_float(h.get('est_h')) or ((_as_pos_float(h.get('est_s')) or 0.0) / 3600.0)
        if rec_p and decl_h > 0 and not is_probe(sp.get('name', '?'), d):
            eta_mm = receipt_eta_mismatch(
                sp.get('name', '?'),
                decl_h,
                rec_p,
                root,
                packed=extract_job_packed(sp.get('script'), h=h, d=d),
                steps=extract_job_steps(sp.get('script'), h=h),
                epochs=h.get('epochs'),
                clips=h.get('manifest_clips') or h.get('clips'),
            )
            if eta_mm:
                out['warnings'].append(eta_mm['hint'])
    gpu_h = out['gpu_h']
    if gpu_h > 0 and gpu_h + prior_gpu_h >= GATE_GPU_H:
        keys = []
        for h, d in zip(hs, ds):
            kind = (d.get('kind') or '').strip().lower()
            if job_gpu_h(h) > 0:
                keys += [k for k in KIND_RULES.get(kind, {}).get('receipt', KEYS) if k not in keys]
        rec, ex = directives(specs, extra)
        batch_items = max(1, sum(max(1, as_int(hh.get('items')) or 1) for hh in hs if float(hh.get('gpu_gib') or 0) > 0))
        probs = []
        for path in sorted(rec):
            p_abs = _resolve(path, root)
            if _probe_gate.is_signed_receipt_candidate(p_abs):
                refs = [
                    (sp_i, h_i, d_i) for sp_i, h_i, d_i in zip(specs, hs, ds)
                    if (d_i.get('perf_receipt') or '').split()[:1] == [path]
                ]
                seen_ctx = set()
                if not refs:
                    refs = [(None, {}, {})]
                for sp_i, h_i, d_i in refs:
                    sp_raw = ((d_i.get('probe_script') or '') or ((sp_i or {}).get('script_path') or '')).strip()
                    sp_abs = _resolve(sp_raw, root) if (sp_raw and root) else (sp_raw or None)
                    slot_raw = _as_pos_float(h_i.get('slot_gib'))
                    ctx_key = (sp_abs, slot_raw, d_i.get('pack_exempt'))
                    if ctx_key in seen_ctx:
                        continue
                    seen_ctx.add(ctx_key)
                    sr = _probe_gate.check_probe_receipt(
                        p_abs, script_path=sp_abs, batch_count=batch_items,
                        pack_exempt=d_i.get('pack_exempt'), slot_gib=slot_raw, require_signed=True,
                    )
                    if not sr['ok']:
                        probs.extend(f'{path}: {m}' for m in sr['problems'])
            else:
                probs.extend(receipt_problems(path, root, tuple(keys or KEYS)))
        if rec and not probs:
            pass
        elif any(exempt_ok(x) for x in ex):
            out['exempts'].append(('perf_exempt', next(x for x in ex if exempt_ok(x))))
        else:
            tot = f'{gpu_h:.1f}' + (f' + {prior_gpu_h:.1f} active on card' if prior_gpu_h else '')
            head = f'GPU batch estimated {tot} GPU-h >= {GATE_GPU_H:.0f}; '
            head += ('receipt invalid:\n  ' + '\n  '.join(probs)) if rec else f'missing `# perf_receipt=<path>` (fields: {", ".join(keys or KEYS)}).'
            out['problems'].append(head + '\n  ' + HOWTO)
    return out


def check_perf_receipt_readonly(specs, header_fn, root, extra=None, prior_gpu_h=0.0,
                                tasks=None, now=None, ws=None, free_cards=None):
    """Preview the formal checks using the legacy xctl result contract, without side effects."""
    result = check(specs, header_fn, root, extra=extra, prior_gpu_h=float(prior_gpu_h or 0.0),
                   tasks=tasks, now=now, ws=ws, free_cards=free_cards)
    hs = merged_headers(specs, header_fn)
    ds = [job_directives(sp.get('script'), extra) for sp in specs]
    pin_probs, pin_warns = check_hard_pin_soften_diagnostics(specs, hs, ds)
    blockers = list(dict.fromkeys(result['problems']))
    warnings = list(dict.fromkeys(result['grace'] + result['warnings']))
    missing_jobs, exempt_without_receipt = [], []
    unattributable = False
    for sp, h, d in zip(specs, hs, ds):
        if float(h.get('gpu_gib') or 0) <= 0 or is_probe(sp.get('name', '?'), d):
            continue
        rec = (d.get('perf_receipt') or '').strip()
        if not rec:
            missing_jobs.append(sp.get('name', '?'))
            if exempt_ok(d.get('perf_exempt')):
                exempt_without_receipt.append(sp.get('name', '?'))
        else:
            raw = (receipt_field(rec.split()[0], root, 'gpu_busy') or '').lower()
            if any(word in raw for word in ('unattributable', 'unknown_foreign_pid',
                                         '\u4e0d\u53ef\u5f52\u5c5e',  # "unattributable" in Chinese receipts
                                         'unobserved')):
                unattributable = unattributable or receipt_busy(rec.split()[0], root) is None
    hints = []
    if missing_jobs or unattributable or any('[GPU_BUSY_UNOBSERVED]' in x for x in blockers + warnings):
        hints.append('Whole-card GPU busy is not per-process evidence. Measure a per-process CUDA timeline '
                     '(Nsight Systems or torch.profiler) and record an independently attributable perf_receipt.')
    return {
        'ok': not blockers,
        'blockers': blockers,
        'warnings': warnings,
        'exempts': list(dict.fromkeys(f'{k}={v}' for k, v in result['exempts'])),
        'hints': hints,
        'pin_soften_blockers': [message for _, message in pin_probs],
        'pin_soften_warnings': [message for _, message in pin_warns],
        'pin_soften_diagnostics': [
            {'job': job, 'level': level, 'message': message}
            for level, rows in (('blocker', pin_probs), ('warning', pin_warns))
            for job, message in rows
        ],
        'missing_receipt_jobs': missing_jobs,
        'perf_exempt_without_receipt_jobs': exempt_without_receipt,
        'cuda_timeline_hint_triggered': bool(hints),
        'gpu_h': round(result['gpu_h'], 4),
    }


def evaluate(specs, header_fn, root, extra=None, prior_gpu_h=0.0, tasks=None, free_cards=None):
    """Return (verdict, gpu_h, detail) where verdict is 'reject' | 'exempt' | 'ok'."""
    r = check(specs, header_fn, root, extra, prior_gpu_h, tasks, free_cards=free_cards)
    if r['problems']:
        return 'reject', r['gpu_h'], 'Performance gate rejected submission:\n  ' + '\n  '.join(r['problems'])
    if r['exempts']:
        return 'exempt', r['gpu_h'], '; '.join(f'{k}={v}' for k, v in r['exempts'])
    return 'ok', r['gpu_h'], ''


def prior_card_gpu_h(tasks, cards, since=0.0):
    """Sum active GPU-hours already queued/running on the same card(s) to prevent split-batch gate evasion."""
    tot = 0.0
    for t in (tasks or {}).values():
        if t.get('card') in cards and t.get('state') not in ('done', 'failed', 'cancelled') and (t.get('submit_ts') or 0) >= since:
            tot += job_gpu_h(dict(gpu_gib=t.get('gpu_gib'), est_s=t.get('est_s'), items=t.get('items')))
    return tot


_CELL_SUFFIX = re.compile(r'(?:-c\d+)?(?:-v\d+)?$')


def _push_cfg(ws):
    try:
        with open(os.path.join(ws, 'experiments/plans/alert_routing.json')) as f:
            return (json.load(f).get('kinds', {}).get('perf_exempt') or {}).get('push') or {}
    except Exception:                            # noqa: BLE001
        return {}


def _day_ledger(ws, card_key, names, gpu_h):
    """Track per-day exempted GPU-hours and per-cell resubmission counts for alert routing thresholds.

    Pass gpu_h=None for read-only lookup. Returns (day_gpu_h, top_cell, top_count).
    """
    import fcntl
    p = os.path.join(ws, '_alerts', 'perf_exempt_day.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    day = time.strftime('%Y-%m-%d')
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(p) as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
        st = {day: st.get(day, {})}  # Keep only today's ledger
        e = st[day].setdefault(card_key, {'gpu_h': 0.0, 'cells': {}})
        if gpu_h is not None:
            e['gpu_h'] = round(e['gpu_h'] + gpu_h, 2)
            for n in names:
                b = _CELL_SUFFIX.sub('', n)
                e['cells'][b] = e['cells'].get(b, 0) + 1
            with open(p + '.tmp', 'w') as f:
                json.dump(st, f, ensure_ascii=False)
            os.replace(p + '.tmp', p)
    top = max(e['cells'].items(), key=lambda kv: kv[1], default=('', 0))
    return e['gpu_h'], top[0], top[1]


def push_reason(ws, card_key, single_gpu_h=0.0):
    """Return a non-empty reason string if exemption usage exceeds push thresholds in alert_routing.json, else ''."""
    c = _push_cfg(ws)
    day_h, cell, cnt = _day_ledger(ws, card_key, [], None)
    single_lim = c.get('single_gpu_h', 15)
    if single_lim and float(single_lim) > 0 and single_gpu_h >= float(single_lim):
        return f'single submission {single_gpu_h:.1f} GPU-h >= {single_lim}'
    day_lim = c.get('card_day_gpu_h', 5)
    if day_lim and float(day_lim) > 0 and day_h >= float(day_lim):
        return f'card daily exempted total {day_h:.1f} GPU-h >= {day_lim}'
    cell_lim = c.get('cell_day_resubmits', 3)
    if cell_lim and int(cell_lim) > 0 and cnt >= int(cell_lim):
        return f'cell {cell} submitted {cnt} times today'
    return ''


def record_exempt(specs, hs, gpu_h, reason, actor=None, ws=None):
    """Record a gate exemption to the audit log and route either to daily digest or immediate per-line alert."""
    ws = ws or state_dir()
    names = [sp.get('name', '?') for sp in specs]
    card, line = (hs[0].get('card') or '', hs[0].get('line') or '') if hs else ('', '')
    text = (f'Skipped performance gate: {len(names)} job(s) ({names[0]}{"..." if len(names) > 1 else ""}, '
            f'card {card or "-"}, est {gpu_h:.1f} GPU-h) {reason}')
    who = actor or os.environ.get('XP_ACTOR') or 'xctl'
    hooks.audit_log(who, text, job=names[0], line=line, card=card)
    try:
        # Aggregate repeated exemptions for the same line + card (or same reason) within 10 minutes.
        grp = card or ('same_reason:' + _family(names[0]).split('-')[0] + ':' + reason[:60])
        _day_ledger(ws, line + '|' + grp, names, gpu_h)
        why = push_reason(ws, line + '|' + grp, gpu_h)
        if not why:
            hooks.notify('perf_exempt', f'[{who}] {text}', line=line, digest=True)
        elif _agg_add(ws, line, grp, names, gpu_h, reason, who) and line:
            _post(line, f'[{who}] {text} (push reason: {why}; subsequent skips on this {"card" if card else "line/reason"} within 10m will be summarized)',
                  dedup=f'perf_exempt:{line}:{grp}:{int(time.time())}', cooldown_min=0, kind='perf_exempt')
    except Exception as e:                       # noqa: BLE001
        print(f'perf_gate: failed to record exemption alert: {e}', file=sys.stderr)


def _post(line, text, kind='perf_exempt', **meta):
    """Urgent per-line alert routed through the pluggable notify hook."""
    meta.pop('ws', None)
    return hooks.notify(kind, text, line=line, **meta)


AGG_WINDOW_S = 600


def _family(name):
    from ..kernel.schema import family
    return family(name)


def _agg_path(ws):
    return os.path.join(ws, '_alerts', 'perf_exempt_agg.json')


def _agg_add(ws, line, grp, names, gpu_h, reason, who, now=None):
    """Register an exemption event; returns True if first in window (alert immediately), False if buffered."""
    import fcntl, json
    now = now or time.time()
    p = _agg_path(ws)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            st = json.load(open(p))
        except (OSError, ValueError):
            st = {}
        k = f'{line}|{grp}'
        e = st.get(k)
        first = not e or now - e['since'] >= AGG_WINDOW_S
        if first:
            st[k] = dict(line=line, grp=grp, since=now, more=[], gpu_h=0.0, reasons=[], who=who)
        else:
            e['more'] += list(names)
            e['gpu_h'] = round(e['gpu_h'] + gpu_h, 2)
            for part in [x.strip() for x in re.split(r';\s*(?=\w+_exempt=)', reason) if x.strip()]:
                if part not in e['reasons']:
                    e['reasons'].append(part)
        json.dump(st, open(p + '.tmp', 'w'), ensure_ascii=False)
        os.replace(p + '.tmp', p)
    return first


def flush_exempt_agg(ws=None, now=None, post=None):
    """Flush expired aggregation windows and emit one summary alert per group with buffered exemptions."""
    import fcntl, json
    ws = ws or state_dir()
    now = now or time.time()
    p = _agg_path(ws)
    if not os.path.exists(p):
        return []
    if post is None:
        post = _post
    sent = []
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            st = json.load(open(p))
        except (OSError, ValueError):
            return []
        for k, e in list(st.items()):
            if now - e['since'] < AGG_WINDOW_S:
                continue
            st.pop(k)
            if not e['more']:
                continue
            n = len(e['more'])
            scope = 'same reason' if e['grp'].startswith('same_reason:') else 'card ' + e['grp']
            reasons_s = '; '.join(sorted({
                (r.split('=', 1)[0] + '=' + r.split('=', 1)[1][:120]) if '=' in r else r[:120]
                for r in e['reasons']
            }))[:600]
            txt = (f"[{e['who']}] Skipped performance gate (summary): {n} additional job(s) on {scope} within 10m "
                   f"({', '.join(e['more'][:4])}{'...' if n > 4 else ''}), total ~{e['gpu_h']:.1f} GPU-h; reasons: {reasons_s}")
            if e['line']:
                post(e['line'], txt, dedup=f"perf_exempt_agg:{k}:{int(e['since'])}", cooldown_min=0, ws=ws, kind='perf_exempt')
            sent.append(txt)
        json.dump(st, open(p + '.tmp', 'w'), ensure_ascii=False)
        os.replace(p + '.tmp', p)
    return sent


def stamp_spec_metadata(specs, kinds, root, extra=None):
    """Persist resolved kind, perf_receipt / receipt_gpu_busy, packed, and perf_probe onto each spec/header.

    Safe to call in all policy modes ('off', 'warn', 'enforce'): optional directives are still honored
    for scheduling and receipt gpu_busy propagation even when enforcement is turned off.
    """
    for sp in specs:
        d, hdr = job_directives(sp.get('script'), extra), sp.setdefault('header', {})
        k = (kinds or {}).get(sp.get('name', '?')) or d.get('kind') or hdr.get('kind')
        if k:
            sp['kind'] = hdr['kind'] = str(k).strip().lower()
        rec_raw = (d.get('perf_receipt') or str(hdr.get('perf_receipt') or '')).strip()
        if rec_raw:
            rec_p = rec_raw.split()[0]
            hdr['perf_receipt'] = rec_p
            if 'receipt_gpu_busy' not in hdr:
                rb = receipt_busy(rec_p, root)
                if isinstance(rb, (int, float)) and 0.0 < rb <= 1.0:
                    hdr['receipt_gpu_busy'] = round(float(rb), 3)
        if as_int(d.get('packed')) and 'packed' not in hdr:
            hdr['packed'] = as_int(d['packed'])
        if is_probe(sp.get('name', ''), d):
            hdr['perf_probe'] = 1  # Tracked in hub snapshot for per-card/family 24h probe quota


def enforce(specs, header_fn, root, extra=None, prior_gpu_h=0.0, actor=None, dry=False, tasks=None, free_cards=None):
    """Enforce performance gates before submission: reject -> SystemExit; exempt -> log & allow.

    Populates `spec['kind']` and receipt metadata on passing specs. Returns 'ok' | 'exempt'.
    """
    r = check(specs, header_fn, root, extra, prior_gpu_h, tasks, free_cards=free_cards)
    if r['problems']:
        if not dry and GRACE_DIGEST:
            try:
                hs0 = merged_headers(specs, header_fn)
                names = [sp.get('name', '?') for sp in specs]
                hooks.notify('perf_reject', f'Performance gate rejected {len(names)} job(s): ' + '; '.join(r['problems'])[:1500],
                             line=(hs0[0].get('line') if hs0 else '') or '', digest=True,
                             extra=dict(tasks=names[:50], card=(hs0[0].get('card') if hs0 else '') or ''))
            except Exception as e:                   # noqa: BLE001
                print(f'perf_gate: failed to record rejection digest: {e}', file=sys.stderr)
        raise SystemExit('Performance gate rejected submission:\n  ' + '\n  '.join(r['problems']))
    for w in r['warnings']:
        print('Warning: ' + w, file=sys.stderr)
    if r['grace']:
        for w in r['grace']:
            print('Warning: ' + w, file=sys.stderr)
        if not dry and GRACE_DIGEST:
            try:
                hs0 = merged_headers(specs, header_fn)
                hooks.notify('perf_receipt_grace', 'Performance receipt warnings: ' + '; '.join(r['grace'])[:1500],
                             line=(hs0[0].get('line') if hs0 else '') or '', digest=True)
            except Exception as e:                   # noqa: BLE001
                print(f'perf_gate: failed to record receipt digest: {e}', file=sys.stderr)
    stamp_spec_metadata(specs, r['kinds'], root, extra)
    if not r['exempts']:
        return 'ok'
    if not dry:
        record_exempt(specs, merged_headers(specs, header_fn), r['gpu_h'], '; '.join(f'{k}={v}' for k, v in r['exempts']), actor)
    return 'exempt'
