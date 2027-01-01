"""Performance receipts: text files in which a user writes down what a short run has measured.

One `key: value` per line, and `#` starts a comment:

    n1_step_s: 2.49 @ gpu-node-a/A800-80G, bf16=on, compile=on, vram=18/80GB, micro_batch=32
    top_ops: aten::mm 41%, triton_scan_fwd 22%, cudnn_conv 12%; cpu_gap 6%
    fusion: no -- cuBLAS/cuDNN 78%, CPU gap 6%
    equiv_test: tests/test_scan_equiv.py max_diff=3e-5 PASS

`x-sched ctl receipt JOB` writes most of it for a job that has run. perf_kit measures and signs another kind, see signed_receipts.py.
"""
import os
import re

BUSY_MIN = 0.5                       # a job that keeps its GPU less busy needs `# perf_exempt=`

ALL_KEYS = ('gpu_busy', 'vram_peak', 'step_s')
OPT_KEYS = ('amp', 'tf32', 'num_workers', 'pin_memory', 'prefetch', 'batch_fill', 'compile', 'no_thread_pin',
            'preprocess_parallel', 'request_concurrency')
KEYS = ('n1_step_s', 'top_ops', 'fusion', 'equiv_test')

PLACEHOLDER = re.compile(r'<[^>]*>|\bTODO\b|\bTBD\b|\?\?|^[-\u2013\u2014.\u2026?]*$', re.I)
_ON_OFF = re.compile(r'\s*(on|off|yes|no|true|false)\b', re.I)
_DONE = re.compile(r'\s*(on|yes|done)\b', re.I)
_NOT_DONE = re.compile(r'\s*(off|no|n/?a)\s*[\u2014\u2013:,\-]+\s*\S.{2,}', re.I)
_NUMBER = re.compile(r'(\d+(?:\.\d+)?)')

# What a value has to look like, and what to say if it does not
_CHECKS = {
    'n1_step_s': (_NUMBER.search, 'must include a measured rate (step/s @ host/gpu)'),
    'top_ops': (lambda v: '%' in v, 'must include operator share (%) and cpu_gap'),
    'fusion': (re.compile(r'\s*(no|yes)\b', re.I).match, 'must start with no/yes: no with reason, or yes with before/after step/s and speedup'),
    'equiv_test': (lambda v: not re.search(r'FAIL', v, re.I) and re.search(r'\bPASS\b|\bn/?a\b', v, re.I),
                   'must include test path, max_diff, and PASS (or `n/a -- reason` if no compile/Triton/CUDA changes)'),
    'bf16': (_ON_OFF.match, 'must be on|off (explain if off)'),
    'concurrency': (_NUMBER.search, 'must include measured optimal concurrency'),
    'prefix_cache': (_ON_OFF.match, 'must be on|off'),
    'tp_instances': (_NUMBER.search, 'must specify tp and instances, e.g. tp=1 instances=4'),
    'gpu_busy': (lambda v: _share(v) is not None, 'must include measured GPU busy ratio (0-1 or %, e.g. 0.83 @ job receipt; >=10m window for long jobs or 1s sampling for short jobs)'),
    'vram_peak': (_NUMBER.search, 'must include measured peak VRAM (GiB / card total)'),
    'step_s': (_NUMBER.search, 'must include measured time per step/sample with units'),
    **dict.fromkeys(OPT_KEYS, (lambda v: _DONE.match(v) or _NOT_DONE.match(v), 'must be on/yes or `off/n/a -- <reason>` (reason >=3 chars)')),
}


def _parse(text):
    values = {}
    for line in text.splitlines():
        key, colon, value = line.replace('\uff1a', ':', 1).strip().partition(':')         # the wide colon of Chinese keyboards
        if colon and not key.startswith('#'):
            key = key.strip().lower()
            values[key if '[' in key else key.replace('/', '_')] = value.strip()        # tp/instances is tp_instances, and vram_peak[phi4/bf16] stays
    return values


def _share(v):
    """'0.83', '83%' or '83' as 0.83."""
    m = re.search(r'(\d+(?:\.\d+)?)\s*(%)?', v)
    if not m:
        return None
    x = float(m.group(1)) / (100.0 if m.group(2) or float(m.group(1)) > 1 else 1.0)
    return x if x <= 1 else None


def _cpu_share(v):
    """'13.1/16' cores, '0.82' or '82%' as 0.82."""
    m = re.search(r'(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)', v)
    if m and float(m.group(2)) > 0:
        return min(1.0, float(m.group(1)) / float(m.group(2)))
    return _share(v)


def _gib(v):
    """'29.11/40 GiB', '14500 MiB' or '14.5G' as GiB."""
    m = re.search(r'(\d+(?:\.\d+)?)\s*(GiB|GB|MiB|MB|[GM])?\b', v, re.I)
    if not m:
        return None
    val = float(m.group(1))
    if (m.group(2) or '').lower() in ('mib', 'mb', 'm'):
        val /= 1024.0
    return val if 0 < val <= 256.0 else None


class Receipt:
    """What is in a receipt: nothing if there is no such file. `name` is how a job calls it, from `root` on unless it is absolute."""

    def __init__(self, name, root):
        self.name, self.path = name, os.path.join(root, name)
        try:
            with open(self.path, encoding='utf-8', errors='replace') as f:
                self.text = f.read()
        except OSError:
            self.text = ''
        self.values = _parse(self.text)

    def get(self, key):
        """The value of a key, or '' if it is missing or still the placeholder of a template."""
        value = self.values.get(key, '')
        return '' if PLACEHOLDER.search(value) else value

    def explains(self, key):
        """Whether it gives a reason, in at least 8 characters."""
        return len(self.get(key)) >= 8

    def problems(self, keys):
        """What is missing or unusable among `keys`."""
        if not os.path.isfile(self.path):
            return [f'receipt file {self.name} does not exist on submission host (resolved as {self.path})']
        bad = {k: 'missing or still a placeholder' for k in keys if not self.get(k)}
        for k in keys:
            fits, otherwise = _CHECKS.get(k, (lambda v: True, ''))
            if k not in bad and not fits(self.values[k]):
                bad[k] = otherwise
        return [f'{self.name}: {k} {why}' for k, why in bad.items()]

    @property
    def busy(self):
        """The share of time in which the GPU computed, from 0 to 1, or None."""
        return _share(self.values.get('gpu_busy', ''))

    @property
    def cpu_util(self):
        """The share of its CPU cores that the run used, from 0 to 1, or None."""
        return _cpu_share(self.get('cpu_util'))

    @property
    def vram_peak(self):
        """GiB, or None."""
        return _gib(self.get('vram_peak'))

    @property
    def slot_gib(self):
        """The GiB of the GPU on which it was measured, or None: `slot_gib: Y`, else the Y of `vram_peak: X/Y` or of `n1_step_s: ... vram=X/Y`."""
        for key, pattern in (('slot_gib', r'(\d+(?:\.\d+)?)'), ('vram_peak', r'/\s*(\d+(?:\.\d+)?)\s*(GiB|GB|G)?\b'),
                             ('n1_step_s', r'vram\s*=\s*\d+(?:\.\d+)?\s*/\s*(\d+(?:\.\d+)?)\s*(GiB|GB|G)?\b')):
            m = re.search(pattern, self.values.get(key, ''), re.I)
            if m and 0 < float(m.group(1)) <= 1024.0:
                return float(m.group(1))
        return None

    @property
    def has_zero_sync_guard(self):
        """Whether the run had torch.cuda.set_sync_debug_mode(2) on and passed: a line with `ZERO_SYNC_GUARD_OK`."""
        return bool(re.search(r'(?m)^\s*(?:(?:sync_guard|zero_sync_guard)\s*[:=]\s*)?ZERO_SYNC_GUARD_OK\s*$', self.text))

    def memory_for(self, job):
        """What a job needs: (peak GiB, GiB of the weights, settings, why this may not fit the job).

        A receipt can have several settings of a model, each with a line of its own. Without such lines there is one peak for all jobs. Then the last
        value says if the receipt names another precision or model than the job."""
        needs = job.h.get('needs') or ()
        needs = needs if isinstance(needs, str) else ' '.join(needs)
        text = f'{job.name}\n{needs}\n{job.script}'.lower()
        peak, settings = self._for_settings(('vram_peak',), text)
        weights, _ = self._for_settings(('weights_gib', 'vram_weights'), text)
        if weights is None:
            weights = _gib(self.get('weights_gib') or self.get('vram_weights'))
        if peak is not None:
            return peak, weights, settings, ''

        unlike = []
        measured = _precision(self.get('dtype') or self.get('precision') or self.get('quant'))
        wanted = _precision(f'{job.name}\n{needs}\n{job.h.get("vram_exempt") or ""}\n{job.script}')
        if measured and wanted and measured != wanted:
            unlike.append(f'dtype mismatch (receipt {measured} vs job {wanted})')
        parts = [p for p in re.split(r'[^a-z0-9]+', self.get('model').lower()) if len(p) >= 2]
        if parts and not any(p in text for p in parts):
            unlike.append(f'model mismatch (receipt model={self.values["model"]})')
        return self.vram_peak, weights, '', '; '.join(unlike)

    def _for_settings(self, keys, text):
        """The value of `vram_peak[phi4/bf16/8192]` if the job mentions phi4, bf16 and 8192: (GiB, 'phi4/bf16/8192'). The most specific one counts."""
        found = []
        for key, value in self.values.items():
            m = _PROFILE.match(key)
            if not m or m.group(1) not in keys or PLACEHOLDER.search(value):
                continue
            gib, settings = _gib(value), m.group(2).strip()
            parts = [p for p in re.split(r'[^a-z0-9]+', settings.lower()) if p]
            if gib is not None and parts and all(p in text for p in parts):
                found.append((len(parts), len(settings), gib, settings))
        return max(found)[2:] if found else (None, '')


_PROFILE = re.compile(r'^(vram_peak|weights_gib|vram_weights)\[([^\]]+)\]$')
_PRECISIONS = (
    ('bf16', re.compile(r'\b(?:bf16|bfloat16)\b', re.I)),
    ('fp16', re.compile(r'\b(?:fp16|float16)\b', re.I)),
    ('fp8', re.compile(r'\b(?:fp8|float8)\b', re.I)),
    ('quant', re.compile(r'\b(?:awq|gptq|int4|int8|nf4|bnb|4bit|8bit|gguf|marlin)\b', re.I)),
)


def _precision(text):
    return next((name for name, pattern in _PRECISIONS if pattern.search(text)), '')
