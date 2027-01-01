"""What a job says to the gates in `# key=value` lines, and what follows from its name and its headers."""
import dataclasses
import functools
import math
import re

from ..kernel.schema import family
from .receipts import Receipt

GATE_KEYS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
             'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
             'perf_lint_exempt', 'stream_predictions')
_SIGNED_PROBE_KEYS = ('perf_runner', 'signed_probe', 'probe_script')
DIRECTIVES = GATE_KEYS + ('cpu_phase_ok', 'serial_ok', 'underpacked_waiver') + _SIGNED_PROBE_KEYS
_DIRECTIVE = re.compile(r'^[ \t]*#[ \t]*(' + '|'.join(DIRECTIVES) + r')[ \t]*=[ \t]*(.*?)[ \t\r]*$', re.M)
_VERSION = re.compile(r'(?:-(?:v|r|c)\d+[a-z]?)+$')        # of a job that is sent again: -v3a, -r30b, -c4
_SMOKE = re.compile(r'(^|[-_.])smoke($|[-_.])', re.I)


@dataclasses.dataclass
class Job:
    """One job of a submission, as the performance gate sees it."""
    name: str
    script: str
    h: dict                     # its headers, as the Hub is going to get them
    d: dict                     # what it says to the gates
    root: str                   # the directory to which its paths belong

    @property
    def gpu_gib(self):
        return float(self.h.get('gpu_gib') or 0)

    @property
    def kind(self):
        return self.d.get('kind', '').strip().lower()

    @property
    def hours(self):
        """How long it expects to take, or 0 if it does not say."""
        return (positive(self.h.get('est_s')) or 0.0) / 3600 or positive(self.h.get('est_h')) or 0.0

    @functools.cached_property
    def receipt(self):
        """What `# perf_receipt=` names, or None. Notes may follow the name."""
        words = (self.d.get('perf_receipt') or '').split()
        return Receipt(words[0], self.root) if words else None

    @property
    def pinned(self):
        """Whether it may only run on certain nodes."""
        return bool(self.h.get('pools') or self.h.get('machines') and str(self.h.get('anywhere') or '').strip().lower() not in ('1', 'true', 'yes'))


def jobs_of(specs, header_fn, root, extra=None):
    return [Job(sp.get('name', '?'), sp.get('script') or '', h, job_directives(sp, extra), root) for sp, h in zip(specs, merged_headers(specs, header_fn))]


def job_directives(sp, extra=None):
    """What a job says to the gates: {key: text}.

    First come the fields that were given with the job, for example in a plan, then the `# key=value` lines of its script, of which the first counts,
    and then `extra`, which is for the whole submission."""
    d = {}
    for source in (sp.get('header') or {}, dict(reversed(_DIRECTIVE.findall(sp.get('script') or ''))), extra or {}):
        d = {**{k: str(v) for k, v in source.items() if k in DIRECTIVES and v not in (None, '')}, **d}
    return d


def merged_headers(specs, header_fn):
    """What the Hub gets for each job: the headers of its script, and over them what was given with the submission."""
    return [{**header_fn(sp.get('script') or ''), **{k: v for k, v in (sp.get('header') or {}).items() if v is not None}} for sp in specs]


def exempt_ok(v):
    """Whether there is a reason to skip a rule, and not just a `1`."""
    return len((v or '').strip()) >= 4


def as_int(v):
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def positive(v):
    """`v` as a number above zero, or None."""
    try:
        x = float(str(v).strip())
        return x if math.isfinite(x) and x > 0 else None
    except (TypeError, ValueError):
        return None


def job_gpu_h(h):
    """The GPU hours that a job expects to need, with all of its GPUs and all items of an array: 1 for each if it does not say, 0 without a GPU."""
    if float(h.get('gpu_gib') or 0) <= 0:
        return 0.0
    est = float(h.get('est_s') or 0) or float(h.get('est_h') or 0) * 3600 or 3600.0
    return est * max(1, int(h.get('items') or 0)) * max(1, int(h.get('gpus') or 0)) / 3600


def is_probe(name, d):
    """Whether this is a short run that only measures."""
    return str(d.get('perf_probe') or '').strip().lower() in ('1', 'yes', 'true', 'on') or bool(_SMOKE.search(name or ''))


def fam_root(name):
    """The family of a job, whatever its version: `eval-s3-v2` and `eval-s1` are both `eval`."""
    return family(_VERSION.sub('', name or ''))
