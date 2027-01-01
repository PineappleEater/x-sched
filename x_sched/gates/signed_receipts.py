"""Receipts that perf_kit.train_runner has measured and signed: which jobs need one, and what is wrong with it. probe_receipt_gate.py reads the file."""
import os

from . import probe_receipt_gate
from .directives import positive

_YES = ('1', 'true', 'yes', 'on')


def switched_off():
    """The environment variable with which the user does without them, or ''."""
    if os.environ.get('XSCHED_REQUIRE_SIGNED_PROBE', '1').strip() == '0':
        return 'XSCHED_REQUIRE_SIGNED_PROBE=0'
    allow = os.environ.get('XSCHED_ALLOW_LEGACY_RECEIPT', '').strip().lower()
    return f'XSCHED_ALLOW_LEGACY_RECEIPT={allow}' if allow in _YES else ''


def is_signed(receipt):
    return receipt is not None and probe_receipt_gate.is_signed_receipt_candidate(receipt.path)


def is_offered(job):
    """Whether a job has one, or says so."""
    return (is_signed(job.receipt) or str(job.d.get('perf_runner') or '').strip().lower() == 'train_runner'
            or str(job.d.get('signed_probe') or '').strip().lower() in _YES)


def check(job, jobs_in_batch):
    """{ok, verdict, problems, warnings} for the receipt of a job, which may also be missing."""
    script = (job.d.get('probe_script') or '').strip()
    res = probe_receipt_gate.check_probe_receipt(
        job.receipt.path if job.receipt else None,
        script_path=os.path.join(job.root, script) if script else None,
        est_h=job.hours,
        batch_count=jobs_in_batch,
        gpu_count=max(1, int(job.h.get('gpus') or 1)),
        pack_exempt=job.d.get('pack_exempt'),
        slot_gib=positive(job.h.get('slot_gib')),
        require_signed=True,
    )
    return {**res, 'problems': [f'{job.name} [{",".join(res["codes"])}]: {msg}' for msg in res['problems']]}


def dead_zone_problem(job):
    """A job that needs about half of a GPU has to measure two at once. Words in `# pack_exempt=` are not enough. Returns '' if there is none."""
    if not job.receipt:
        return ''
    peak, size = job.receipt.vram_peak, positive(job.h.get('slot_gib')) or job.receipt.slot_gib
    low, high = probe_receipt_gate.DEAD_ZONE
    if peak is None or size is None or not low <= peak / size <= high:
        return ''
    return (f'{job.name} [PACK_DEAD_ZONE_UNPROVEN]: vram_frac={peak / size:.3f} is in packing dead zone '
            f'[{low:.2f}, {high:.2f}]; free-text # pack_exempt={job.d.get("pack_exempt")!r} is rejected '
            f'(requires signed JSON receipt with valid two_slot_evidence)')
