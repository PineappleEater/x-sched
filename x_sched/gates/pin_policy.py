"""Hard-pin and exclusive-GPU admission policy.

Pure functions with no I/O; applied to new submissions only.
Format: `<enum>[,<enum>...][: note]`, for example:
`vllm_whole_card: vLLM server using gpu_memory_utilization=0.9` or
`hw_timing_fairness,huge_data: latency benchmark on gpu-node-a`.
"""
from __future__ import annotations

import re

PIN_REASONS = {
    'hw_timing_fairness': 'Latency/throughput comparison requires identical GPU hardware',
    'vram_physical_min': 'Minimum physical VRAM per GPU; smaller GPUs cannot fit or shard the workload',
    'vllm_whole_card': 'vLLM/SGLang reserves gpu_memory_utilization across the whole card and requires exclusive access',
    'debug_single_host': 'Single-host debugging or reproduction only',
    'checkpoint_resume': 'Resuming from a checkpoint stored on a specific host',
    'data_local_only': 'Data or upstream artifacts only exist on these hosts and cannot be registered/staged',
    'huge_data': 'Input datasets total >=300 GB, making cross-host staging impractical (verified against registered needs sizes)',
    'sealed_data': 'Frozen test split or restricted raw data that must remain on its host and never be copied',
    'eval_holdout': 'Held-out evaluation split restricted to private cluster pools (never softened to external/ephemeral pools)',
    'shared_fs_pool': 'Workload reads/writes a shared filesystem pool (free to schedule across nodes within the same storage pool)',
    'host_credentials': 'Workload relies on host-local API credentials/keys or local ledger files (never redistributed)',
}
# Retired enum tokens: rejected on new submissions while remaining parseable for existing queued jobs.
RETIRED = {
    'data_local_only': 'data_local_only is retired: declare # needs=<data_tag> / # outputs=<rel_path> / # env=<env_tag> '
                       'so the scheduler stages checkpoints, data, and environments automatically (see docs/architecture.md)',
}
HUGE_DATA_MIN_BYTES = 300 * 10**9  # Minimum registered needs size for huge_data (>=300 GB)
# Allowed reasons for hard-pinned submissions (explicit pools=, pin=hard, or hard machines=).
HARD_PIN_REASONS = frozenset(k for k in PIN_REASONS if k not in RETIRED)
# Exclusive whole-GPU access only accepts reasons tied to card/hardware requirements, not data locality.
EXCLUSIVE_REASONS = frozenset(('vllm_whole_card', 'hw_timing_fairness', 'vram_physical_min',
                               'debug_single_host'))
MACHINE_REASONS = frozenset(PIN_REASONS)
CLASS_REASONS = frozenset(('hw_timing_fairness', 'vram_physical_min', 'vllm_whole_card',
                           'debug_single_host'))
CHECKPOINT_FIELDS = ('resume_from', 'checkpoint_path', 'checkpoint_dir', 'resume_machine')
_HEAD = re.compile(r'^\s*([a-z_]+(?:\s*[,+]\s*[a-z_]+)*)\s*(?::|$|\s)')


def parse(text):
    """Return the enum tokens at the start of pin_reason; free text yields ()."""
    m = _HEAD.match(str(text or '').lower())
    if not m:
        return ()
    tokens = tuple(t.strip() for t in re.split(r'[,+]', m.group(1)) if t.strip())
    return tokens if tokens and all(t in PIN_REASONS for t in tokens) else ()


def _choices(allowed):
    return '|'.join(k for k in PIN_REASONS if k in allowed)


def admit(pin_reason, *, hard, label_bytes=None):
    """Validate pin_reason on submission (shared by CLI and hub admission). Returns rejection reasons ([] = accepted).

    `hard` indicates whether the job has a hard pin (pools=/pin=hard/hard machines=).
    `label_bytes` is the total registered byte size of `needs` tags (None skips the huge_data threshold check).
    """
    text = str(pin_reason or '').strip()
    toks = parse(text)
    head = re.match(r'^\s*([a-z_]+)', text.lower())
    why = []
    retired = [t for t in toks if t in RETIRED] or ([head.group(1)] if head and head.group(1) in RETIRED else [])
    if retired:
        return [f'PIN_REASON_RETIRED: pin_reason={text[:80]!r}. ' + RETIRED[retired[0]]]
    if text and not toks:
        why.append(f'PIN_REASON_ENUM: pin_reason={text[:80]!r} must start with a valid enum token; '
                   f'format: <enum>[: note], enum in {{{_choices(HARD_PIN_REASONS)}}}')
    elif hard and not text:
        why.append(f'PIN_REASON_REQUIRED: hard pin (pools= / pin=hard) requires pin_reason in {{{_choices(HARD_PIN_REASONS)}}}; '
                   'if you only need data/checkpoints/env from that host, declare # needs= / # outputs= / # env= for automatic staging')
    if 'huge_data' in toks and label_bytes is not None and label_bytes < HUGE_DATA_MIN_BYTES:
        why.append(f'PIN_REASON_HUGE_DATA: huge_data requires total registered needs >=300 GB, got {label_bytes / 1e9:.1f} GB; '
                   'smaller datasets are staged automatically—remove the hard pin')
    return why


def requirements(*, exclusive, hard_machines, gpu_class):
    """List (what, allowed-set) pairs that a submission must justify with pin_reason."""
    needs = []
    if exclusive:
        needs.append(('exclusive_gpu=1', EXCLUSIVE_REASONS))
    if hard_machines:
        needs.append(('hard-pinned machines ' + ','.join(sorted(hard_machines)), MACHINE_REASONS))
    if gpu_class:
        needs.append(('gpu_class=' + gpu_class, CLASS_REASONS))
    return needs


def check(name, combined, *, exclusive, hard_machines, gpu_class, checkpoint):
    """Raise StateConflict with an actionable message, or return the enum tokens.

    A checkpoint binding is itself the reason (checkpoint_resume) and is
    filled in automatically; it is still a hard restriction, never dropped.
    """
    tokens = parse(combined.get('pin_reason'))
    if checkpoint and not tokens:
        tokens = ('checkpoint_resume',)
        note = str(combined.get('pin_reason') or '').strip()
        combined['pin_reason'] = 'checkpoint_resume' + (': ' + note if note else '')
    missing = []
    for what, allowed in requirements(exclusive=exclusive, hard_machines=hard_machines, gpu_class=gpu_class):
        if not set(tokens) & allowed:
            missing.append((what, allowed))
    if missing:
        given = str(combined.get('pin_reason') or '').strip()
        parts = ['; '.join(what + ' requires pin_reason in {' + _choices(allowed) + '}' for what, allowed in missing)]
        parts.append('current pin_reason=' + (repr(given[:80]) if given else 'empty'))
        parts.append('syntax: # pin_reason=<enum>[: note] (plan key: pin_reason; CLI: --pin-reason)')
        hints = []
        if any(w.startswith('exclusive_gpu') for w, _ in missing):
            hints.append('Drop exclusive_gpu if whole-card isolation is unnecessary so the scheduler can co-locate by peak VRAM; '
                         'vLLM services reserving whole-card gpu_memory_utilization must specify vllm_whole_card')
        if any(w.startswith('hard-pinned') for w, _ in missing):
            hints.append('For a soft preference, omit pin=hard and pass machines= only (relaxes after waiting); '
                         'for data locality, use needs=<tag> so the scheduler places on hosts with that data')
        if any(w.startswith('gpu_class') for w, _ in missing):
            hints.append('Drop gpu_class unless a specific GPU model is required; express VRAM needs via gpu_gib/tiers')
        from .store import StateConflict
        raise StateConflict('PIN_REASON_REQUIRED: ' + name + ': ' + '. '.join(parts + hints))
    return tokens


def check_specs(specs, header_fn, *, mode='enforce', artifact_bytes=None):
    """Evaluate pin_policy across submission specs for ``mode`` in ``('off', 'warn', 'enforce')``.

    Returns ``(warnings, errors)``:
      - ``off``: ``([], [])`` (hard pins allowed without ``pin_reason``; retired tokens not rejected).
      - ``warn``: missing/invalid ``pin_reason`` emitted as warnings; retired tokens still rejected.
      - ``enforce``: all violations returned as errors.
    """
    m = str(mode or 'enforce').strip().lower()
    if m == 'off':
        return [], []
    warnings, errors = [], []
    for sp in specs:
        name = sp.get('name') or '?'
        h = header_fn(sp.get('script') or '')
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        reason = str(h.get('pin_reason') or '').strip()
        pinned = bool(h.get('pools')) or (bool(h.get('machines')) and not h.get('anywhere')) or str(h.get('exclusive_gpu')) == '1'
        hard = bool(h.get('pools')) or (
            bool(h.get('machines'))
            and not h.get('anywhere')
            and (str(h.get('pin') or '').lower() in ('hard', 'compliance') or bool(reason))
        )
        lb = None
        if artifact_bytes is not None and 'huge_data' in reason:
            needs = h.get('needs') or ()
            if isinstance(needs, str):
                needs = [x.strip() for x in needs.split(',') if x.strip()]
            if callable(artifact_bytes):
                lb = artifact_bytes(needs)
            elif isinstance(artifact_bytes, dict):
                lb = sum(int(artifact_bytes[x]) for x in needs if x in artifact_bytes)
        why = admit(reason, hard=hard, label_bytes=lb)
        why = why if pinned else [w for w in why if w.startswith('PIN_REASON_RETIRED')]
        for w in why:
            msg = f'{name}: {w}'
            if m == 'warn' and not w.startswith('PIN_REASON_RETIRED'):
                warnings.append(msg)
            else:
                errors.append(msg)
    return warnings, errors
