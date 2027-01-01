"""Cooperative, single-GPU checkpoint handoff through the normal agent poll.

Opt in with # elastic_yield=1, # resumable=1 and one # checkpoint_files=...
relative to XP_WORK. At a safe boundary, if XK_YIELD_FILE exists, atomically
replace the checkpoint and exit 85. Load XK_RESUME_FROM when nonempty.
Use a task-private path. Only the application can validate its file format.
"""
from __future__ import annotations

import math
import re

from .machine_policy import gpu_state
from .workdir import placed


def opted_in(script, header):
    if 'elastic_yield' in header:
        return str(header['elastic_yield']) == '1'
    # Only inspect the leading comment block, never embedded scripts or here-docs.
    value = None
    for line in script.splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            break
        if match := re.fullmatch(r'#\s*elastic_yield\s*=\s*(.*)', line):
            value = match[1]
    return value == '1'


def _checkpoints(t):
    """The checkpoints of a task, relative to the workspace of a node."""
    return placed(t.hdr, t.hdr.get('checkpoint_files') or ())


def eligible(t):
    files = t.hdr.get('checkpoint_files')
    return (t.hdr.get('elastic_yield') is True and t.resumable and not t.items
            and t.req.vram > 0 and t.req.gpus == 1 and str(t.hdr.get('kind')).strip().lower() != 'api'
            and isinstance(files, list) and len(files) == 1 and isinstance(files[0], str) and bool(files[0]))


def pressured(card, fraction):
    # external_gib can include an estimate from declared job sizes. Only use
    # positive process attribution, never that estimate or a sliding peak.
    used, total, ext = (card.get(k) for k in ('used_gib', 'total_gib', 'observed_external_gib'))
    return (card.get('state') == 'up'
            and all(type(v) in (float, int) and math.isfinite(v) for v in (used, total, ext))
            and 0 < ext <= used <= total and used > total * fraction)


def select(host, hb, machine, access, attempts, tasks):
    """Select at most one attempt on this host, preserving distinct base cards."""
    base, frac = machine.get('base_cards'), machine.get('yield_mem_frac')
    if (type(base) is not int or base < 0 or type(frac) not in (float, int)
            or not 0 <= frac <= 1 or hb.get('disk_write_err')):
        return None
    cards, running = hb.get('cards') or {}, hb.get('running') or {}
    # The panel numbers guaranteed cards in GPU order, excluding lent/off cards.
    usable = sorted((i for i in cards if i.isdigit() and gpu_state(access.get(i)) == 'use'), key=int)
    hot = {i for i in usable[base:] if pressured(cards[i], frac)}
    if not hot:
        return None
    occupied, candidates, writers = set(), [], {}
    for aid, row in running.items():
        a = attempts.get(aid)
        if not a or a.host != host or a.state != 'running' or a.gpu is None or not row.get('pid'):
            continue
        if a.draining and a.reason.startswith('elastic_yield:'):
            return None  # Wait for this exit and measure pressure again.
        if a.stopping or a.draining:
            continue
        slots = a.slots or [a.slot]
        occupied.update(slots)
        t = tasks.get(a.task)
        if t:
            for path in _checkpoints(t):
                writers[path] = writers.get(path, 0) + 1
        if (t and t.state == 'running' and not a.array and slots == [f'{host}/{a.gpu}'] and a.gpu in hot
                and eligible(t) and isinstance(row.get('yield_id'), str) and row['yield_id']
                and not row.get('yield_requested')):
            candidates.append(a)
    if len(occupied.intersection(f'{host}/{i}' for i in usable)) <= base:
        return None
    unique = (a for a in candidates if writers[_checkpoints(tasks[a.task])[0]] == 1)
    return max(unique, key=lambda a: (a.started_ts, a.dispatched_ts, a.id), default=None)


def confirmed(t, a, proof):
    """Require the final exit proof for this specific request, never an old ckpt_ts."""
    if not isinstance(proof, dict) or not eligible(t) or not a.draining or a.stopping:
        return False
    stamp = proof.get('stamp')
    return (proof.get('attempt') == a.id and proof.get('host') == a.host
            and proof.get('path') == t.hdr['checkpoint_files'][0]
            and proof.get('token') and a.reason == 'elastic_yield:' + str(proof['token'])
            and isinstance(stamp, list) and len(stamp) == 5
            and all(type(n) is int and n >= 0 for n in stamp) and stamp[2] > 0 and stamp[3] > 0)
