"""Compute efficiency and waste metrics (stdlib-only, pure functions).

Shared by the scheduler hub, web dashboard, and reports so all surfaces use identical definitions:

1. Goodput efficiency = measured job rate / best n=1 (solo GPU) reference rate for the same family.
   Rate comes from the 10-minute progress-file slope (receipt.rate_per_s).
   n=1 references combine live throughput stats, solo attempts (>=30 min, >=2 samples), and persisted 7-day refs.
2. MFU = flops_per_step * rate_per_s / dense BF16 peak TFLOPS for the GPU.
   Computed only when `# flops_per_step=<n>` (or receipt.flops_per_step) is explicitly provided.
3. Wasted GPU-hours (per family, per time window):
   a) fail: state in {failed, lost}, excluding HOST_OOM backoffs and preemptions;
   b) cancel: reason starts with 'halving' or 'cancel', or hdr has halving_elim;
   c) stack contention loss = shared GPU-hours * (1 - rate / same-tier n=1 ref) when co-located.
   Shared GPU-hours split each GPU's active interval evenly across the n concurrent jobs on that card.
"""
from __future__ import annotations

import re
import time

# Dense BF16 Tensor Core peak TFLOPS (FP32 accumulate, no 2:4 sparsity) per GPU, from NVIDIA datasheets/whitepapers.
PEAKS = [
    (r'H200.*NVL|NVL.*H200', 835.5, 'H200 NVL', ''), (r'H200', 989.5, 'H200 SXM', ''),
    (r'H800.*PCIE', 756.0, 'H800 PCIe', ''), (r'H800', 989.5, 'H800 SXM', ''),
    (r'H100.*PCIE', 756.0, 'H100 PCIe', ''), (r'H100.*NVL', 835.5, 'H100 NVL', ''), (r'H100', 989.5, 'H100 SXM', ''),
    (r'A800', 312.0, 'A800', ''), (r'A100', 312.0, 'A100', ''),
    (r'L40S', 362.05, 'L40S', ''), (r'L40\b', 181.05, 'L40', ''), (r'\bL4\b', 121.0, 'L4', ''),
    (r'4090\s*D\b', 147.1, 'RTX 4090 D', 'estimated'), (r'4090.*LAPTOP', None, 'RTX 4090 Laptop', ''), (r'4090', 165.2, 'RTX 4090', ''),
    (r'5090.*LAPTOP', 114.0, 'RTX 5090 Laptop', 'estimated'), (r'5090', 209.5, 'RTX 5090', ''),
]
TIER_NAME = {'a100': 'A100', 'l4': 'L4', '141g': 'H200 NVL', '80g': 'A800', '32g': 'L40S'}  # Fallback GPU model when telemetry name is absent
_FLOPS = re.compile(r'^\s*#\s*flops_per_step\s*=\s*([0-9][0-9.eE+-]*)', re.M)
WINDOW_STACK_MIN = 1.05     # Time-averaged jobs on the same card > 1.05 counts as co-located/stacked
SOLO_MAX = 1.02             # <= 1.02 counts as solo execution eligible for n=1 reference
SOLO_MIN_RUN_S = 1800.0     # Minimum duration (30 min) for a solo n=1 reference sample
EFF_MAX = 1.5               # Ratios above 1.5x indicate incomparable units/phases; omit efficiency


def peak_tflops(name='', total_gib=None, tier=''):
    """Return (tflops, model, note) or None."""
    n = str(name or '').upper().strip()
    if not n or n in ('GPU', 'NVIDIA', 'UNKNOWN'):
        n = TIER_NAME.get(str(tier or '').lower(), '').upper()
    if '5090' in n and 'LAPTOP' not in n and total_gib and 0 < total_gib < 28:
        n += ' LAPTOP'
    for pat, tf, model, note in PEAKS:
        if re.search(pat, n):
            return (tf, model, note) if tf else None
    return None


def flops_per_step(script='', receipt=None):
    v = (receipt or {}).get('flops_per_step')
    if not isinstance(v, (int, float)):
        m = _FLOPS.search(script or '')
        try:
            v = float(m.group(1)) if m else None
        except ValueError:
            v = None
    return float(v) if isinstance(v, (int, float)) and v > 0 else None


def kind(row):
    """Classify an attempt for waste accounting: fail | cancel | preempt | done | running."""
    st, why = row.get('state'), str(row.get('reason') or '')
    tw = str(row.get('task_reason') or '')
    if why.startswith(('halving', 'cancel')) or tw.startswith('halving'):
        return 'cancel'
    if st in ('failed', 'lost'):
        return 'preempt' if 'HOST_OOM' in why else 'fail'
    if st == 'preempted':
        return 'preempt'
    return 'running' if st in ('starting', 'running') else 'done'


def share(rows, t0, t1):
    """Sweep per-GPU intervals to populate gpu_h (shared within [t0, t1]), n_avg, mixed, and run_s.

    Each row needs id, slot, start, end (None if still running, capped at t1), and family.
    """
    by = {}
    for r in rows:
        r.update(gpu_h=0.0, n_avg=None, mixed=False, _t=0.0, _n=0.0)
        if r.get('start') and r.get('slot'):
            by.setdefault(r['slot'], []).append(r)
    for rs in by.values():
        ev = sorted({x for r in rs for x in (r['start'], r['end'] if r.get('end') else t1)})
        for a, b in zip(ev, ev[1:]):
            if b <= a:
                continue
            on = [r for r in rs if r['start'] <= a and (r['end'] if r.get('end') else t1) >= b]
            if not on:
                continue
            k, fams = len(on), {r.get('family') for r in on}
            lo, hi = max(a, t0), min(b, t1)
            for r in on:
                r['_t'] += b - a
                r['_n'] += (b - a) * k
                if len(fams) > 1:
                    r['mixed'] = True
                if hi > lo:
                    r['gpu_h'] += (hi - lo) / k / 3600
    for r in rows:
        t, n = r.pop('_t', 0.0), r.pop('_n', 0.0)
        r['n_avg'] = round(n / t, 3) if t > 0 else None
        r['run_s'] = t
    return rows


def refs(rows, extra=None):
    """Build (family, tier) -> solo n=1 reference rate from share()-processed rows plus optional extra refs.

    Only retains solo attempts (>=30 min) whose rate is at least 1/4 of the (family, tier) median so
    slow tail/eval segments do not pollute the n=1 baseline.
    """
    g, allr = {}, {}
    for r in rows:
        if r.get('rate') and r['rate'] > 0 and r.get('tier'):
            allr.setdefault((r['family'], r['tier']), []).append(float(r['rate']))
    for r in rows:
        k = (r.get('family'), r.get('tier'))
        if (r.get('rate') and r['rate'] > 0 and r.get('n_avg') is not None and r['n_avg'] <= SOLO_MAX and r.get('tier')
                and (r.get('run_s') or 0) >= SOLO_MIN_RUN_S and r['rate'] >= 0.25 * sorted(allr[k])[len(allr[k]) // 2]):
            g.setdefault(k, []).append(float(r['rate']))
    out = {k: sorted(v)[len(v) // 2] for k, v in g.items() if len(v) >= 2}
    for k, v in (extra or {}).items():
        if isinstance(v, (int, float)) and v > 0:
            out[k] = max(out.get(k, 0.0), float(v))
    return out


def best(ref):
    """Map family -> (best n=1 rate, tier)."""
    out = {}
    for (fam, tier), v in ref.items():
        if v > out.get(fam, (0.0, ''))[0]:
            out[fam] = (v, tier)
    return out


def metrics(row, ref, bst=None):
    """Compute per-attempt goodput metrics: eff, ref, ref_tier, stack_eff, mfu, and n."""
    bst = bst if bst is not None else best(ref)
    rate, fam = row.get('rate'), row.get('family')
    out = dict(eff=None, ref=None, ref_tier=None, stack_eff=None, mfu=None, n=row.get('n_avg'))
    if isinstance(rate, (int, float)) and rate > 0:
        if fam in bst and rate / bst[fam][0] <= EFF_MAX:
            out.update(eff=round(rate / bst[fam][0], 4), ref=round(bst[fam][0], 6), ref_tier=bst[fam][1])
        same = ref.get((fam, row.get('tier')))
        if same and rate / same <= EFF_MAX:
            out['stack_eff'] = round(rate / same, 4)
        pk = peak_tflops(row.get('gpu_name'), row.get('total_gib'), row.get('tier'))
        if row.get('flops') and pk:
            out['mfu'] = round(row['flops'] * rate / (pk[0] * 1e12), 4)
    return out


def waste(rows, ref, t0, t1):
    """Aggregate GPU-hours and waste per family over [t0, t1] (rows must already be processed by share())."""
    bst = best(ref)
    fams = {}
    for r in rows:
        h = r.get('gpu_h') or 0.0
        if h <= 0:
            continue
        f = fams.setdefault(r.get('family') or r.get('id'), dict(gpu_h=0.0, fail_h=0.0, cancel_h=0.0, stack_h=0.0, stack_cov_h=0.0,
                                                                stacked_h=0.0, eff_w=0.0, eff_h=0.0, mfu_w=0.0, mfu_h=0.0, n=0, line=r.get('line', '')))
        f['gpu_h'] += h
        f['n'] += 1
        k = kind(r)
        if k == 'fail':
            f['fail_h'] += h
        elif k == 'cancel':
            f['cancel_h'] += h
        m = metrics(r, ref, bst)
        if k in ('done', 'running'):
            if (r.get('n_avg') or 1) > WINDOW_STACK_MIN:
                f['stacked_h'] += h
                if m['stack_eff'] is not None:
                    f['stack_h'] += h * max(0.0, 1 - min(1.0, m['stack_eff']))
                    f['stack_cov_h'] += h
            if m['eff'] is not None:
                f['eff_w'] += h * m['eff']
                f['eff_h'] += h
            if m['mfu'] is not None:
                f['mfu_w'] += h * m['mfu']
                f['mfu_h'] += h
    out = []
    for fam, f in fams.items():
        out.append(dict(family=fam, line=f['line'], attempts=f['n'], gpu_h=round(f['gpu_h'], 3), fail_h=round(f['fail_h'], 3),
                        cancel_h=round(f['cancel_h'], 3), stack_h=round(f['stack_h'], 3), stacked_h=round(f['stacked_h'], 3),
                        stack_cov_h=round(f['stack_cov_h'], 3),
                        waste_h=round(f['fail_h'] + f['cancel_h'] + f['stack_h'], 3),
                        eff=round(f['eff_w'] / f['eff_h'], 4) if f['eff_h'] else None, eff_cov_h=round(f['eff_h'], 3),
                        mfu=round(f['mfu_w'] / f['mfu_h'], 4) if f['mfu_h'] else None))
    out.sort(key=lambda x: (-x['waste_h'], -x['gpu_h']))
    tot = {k: round(sum(x[k] for x in out), 3) for k in ('gpu_h', 'fail_h', 'cancel_h', 'stack_h', 'waste_h', 'stacked_h', 'stack_cov_h')}
    return dict(t0=t0, t1=t1, families=out, total=tot, refs=len(ref))


def midnight(now=None):
    now = time.time() if now is None else now
    return time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))


def task_reason(t):
    h = (t.get('hdr') if isinstance(t, dict) else getattr(t, 'hdr', None)) or {}
    el = h.get('halving_elim')
    return ('halving ' + str(el.get('reason', '') if isinstance(el, dict) else el)) if el else h.get('cancel_reason', '')


def annotate(view, attempts, tasks, now, st):
    """Attach attempts[*].goodput, view['waste'], and view['n1_ref'] in-place (recomputed every 60s via `st` cache)."""
    try:
        slots = view.get('slots') or {}
        if now - st.get('ts', 0) > 60:
            rows = []
            for a in attempts:
                sl, t = slots.get(a.slot) or {}, tasks.get(a.task)
                if sl.get('index') is None or not a.started_ts:
                    continue
                rows.append(dict(id=a.id, slot=a.slot, start=a.started_ts, end=None if a.state in ('starting', 'running') else a.finished_ts,
                                 state=a.state, reason=a.reason, task_reason=task_reason(t),
                                 family=getattr(t, 'family', '') or a.task, line=getattr(t, 'line', ''), tier=sl.get('tier'),
                                 rate=(a.receipt or {}).get('rate_per_s'), gpu_name=sl.get('name'), total_gib=sl.get('vram'),
                                 flops=flops_per_step(getattr(t, 'script', ''), a.receipt)))
            share(rows, midnight(now), now)
            ref = refs(rows, st.get('extra'))
            st.update(ts=now, ref=ref, best=best(ref), rows={r['id']: r for r in rows}, waste=waste(rows, ref, midnight(now), now))
        live_metrics(view.get('attempts') or {}, st['rows'], st['ref'], st['best'])
        view['waste'] = st['waste']
        view['n1_ref'] = [dict(family=f, tier=tr, rate=round(r, 6)) for (f, tr), r in sorted(st['ref'].items())]
    except Exception:  # noqa: BLE001
        pass
    return view


def live_metrics(atts, rows, ref, bst):
    """Attach live goodput dict (eff, ref, ref_tier, stack_eff, mfu, n, card_eff) to active attempts."""
    live, card, cnt = {}, {}, {}
    alive = [(aid, v) for aid, v in atts.items() if v.get('state') in ('starting', 'running')]
    for aid, v in alive:
        if aid in rows:
            m = metrics(dict(rows[aid], rate=(v.get('receipt') or {}).get('rate_per_s')), ref, bst)
            live[aid] = m
            if m['eff'] is not None:
                k = (v.get('slot'), rows[aid]['family'])
                card[k] = card.get(k, 0.0) + m['eff']
                cnt[k] = cnt.get(k, 0) + 1
    for aid, m in live.items():
        v = atts[aid]
        n = sum(1 for _, x in alive if x.get('slot') == v.get('slot'))
        k = (v.get('slot'), rows[aid]['family'])
        # Only sum card-level efficiency when all n co-located jobs share the same family (rates are comparable).
        v['goodput'] = dict(m, n=n, card_eff=round(card[k], 4) if m['eff'] is not None and n > 1 and cnt.get(k) == n else None)
    return atts
