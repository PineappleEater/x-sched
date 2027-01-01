"""What the Hub says about a job (`x-sched show`, `x-sched why`) and about a node that takes none."""
from __future__ import annotations

import dataclasses
import re
import time
from pathlib import Path

from ..cluster import silent_nodes
from . import job_env, machine_policy, solver
from .schema import ALIVE, calib_key, to_doc


def task_doc(t):
    """A task as others may see it."""
    doc = to_doc(t)
    if doc['hdr'].get('env_vars'):
        doc['hdr']['env_vars'] = job_env.shown(doc['hdr']['env_vars'])
    return doc


def show(hub, name):
    t = hub.tasks[name]                              # an earlier job of this name may have left attempts behind
    out = dict(task=task_doc(t), items=hub.items.get(name), attempts=[to_doc(a) for a in hub.attempts.values() if a.task == name and a.dispatched_ts >= t.submit_ts])
    note_silence(out['attempts'], hub.view.get('offline') or {})
    out['output_locations'] = hub.output_locations(t)
    return out


def _gpu_note(hub, note):
    """Say why a GPU is not available: others use it, it is switched off, or the driver does not work. The solver only sees `down` or too small."""
    slot, _, why = note.partition(': ')
    host, _, index = slot.rpartition('/')
    card = (((hub.hosts.get(host) or {}).get('hb') or {}).get('cards') or {}).get(index) or {}
    if why == 'state down':
        return f"{slot}: {machine_policy.access_text(hub.switched_off.get(slot)) or card.get('why') or why}"
    if m := re.fullmatch(r'card limit ([\d.]+) GiB < request ([\d.]+) GiB', why):
        if float(card.get('limit_gib') or 0) < (need := float(m[2])) <= float(card.get('cap_gib') or 0):
            return f"{slot}: other programs use this GPU: {m[1]} of {card['cap_gib']:g} GiB are free, the job asks for {need:g} GiB"
    return note


def _owned_helps(hub, task, host):
    """Whether a job could start on a shared node if the programs of others did not matter there."""
    cards = (((hub.hosts.get(host) or {}).get('hb') or {}).get('cards') or {}).items()
    need = (hub.calib.get(task.id) or task.req).vram
    fit = [c for i, c in cards if f'{host}/{i}' not in hub.switched_off and float(c.get('cap_gib') or 0) - float(c.get('external_gib') or 0) >= need]
    return len(fit) >= max(1, task.req.gpus) and any('a shared node gives' in str(c.get('why')) for c in fit)


def offline_note(hub, host, now):
    """Since when a node does not report, why, and who acts next."""
    quiet = now - hub.hosts[host]['last'] if host in hub.hosts else None
    since = ('since x-sched started' if quiet is None else f'for {quiet:.0f} s' if quiet < 120 else f'for {quiet / 60:.0f} min' if quiet < 7200 else
             f'for {quiet / 3600:.0f} h')
    tried = silent_nodes.offline_nodes(Path(hub.base), {h: v['last'] for h, v in hub.hosts.items()})
    ssh = hub.cfg.get('ssh_of', {}).get(host, host)
    why = (tried.get(host) or next((v for v in tried.values() if v['ssh'] == ssh and v['denied']), {})).get('why')
    return (f"has not reported {since}{f': {why}' if why else ''}. "
            + silent_nodes.what_next(ssh, silent_nodes.refused_logins(tried, ssh), host in hub.cfg.get('revive', {}), hub.host_all_off(host)))


def offline_now(hub, hosts, now):
    """{node: what to tell the user} for the nodes that do not report. Just after a start of the Hub, those are only the ones that could not be connected."""
    tried = silent_nodes.offline_nodes(Path(hub.base))
    silent = lambda h: hosts[h]['stale'] if h in hosts else now - hub.since > 30 or tried.get(h, {}).get('at', 0) >= hub.since
    return {h: offline_note(hub, h, now) for h in hub.cfg.get('revive', {}) if silent(h)}


def note_silence(attempts, offline):
    """Say so if nothing is known at the moment about the node on which a job should be running."""
    for a in attempts:
        if a['state'] in ALIVE and a['host'] in offline:
            a['notes'] = [*(a.get('notes') or []), f"{a['host']} {offline[a['host']]}"]


def _paused(hub, host, now, stale_s):
    """Why a node takes no jobs at the moment."""
    h = hub.hosts[host]
    mem, said = (h.get('hb') or {}).get('mem') or {}, str(h.get('pause_reason') or '')
    if now - h['last'] > stale_s:
        return offline_note(hub, host, now)
    kind, _, disk = said.partition(':')
    if kind in ('disk_low', 'disk_err'):                 # agents up to 3.4.1 give only the path, or nothing
        return f"paused: {disk if ' ' in disk else (disk or 'its disk') + (' is nearly full' if kind == 'disk_low' else ' cannot be read')}"
    if said == 'pause_file':
        return 'paused by a PAUSE file'
    if said:
        return f'paused: {said}'
    if h['ram'] > 0 and float(mem.get('avail_gib') or 0) < float(mem.get('floor_gib') or 0):
        return f"has {mem['avail_gib']:g} GiB of free memory. It starts jobs only above {mem['floor_gib']:g} GiB (mem_floor_gib in cluster.json)"
    return 'paused: the storage it shares with another node is too slow at the moment' if h.get('shared_io_pause') else 'paused'


def _pin_and_colab_notes(hub, name, row):
    """What was decided about where the job may run: Colab, and its pins. `row` is the job in the view."""
    out = {}
    cw = hub.colab.why.get(name)
    if cw is not None:
        out['colab_auto'] = 'eligible for auto-Colab (pool:drive is a candidate pool)' if not cw else 'auto-Colab disabled: ' + cw
    if row.get('pin_no_reason'):
        out['pin_warning'] = (f"missing pin_reason for pin {','.join(row['pins'])}. Add # pin_reason=<reason> if a hard pin is required, "
                              f"or drop --machines / pass --anywhere (tasks with registered needs tags auto-soften after 30 min)")
    if row.get('auto_unpinned'):
        out['auto_unpinned'] = f"pin {','.join(row['auto_unpinned'])} had no pin_reason and waited 30 min; auto-softened to soft preference"
    if row.get('pin_softened'):
        ps = row['pin_softened']
        out['pin_softened'] = f"hard pin {','.join(ps.get('orig') or [])} softened to soft preference ({ps.get('why', '')})"
    return out


def _waiting_notes(hub, task, row):
    """Halving, and the other jobs that this one waits for. `task` is None if the Hub no longer keeps the job."""
    out = {}
    try:
        halving = hub.hv.why(task) if task is not None else None
    except RuntimeError:
        halving = None
    if halving or row.get('halving_elim'):
        out['halving'] = halving or dict(eliminated=row['halving_elim'])
    waiting = [p for p in row['after'] if hub.view['tasks'].get(p, {}).get('state') not in (None, 'done')
               and not hub.view['tasks'][p].get('halving_elim')]
    if waiting:
        out['waiting_for'] = {p: hub.view['tasks'][p]['state'] for p in waiting}
    if task is not None and task.hdr.get('sync_wait'):
        out['waiting_for_sync'] = {p: ((hub.tasks[p].hdr or {}).get('sync') or {}).get('state') for p in task.hdr['sync_wait'] if p in hub.tasks}
    return out


def _vram_changes(task, row):
    """Each reason why the job now asks for another amount of GPU memory than before."""
    changes = []
    if task.hdr.get('gpu_oom_sibling_from'):
        sf = task.hdr['gpu_oom_sibling_from']
        changes.append(f"sibling OOM escalation {sf.get('old')}G->{sf.get('new')}G (from task {sf.get('task')})")
    if task.hdr.get('gpu_oom'):
        last_o = task.hdr['gpu_oom'][-1]
        changes.append(f"GPU_OOM auto-escalation {last_o.get('old')}G->{last_o.get('new')}G (peak {last_o.get('peak')}G @ {last_o.get('slot')})")
    if row.get('calib') and row['calib'].get('vram') != row.get('gpu_gib'):
        k = int((task.hdr or {}).get('packed') or 0)
        fk = f'{task.family}:pack{k}' if k > 1 else task.family
        changes.append(f"family calibration {row.get('gpu_gib')}G->{row['calib'].get('vram')}G (calib_key={calib_key(fk)})")
    return changes


def _job_notes(hub, task, row):
    """What the job itself records: its target nodes, a pin that was kept, where its inputs are, and changes of its GPU memory."""
    out = {}
    if task.hdr.get('target_hosts'):
        out['target_hosts'] = list(task.hdr['target_hosts'])
    if task.hdr.get('pin_kept_why'):
        out['pin_kept_why'] = task.hdr['pin_kept_why']
    if task.artifacts_in:
        apools = {
            a: dict(sorted((hub.replicas.get(a) or {}).items()))
            for a in task.artifacts_in
            if not str(a).startswith(('code:', 'env:', 'work:', 'work-static:'))
        }
        if apools:
            out['artifact_pools'] = apools
    if changes := _vram_changes(task, row):
        out['vram_adjusted'] = '; '.join(changes)
    return out


def _explain_nodes(hub, name, task):
    """What the solver says about each node, in words that tell the user more, plus the nodes that have never reported."""
    out = solver.explain(hub.snap, name, time.time())
    for r in out['hosts']:
        if r.get('slots'):
            r['slots'] = [_gpu_note(hub, n) for n in r['slots']]
            r['owned_helps'] = task is not None and _owned_helps(hub, task, r['host'])
        if str(r['reason']).startswith('host paused') and r['host'] in hub.hosts:
            r['reason'] = _paused(hub, r['host'], time.time(), float(hub.cfg.get('stale_s', 60)))
    out['hosts'] += [dict(host=h, pool=hub.pool_of.get(h), reason=offline_note(hub, h, time.time())) for h in hub.cfg.get('revive', {})
                     if h not in hub.hosts and (out.get('pools') is None or hub.pool_of.get(h) in out['pools'])]
    excluded = (task.hdr.get('excluded') or {}) if task is not None else {}
    if excluded:
        out['auto_excluded'] = {
            h: f"auto-excluded after startup failure: {r} (run xctl retry after fixing to restore pools {task.hdr.get('pools0') or '(any)'})"
            for h, r in excluded.items()
        }
        for r in out['hosts']:
            if r.get('host') in excluded and str(r.get('reason', '')).startswith('pool '):
                r['reason'] = f"auto-excluded after startup failure ({excluded[r['host']]}); run xctl retry after fixing"
    return out


def _fits_without_pins(hub, name):
    """The nodes outside the job's pins where it could start now. None if the job has no pins."""
    pinned = next((x for x in hub.snap.tasks if x.id == name), None)
    if pinned is None or (pinned.pools is None and pinned.hosts is None):
        return None
    free = dataclasses.replace(hub.snap, tasks=tuple(dataclasses.replace(x, pools=None, hosts=None) if x.id == name else x for x in hub.snap.tasks))
    ex = solver.explain(free, name, time.time())
    return [r['host'] for r in ex.get('hosts', [])
            if ((pinned.pools is not None and r.get('pool') not in pinned.pools) or (pinned.hosts is not None and r.get('host') not in pinned.hosts))
            and not r.get('reason')
            and r.get('stage_s') == 0 and any(n.endswith('fits now') for n in r.get('slots') or [])]


def _block_for_inputs(hub, task, reason, out):
    """The inputs or the environment of the job are not ready to be sent anywhere."""
    out['portable_wait'] = reason
    out['blocked_reason'] = reason
    out['ready'] = False
    if hub.snap is not None and not out.get('hosts'):
        out['hosts'] = [
            dict(host=hname, pool=h.pool,
                 reason=(reason if (not task.pools or h.pool in task.pools) else f'pool {h.pool} not in allowed {sorted(task.pools)}'))
            for hname, h in sorted(hub.snap.hosts.items())
        ]


def _block_held_nodes(hold, out):
    """The solver chose a node, but the job was not sent there because something is missing in its pool."""
    out['dispatch_blocked'] = dict(hold)
    missing = ', '.join((hold.get('missing') or ())[:4])
    detail = hold.get('detail') or ''
    msg = (f"deps not ready on {hold.get('pool')}: {missing}" + (f" ({detail})" if detail else '')) if missing else (detail or 'dispatch blocked')
    out['blocked_reason'] = msg
    out['ready'] = False
    for r in out.get('hosts') or []:
        if r.get('host') == hold.get('host') or r.get('pool') == hold.get('pool'):
            r['reason'] = msg
            r.pop('slots', None)


def _add_blocks(hub, name, task, out):
    """Add to `out` what holds the job back even if a node fits. A later block may replace the `blocked_reason` of an earlier one."""
    try:
        out.update(hub.portable_why(task))
    except RuntimeError:
        pass
    if name in hub.port_wait:
        _block_for_inputs(hub, task, hub.port_wait[name], out)
    if hold := hub.dispatch_hold.get(name):
        _block_held_nodes(hold, out)
    if not out.get('blocked_reason') and out.get('stage_det_fail'):
        hosts = out.get('hosts') or []
        if hosts and not any(not r.get('reason') for r in hosts):
            first_k, first_v = next(iter(out['stage_det_fail'].items()))
            out['blocked_reason'] = f"stage failed [{first_v.get('err_kind')}]: {first_k} ({str(first_v.get('err') or '')[:400]})"
            out['ready'] = False
    if (task.state == 'pending' or task.items) and (reason := hub.breaker.explain(task.family)):
        out.update(blocked_reason=reason, ready=False)


def why(hub, name, unpin=False):
    """The answer of `x-sched why`: what a job waits for, and what speaks for or against each node. With `unpin`, also where it
    could start without its pins."""
    row = hub.view.get('tasks', {}).get(name)
    if row is None:
        return dict(task=name, error='unknown task (or archived)')
    task = hub.tasks.get(name)
    out = dict(task=name, state=row['state'])
    out.update(_pin_and_colab_notes(hub, name, row))
    out.update(_waiting_notes(hub, task, row))
    if task is not None:
        out.update(_job_notes(hub, task, row))
    if hub.snap is not None:
        out.update(_explain_nodes(hub, name, task))
        if unpin and (fits := _fits_without_pins(hub, name)) is not None:
            out['unpinned_fits'] = fits
    if task is not None:
        _add_blocks(hub, name, task, out)
    reserved = [k for k, v in solver.LAST_STARVE.items() if v == name]
    if reserved:
        out['reserved_slot'] = reserved[0] + ' (anti-starvation reservation: no new tasks stacked here until this task starts)'
    return out
