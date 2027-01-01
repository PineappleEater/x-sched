"""HTTP API server, health probe, and task inspection endpoints (`show` / `why`) extracted from `hub.py`."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from ..cluster import silent_nodes
from . import job_env, machine_policy, solver
from .agent import sign_reply
from .schema import to_doc

ALIVE = ('starting', 'running')


def make_handler(hub):
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        reply_key = None                                 # key of the authenticated caller; set per request

        def log_message(self, *a):
            pass

        def reply(self, code, obj, raw=None):
            # Names of files and arguments of commands may hold bytes that are not UTF-8. Without `backslashreplace`, one job with such a
            # name would keep its node from getting any command.
            data = raw if raw is not None else json.dumps(obj, ensure_ascii=False, default=str).encode('utf-8', 'backslashreplace')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json' if raw is None else 'text/x-python')
            self.send_header('Content-Length', str(len(data)))
            if self.reply_key:                           # proves to the caller that this is its own Hub
                self.send_header('X-XK-Reply-Sig', sign_reply(self.reply_key, self.headers.get('X-XK-Sig', ''), code, data))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.route('GET')

        def do_POST(self):
            self.route('POST')

        def route(self, method):
            n = int(self.headers.get('Content-Length') or 0)
            body = self.rfile.read(n) if n else b''
            who = hub.auth(method, self.path, body, self.headers)
            self.reply_key = hub.keys[who] if who else None
            # Loopback-only /v1/health verifying hub main-loop liveness
            # and exposing read-only per-host running attempt counts for watchdog safety checks.
            if method == 'GET' and self.path.split('?', 1)[0] == '/v1/health':
                peer_ip = (self.client_address[0] if self.client_address else '')
                if peer_ip in ('127.0.0.1', '::1'):
                    age = round(max(0.0, time.time() - float(getattr(hub, 'last_loop_ts', 0.0))), 2)
                    max_age = max(30.0, 5.0 * float(hub.cfg.get('round_s', 2.0)))
                    ok = age <= max_age
                    running_by_host = {}
                    for a in list(getattr(hub, 'attempts', {}).values()):
                        if getattr(a, 'state', None) in ALIVE:
                            h = getattr(a, 'host', '') or ''
                            running_by_host[h] = running_by_host.get(h, 0) + 1
                    return self.reply(200 if ok else 503, dict(
                        ok=ok, loop_age_s=age, max_age_s=max_age,
                        pid=os.getpid(), agent_sha=hub.agent_sha, hosts=len(hub.hosts),
                        running_total=sum(running_by_host.values()),
                        running_by_host=running_by_host,
                    ))
            if method == 'GET' and self.path.split('?', 1)[0].rstrip('/') == '/v1/drive/leases':
                peer_ip = (self.client_address[0] if self.client_address else '')
                if peer_ip in ('127.0.0.1', '::1'):
                    return self.reply(200, hub.call(hub.drive_lease_snapshot, time.time()))
            if not who:
                return self.reply(401, dict(error='authentication failed'))
            u = urlparse(self.path)
            parts, qs = [unquote(x) for x in u.path.strip('/').split('/')], parse_qs(u.query)
            try:
                data = json.loads(body) if body else {}
                now = time.time()
                if method == 'POST' and parts == ['v1', 'poll']:
                    host = data['host']
                    if who != host and who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} may not poll as {host}'))
                    ev = hub.wake.setdefault(host, threading.Event())
                    ev.clear()
                    cmds = hub.call(hub.op_poll, data, now)
                    wait = min(float(data.get('wait', 0)), 25.0)
                    if not cmds and wait > 0 and ev.wait(wait):
                        cmds = hub.pending_cmds(host)
                    return self.reply(200, dict(cmds=cmds, agent_sha=hub.agent_sha, policy_overrides=hub.agent_policy_overrides(host), now=time.time()))
                if parts[:2] == ['v1', 'items'] and len(parts) == 3 and method == 'GET':
                    return self.reply(200, hub.call(hub.op_lease, parts[2], qs.get('worker', [''])[0], now))
                if parts[:2] == ['v1', 'items'] and len(parts) == 4 and method == 'POST':
                    return self.reply(200, hub.call(hub.op_item, parts[2], int(parts[3]), data['worker'], data.get('rc'), now, data.get('elapsed')))
                if method == 'POST' and parts == ['v1', 'telemetry']:
                    host = data.get('host')
                    if who != host and who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} may not report telemetry as {host}'))
                    data['recv'] = now
                    hub.tele[host] = data
                    return self.reply(200, dict(ok=True))
                if method == 'GET' and parts == ['v1', 'attempts']:
                    since = float((qs.get('since') or ['0'])[0])
                    rows = [dict(id=a.id, task=a.task, host=a.host, slot=a.slot, state=a.state, started_ts=a.started_ts,
                                 dispatched_ts=a.dispatched_ts, finished_ts=a.finished_ts, rc=a.rc, reason=a.reason)
                            for a in list(hub.attempts.values()) if a.state in ALIVE or (a.finished_ts or 0) >= since]
                    return self.reply(200, dict(now=now, attempts=rows))
                if method == 'GET' and parts == ['v1', 'telemetry']:
                    return self.reply(200, dict(now=now, hosts=hub.tele))
                if method == 'GET' and parts == ['v1', 'agent']:
                    return self.reply(200, None, raw=hub.agent_code)
                if method == 'GET' and parts[:2] == ['v1', 'code'] and len(parts) == 3:
                    if not re.fullmatch(r'[0-9a-f]{64}', parts[2]) or not os.path.exists(hub.code_path(parts[2])):
                        return self.reply(404, dict(error='no such code snapshot'))
                    with open(hub.code_path(parts[2]), 'rb') as fh:
                        return self.reply(200, None, raw=fh.read())
                if method == 'POST' and parts == ['v1', 'code']:
                    if who not in hub.admins:
                        return self.reply(403, dict(error=f'{who} is not an admin principal'))
                    return self.reply(200, hub.put_code(data['sha'], data['data']))
                if method == 'GET' and parts == ['v1', 'snapshot']:
                    return self.reply(200, hub.view)
                if method == 'GET' and parts == ['v1', 'policy']:
                    return self.reply(200, hub.call(hub.get_policy))
                if method == 'GET' and parts[:2] == ['v1', 'why'] and len(parts) >= 3:
                    return self.reply(200, why(hub, '/'.join(parts[2:]), unpin=(qs.get('unpin') or [''])[0] == '1'))
                if method == 'GET' and parts == ['v1', 'eta']:
                    fe = hub.view.get('fam_eta') or {}
                    want = (qs.get('family') or [''])[0]
                    return self.reply(200, {k: v for k, v in fe.items() if not want or k.startswith(want)})
                if method == 'GET' and parts == ['v1', 'advice']:
                    return self.reply(200, hub.call(hub.advice))
                if method == 'GET' and parts == ['v1', 'metrics']:
                    return self.reply(200, hub.call(hub.metrics_snapshot, now))
                if method == 'GET' and parts == ['v1', 'drive', 'leases']:
                    return self.reply(200, hub.call(hub.drive_lease_snapshot, now))
                if method == 'POST' and parts == ['v1', 'drive', 'lease']:
                    if not data.get('host'):
                        data['host'] = who
                    return self.reply(200, hub.call(hub.op_drive_lease, data, now))
                if method == 'GET' and parts[:2] == ['v1', 'task'] and len(parts) >= 3:
                    if (name := '/'.join(parts[2:])) not in hub.tasks:
                        return self.reply(404, dict(error='no such task: ' + name))
                    return self.reply(200, hub.call(lambda: show(hub, name)))
                if who not in hub.admins:
                    return self.reply(403, dict(error=f'{who} is not an admin principal'))
                ops = {'submit': lambda: hub.op_submit(data['tasks'], now), 'cancel': lambda: hub.op_cancel(data['task'], now),
                       'retry': lambda: hub.op_retry(data['task'], now), 'update': lambda: hub.op_update(data['task'], data['fields']),
                       'family': lambda: hub.op_family(data.get('family', ''), data.get('action', 'list'), data.get('reason'), data.get('kind'),
                                                       expected=data.get('expected')),
                       'stage': lambda: hub.op_stage(data, now), 'policy': lambda: hub.op_policy(data),
                       'portable': lambda: hub.op_portable(data, now)}
                if method == 'POST' and len(parts) == 2 and parts[1] in ops:
                    return self.reply(200, hub.call(hub.as_actor, f"{who}:{data.get('actor') or '-'}", parts[1], ops[parts[1]]))
                return self.reply(404, dict(error='no such endpoint'))
            except (KeyError, ValueError, TypeError) as e:
                return self.reply(400, dict(error=f'{type(e).__name__}: {e}'))
    return H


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
    if hasattr(hub, 'output_locations'):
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


def why(hub, name, unpin=False):
    from . import runstats
    t = hub.view.get('tasks', {}).get(name)
    if t is None:
        return dict(task=name, error='unknown task (or archived)')
    out = dict(task=name, state=t['state'])
    cw = hub.colab_why.get(name)
    if cw is not None:
        out['colab_auto'] = 'eligible for auto-Colab (pool:drive is a candidate pool)' if not cw else 'auto-Colab disabled: ' + cw
    if t.get('pin_no_reason'):
        out['pin_warning'] = (f"missing pin_reason for pin {','.join(t['pins'])}. Add # pin_reason=<reason> if a hard pin is required, "
                              f"or drop --machines / pass --anywhere (tasks with registered needs tags auto-soften after 30 min)")
    if t.get('auto_unpinned'):
        out['auto_unpinned'] = f"pin {','.join(t['auto_unpinned'])} had no pin_reason and waited 30 min; auto-softened to soft preference"
    if t.get('pin_softened'):
        ps = t['pin_softened']
        out['pin_softened'] = f"hard pin {','.join(ps.get('orig') or [])} softened to soft preference ({ps.get('why', '')})"
    ht = hub.tasks.get(name)
    try:
        hv = hub.hv.why(ht) if ht is not None else None
    except RuntimeError:
        hv = None
    if hv or t.get('halving_elim'):
        out['halving'] = hv or dict(eliminated=t['halving_elim'])
    waiting = [p for p in t['after'] if hub.view['tasks'].get(p, {}).get('state') not in (None, 'done')
               and not hub.view['tasks'][p].get('halving_elim')]
    if waiting:
        out['waiting_for'] = {p: hub.view['tasks'][p]['state'] for p in waiting}
    if ht is not None and ht.hdr.get('sync_wait'):
        out['waiting_for_sync'] = {p: ((hub.tasks[p].hdr or {}).get('sync') or {}).get('state') for p in ht.hdr['sync_wait'] if p in hub.tasks}
    if ht is not None and ht.hdr.get('target_hosts'):
        out['target_hosts'] = list(ht.hdr['target_hosts'])
    if ht is not None and ht.hdr.get('pin_kept_why'):
        out['pin_kept_why'] = ht.hdr['pin_kept_why']
    if ht is not None and ht.artifacts_in:
        apools = {
            a: dict(sorted((hub.replicas.get(a) or {}).items()))
            for a in ht.artifacts_in
            if not str(a).startswith(('code:', 'env:', 'work:', 'work-static:'))
        }
        if apools:
            out['artifact_pools'] = apools
    if ht is not None:
        v_src = []
        if ht.hdr.get('gpu_oom_sibling_from'):
            sf = ht.hdr['gpu_oom_sibling_from']
            v_src.append(f"sibling OOM escalation {sf.get('old')}G->{sf.get('new')}G (from task {sf.get('task')})")
        if ht.hdr.get('gpu_oom'):
            last_o = ht.hdr['gpu_oom'][-1]
            v_src.append(f"GPU_OOM auto-escalation {last_o.get('old')}G->{last_o.get('new')}G (peak {last_o.get('peak')}G @ {last_o.get('slot')})")
        if t.get('calib') and t['calib'].get('vram') != t.get('gpu_gib'):
            k = int((ht.hdr or {}).get('packed') or 0)
            fk = f'{ht.family}:pack{k}' if k > 1 else ht.family
            v_src.append(f"family calibration {t.get('gpu_gib')}G->{t['calib'].get('vram')}G (calib_key={runstats.calib_key(fk)})")
        if v_src:
            out['vram_adjusted'] = '; '.join(v_src)
    if hub.snap is not None:
        out.update(solver.explain(hub.snap, name, time.time()))
        for r in out['hosts']:
            if r.get('slots'):
                r['slots'] = [_gpu_note(hub, n) for n in r['slots']]
                r['owned_helps'] = ht is not None and _owned_helps(hub, ht, r['host'])
            if str(r['reason']).startswith('host paused') and r['host'] in hub.hosts:
                r['reason'] = _paused(hub, r['host'], time.time(), float(hub.cfg.get('stale_s', 60)))
        out['hosts'] += [dict(host=h, pool=hub.pool_of.get(h), reason=offline_note(hub, h, time.time())) for h in hub.cfg.get('revive', {})
                         if h not in hub.hosts and (out.get('pools') is None or hub.pool_of.get(h) in out['pools'])]
        exc = (ht.hdr.get('excluded') or {}) if ht is not None else {}
        if exc:
            out['auto_excluded'] = {
                h: f"auto-excluded after startup failure: {r} (run xctl retry after fixing to restore pools {ht.hdr.get('pools0') or '(any)'})"
                for h, r in exc.items()
            }
            for r in out.get('hosts') or []:
                if r.get('host') in exc and str(r.get('reason', '')).startswith('pool '):
                    r['reason'] = f"auto-excluded after startup failure ({exc[r['host']]}); run xctl retry after fixing"
        tv = next((x for x in hub.snap.tasks if x.id == name), None)
        if unpin and tv is not None and (tv.pools is not None or tv.hosts is not None):
            s2 = dataclasses.replace(hub.snap, tasks=tuple(dataclasses.replace(x, pools=None, hosts=None) if x.id == name else x for x in hub.snap.tasks))
            ex = solver.explain(s2, name, time.time())
            out['unpinned_fits'] = [r['host'] for r in ex.get('hosts', [])
                                    if ((tv.pools is not None and r.get('pool') not in tv.pools) or (tv.hosts is not None and r.get('host') not in tv.hosts))
                                    and not r.get('reason')
                                    and r.get('stage_s') == 0 and any(n.endswith('fits now') for n in r.get('slots') or [])]
    if ht is not None:
        try:
            out.update(hub.portable_why(ht))
        except RuntimeError:
            pass
        if name in hub.port_wait:
            pw = hub.port_wait[name]
            out['portable_wait'] = pw
            out['blocked_reason'] = pw
            out['ready'] = False
            if hub.snap is not None and not out.get('hosts'):
                out['hosts'] = [
                    dict(host=hname, pool=h.pool,
                         reason=(pw if (not ht.pools or h.pool in ht.pools) else f'pool {h.pool} not in allowed {sorted(ht.pools)}'))
                    for hname, h in sorted(hub.snap.hosts.items())
                ]
        dh = (getattr(hub, 'dispatch_hold', None) or {}).get(name)
        if dh:
            out['dispatch_blocked'] = dict(dh)
            miss_s = ', '.join((dh.get('missing') or ())[:4])
            det_s = dh.get('detail') or ''
            msg = (f"deps not ready on {dh.get('pool')}: {miss_s}" + (f" ({det_s})" if det_s else '')) if miss_s else (det_s or 'dispatch blocked')
            out['blocked_reason'] = msg
            out['ready'] = False
            for r in out.get('hosts') or []:
                if r.get('host') == dh.get('host') or r.get('pool') == dh.get('pool'):
                    r['reason'] = msg
                    r.pop('slots', None)
        if not out.get('blocked_reason') and out.get('stage_det_fail'):
            hosts = out.get('hosts') or []
            if hosts and not any(not r.get('reason') for r in hosts):
                first_k, first_v = next(iter(out['stage_det_fail'].items()))
                out['blocked_reason'] = f"stage failed [{first_v.get('err_kind')}]: {first_k} ({str(first_v.get('err') or '')[:400]})"
                out['ready'] = False
        if (ht.state == 'pending' or ht.items) and (hold := hub.breaker.explain(ht.family)):
            out.update(blocked_reason=hold, ready=False)
    rs = [k for k, v in solver.LAST_STARVE.items() if v == name]
    if rs:
        out['reserved_slot'] = rs[0] + ' (anti-starvation reservation: no new tasks stacked here until this task starts)'
    return out


class _ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)     # HTTPServer also looks up the host name, which takes seconds with a slow DNS
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class _InheritedLockFD:
    """Keep an inherited flock'd fd open for hub's lifetime without altering its open mode."""
    def __init__(self, fd: int):
        self._fd = int(fd)

    def fileno(self) -> int:
        return self._fd

    def close(self):
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def _same_inode(fd: int, path_stat) -> bool:
    try:
        fst = os.fstat(fd)
        return fst.st_dev == path_stat.st_dev and fst.st_ino == path_stat.st_ino
    except OSError:
        return False


def acquire_hub_lock(lock_path: str, inherited_fd_env=None):
    """Acquire singleton flock on lock_path, safely adopting an already-locked fd inherited from hub.service.sh.

    Linux/macOS flock(2) is per open-file-description (OFD): when hub.service.sh acquires `flock -n 9`
    on hub.lock and launches hub.py, opening hub.lock a second time inside hub.py creates a new OFD
    and fails with BlockingIOError against its own inherited fd 9. Adopting the matching inherited fd
    (via XK_LOCK_FD or fallback scan of inherited fds 3..64 on BlockingIOError) preserves strict
    singleton exclusion across processes while letting hub.service.sh launch hub cleanly.
    """
    import fcntl
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    env_raw = os.environ.get('XK_LOCK_FD', '') if inherited_fd_env is None else str(inherited_fd_env)
    if str(env_raw).strip().isdigit():
        cand = int(str(env_raw).strip())
        if cand >= 3 and os.path.exists(lock_path):
            try:
                pst = os.stat(lock_path)
                if _same_inode(cand, pst):
                    fcntl.flock(cand, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return _InheritedLockFD(cand)
            except BlockingIOError:
                raise
            except OSError:
                pass

    lock_fh = open(lock_path, 'a+')
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_fh
    except BlockingIOError:
        lock_fh.close()
        # Backward compatibility: older hub.service.sh inherits flock'd fd 9 without setting XK_LOCK_FD.
        try:
            pst = os.stat(lock_path)
        except OSError:
            raise BlockingIOError('hub.lock busy')
        for cand in range(3, 65):
            if _same_inode(cand, pst):
                try:
                    fcntl.flock(cand, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return _InheritedLockFD(cand)
                except (BlockingIOError, OSError):
                    continue
        raise


def run_hub_main(argv, hub_cls):
    cfg_path = argv[1]
    with open(cfg_path) as fh:
        cfg = json.load(fh)
    lock_fh = None
    if not cfg.get('no_lock'):
        try:
            lock_path = cfg.get('lock_file') or os.path.join(os.path.dirname(os.path.abspath(cfg_path)), 'hub.lock')
            lock_fh = acquire_hub_lock(lock_path)
        except BlockingIOError:
            print(json.dumps(dict(event='hub_already_running', cfg=cfg_path)), flush=True)
            return
        except Exception:  # noqa: BLE001
            lock_fh = None
    hub = hub_cls(cfg, os.path.dirname(os.path.abspath(cfg_path)))
    hub._lock_fh = lock_fh
    listen = cfg.get('listen', '127.0.0.1:18800')
    for addr in [listen] if isinstance(listen, str) else listen:
        host, _, port = addr.rpartition(':')
        srv = _ReusableHTTPServer((host, int(port)), make_handler(hub))
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(json.dumps(dict(event='hub_listening', addr=f'{host}:{srv.server_address[1]}', agent_sha=hub.agent_sha)), flush=True)
        if cfg.get('port_file'):
            with open(cfg['port_file'] + '.tmp', 'w') as f:
                f.write(str(srv.server_address[1]))
            os.replace(cfg['port_file'] + '.tmp', cfg['port_file'])
            cfg.pop('port_file')
    hub.loop()
