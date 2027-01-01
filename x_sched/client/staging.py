"""Data and results that are kept outside of the nodes' own jobs: `xctl stage register`, `copy`, `unregister` and `pull-run`."""
import difflib
import inspect
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys

from ..cluster import cluster_json
from ..kernel import agent, relay_runner
from ..perf_kit import pagecache_warm
from . import hub_api


def resolve_pool(a, snap_fn=None):
    raw = (getattr(a, 'pool', None) or '').strip()
    if raw in ('', 'auto'):
        if (getattr(a, 'path', None) or '').startswith('phd-data/'):
            return 'pool:drive'
        if not getattr(a, 'remote', None):
            for cand in (os.environ.get('XK_AGENT_CFG'), os.path.expanduser('~/.xkernel/agent.json'), 'agent.json'):
                if cand and os.path.isfile(cand):
                    try:
                        with open(cand, encoding='utf-8') as fh:
                            pl = (json.load(fh) or {}).get('pool')
                        if pl:
                            raw = str(pl).strip()
                            break
                    except (OSError, ValueError):
                        pass
    try:
        snap = (snap_fn or hub_api.get)('/v1/snapshot')
    except Exception:  # noqa: BLE001
        snap = None
    slots = (snap or {}).get('slots') or {}
    host_pool = {str(h): str(v.get('pool')) for h, v in ((snap or {}).get('hosts') or {}).items() if v.get('pool')}
    host_pool.update({str(s.get('host')): str(s.get('pool')) for s in slots.values()
                      if s.get('host') and s.get('pool') and str(s.get('host')) not in host_pool})
    known = {p for p in host_pool.values() if p} | {'pool:drive'}
    for art in ((snap or {}).get('artifacts') or {}).values():
        known.update((art.get('replicas') or {}).keys())
    if raw in ('', 'auto'):
        target = (getattr(a, 'remote', None) or socket.gethostname()).split('@')[-1].lower()
        target_base = re.sub(r'-direct$', '', target)
        for h, pl in sorted(host_pool.items()):
            hl = h.lower()
            if target in (hl, re.sub(r'-native$', '', hl)) or target_base == hl or hl.startswith(target_base):
                raw = pl
                break
        if raw in ('', 'auto'):
            raise SystemExit(f"cannot infer data pool automatically; pass --pool explicitly (known pools: {sorted(known)})")
    elif raw in host_pool:
        raw = host_pool[raw]
    if host_pool and not getattr(a, 'allow_unknown_pool', False) and raw not in known:
        close = difflib.get_close_matches(raw, sorted(known), n=1, cutoff=0.5)
        hint = f" (did you mean {close[0]}?)" if close else ''
        print(f"note: '{raw}' is not in online hosts' local pools{hint}; forwarding to hub for validation.", file=sys.stderr)
    return raw


def checksum_command(path):
    """Run remote stage-register checksum at idle IO/CPU priority so ROTA=1 HDD scans never starve training."""
    q = shlex.quote(path)
    return (
        f'if command -v ionice >/dev/null 2>&1; then '
        f'ionice -c3 nice -n 19 python3 - {q}; '
        f'else nice -n 19 python3 - {q}; fi'
    )


def _measure(path):
    """The size and the checksum of a file or directory on this computer, read at idle IO priority if it is on a hard disk."""
    try:
        pagecache_warm.apply_idle_ionice_if_rotational(path)
    except Exception:  # noqa: BLE001
        pass
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) if os.path.isdir(path) else os.path.getsize(path)
    return dict(path=os.path.abspath(path), bytes=size, sha256=agent.tree_sha256(path))


def _measure_on(node, path):
    """The same on another node, over SSH."""
    code = ('import hashlib, json, os, sys\n'
            + inspect.getsource(agent.fsha) + '\n' + inspect.getsource(agent.tree_sha256) +
            'p = sys.argv[1]\n'
            'size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)\n'
            'print(json.dumps(dict(sha=tree_sha256(p), size=size, path=os.path.abspath(p))))\n')
    runner = relay_runner.Runner()
    rc, out, err = runner.run(runner.argv(node, checksum_command(path)), input=code, timeout=3600)
    if rc:
        raise SystemExit(f'remote checksum failed on {node}: {err[-400:]}')
    m = json.loads(out.strip().splitlines()[-1])
    return dict(path=m['path'], bytes=m['size'], sha256=m['sha'])


def register(a):
    pool = resolve_pool(a)
    entry = dict(id=a.id, privacy_tier=a.privacy, kind=a.kind, pool=pool, whitelist=a.whitelist.split(',') if a.whitelist else None,
                 allow_unknown_pool=a.allow_unknown_pool)
    if pool == 'pool:drive':
        # Drive replicas are registered by path; size and sha256 are verified on download.
        if not a.path.startswith('phd-data/'):
            raise SystemExit('pool:drive path must start with phd-data/...')
        entry.update(path=a.path.rstrip('/'), bytes=0, sha256='')
    else:
        entry.update(_measure_on(a.remote, a.path) if a.remote else _measure(a.path), force=a.force)
    return hub_api.post('/v1/stage', dict(register=entry))


def unregister(a):
    return hub_api.post('/v1/stage', dict(unregister=dict(id=a.id, pool=a.pool)))


def copy(a):
    raw_targets = [x.strip() for x in a.to.split(',') if x.strip()]
    dst_base = '/dev/shm' if a.to_shm else a.dst_base
    if raw_targets == ['all'] or any(not x.startswith('pool:') for x in raw_targets):
        snap = hub_api.get('/v1/snapshot')
        host_pool = {s.get('host'): s.get('pool') for s in (snap.get('slots') or {}).values() if s.get('host') and s.get('pool')}
        all_pools = sorted({s.get('pool') for s in (snap.get('slots') or {}).values()
                            if s.get('pool') and s.get('pool') != 'pool:colab' and s.get('state') != 'off'})
        have = set(((snap.get('artifacts') or {}).get(a.id) or {}).get('replicas') or ())
        if raw_targets == ['all']:
            targets = [p for p in all_pools if p not in have and p != a.from_pool]
        else:
            targets = [x if x.startswith('pool:') else host_pool.get(x, 'pool:' + x) for x in raw_targets]
    else:
        targets = raw_targets
    out = []
    for t_pool in targets:
        req = dict(artifact=a.id, to_pool=t_pool, from_pool=a.from_pool)
        if a.delta:
            req['delta'] = True
        if dst_base:
            req['dst_base'] = dst_base
        out.append(hub_api.post('/v1/stage', req))
    return out[0] if len(out) == 1 else dict(artifact=a.id, targets=targets, results=out)


def pull_run(a):
    """Unpack the archived outputs of a job from the rclone store into a local directory."""
    tdoc = hub_api.get('/v1/task/' + a.task)
    arc = ((((tdoc.get('status') or {}).get('drive_archive') or (tdoc.get('hdr') or {}).get('drive_archive')) or {}).get('path') or '').partition('@')[0]
    if not arc:
        snap = hub_api.get('/v1/snapshot')
        arc = (((snap.get('artifacts') or {}).get('work:' + a.task) or {}).get('replicas', {}).get('pool:drive') or '').partition('@')[0]
    if not arc:
        raise SystemExit(f'{a.task} has no archived replica in the remote store (hdr.drive_archive is empty)')
    cs = cluster_json.colab_settings()
    conf = a.rclone_conf or os.environ.get('XK_RCLONE_CONF') or next(
        (os.path.expanduser(p) for p in cs['rclone_conf_candidates'] if os.path.isfile(os.path.expanduser(p))),
        '',
    )
    rcl = os.environ.get('XK_RCLONE') or shutil.which('rclone') or os.path.expanduser(str(cs['rclone']))
    remote_name = str(cs.get('rclone_remote') or 'gdrive-own')
    cfg_arg = f'--config {shlex.quote(conf)} ' if conf else ''
    dec = 'zstd -d -q -c |' if arc.endswith('.zst') else ('gzip -d -c |' if arc.endswith('.gz') else '')
    os.makedirs(a.out, exist_ok=True)
    cmd = f'set -o pipefail; {shlex.quote(rcl)} {cfg_arg}cat {shlex.quote(remote_name + ":" + arc)} | {dec} tar -xf - -C {shlex.quote(a.out)}'
    r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f'failed to pull {arc}: {r.stderr[-300:]}')
    return dict(task=a.task, archive=arc, out=os.path.abspath(a.out), ok=True)
