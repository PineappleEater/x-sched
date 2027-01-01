"""Data and results that are kept outside of the nodes' own jobs: `xctl stage register`, `copy`, `unregister` and `pull-run`."""
import inspect
import json
import os
import shlex
import socket
import subprocess

from ..cluster import cluster_json
from ..kernel import agent, drive as google_drive, relay_runner
from ..perf_kit import pagecache_warm
from . import hub_api


def pools_of_nodes(snapshot):
    """{node: its pool}"""
    return {host: row['pool'] for host, row in ((snapshot or {}).get('hosts') or {}).items() if row.get('pool')}


def pool_of_path(path, remote=None):
    """The pool that has `path`: that of the node `remote` (its name or its SSH host), that of this computer, or Drive."""
    if not remote and path.startswith(cluster_json.drive_settings()['folder'] + '/') and not os.path.exists(path):
        return 'pool:drive'
    pools, ssh_of = pools_of_nodes(hub_api.get('/v1/snapshot')), cluster_json.ssh_aliases()          # None for a node on this computer
    me, server = socket.gethostname().lower(), lambda host: (host or '').split('@')[-1]
    if remote:
        nodes = [node for node in pools if node == remote or server(ssh_of.get(node)) == server(remote)]
    else:
        nodes = [node for node in pools if ssh_of.get(node, '') is None] or [node for node in pools if node.lower() in (me, me.split('.')[0])]
    found = {pools[node] for node in nodes} - {'pool:drive'}
    if len(found) != 1:
        raise SystemExit(f"Cannot tell in which pool {path} is. Add --pool with one of: {', '.join(sorted(set(pools.values())))}")
    return found.pop()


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
    if not os.path.exists(path):
        raise SystemExit(f'There is no {path} on this computer. Name the node that has it with --remote NODE, or add --pool pool:drive if it is on Google Drive')
    try:
        pagecache_warm.apply_idle_ionice_if_rotational(path)
    except Exception:  # noqa: BLE001
        pass
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) if os.path.isdir(path) else os.path.getsize(path)
    return dict(path=os.path.abspath(path), bytes=size, sha256=agent.tree_sha256(path))


def _measure_on(node, path):
    """The same on another node, or on an SSH host."""
    code = ('import hashlib, json, os, sys\n'
            + inspect.getsource(agent.fsha) + '\n' + inspect.getsource(agent.tree_sha256) +
            'p = os.path.expanduser(sys.argv[1])\n'
            'os.path.exists(p) or sys.exit("no such file or directory")\n'
            'size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)\n'
            'print(json.dumps(dict(sha=tree_sha256(p), size=size, path=os.path.abspath(p))))\n')
    runner = relay_runner.Runner()
    rc, out, err = runner.run(runner.argv(cluster_json.ssh_aliases().get(node, node), checksum_command(path)), input=code, timeout=3600)
    if rc:
        raise SystemExit(f'Cannot read {path} on {node}: {err.strip()[-400:]}')
    m = json.loads(out.strip().splitlines()[-1])
    return dict(path=m['path'], bytes=m['size'], sha256=m['sha'])


def register(a):
    pool = a.pool if a.pool not in (None, '', 'auto') else pool_of_path(a.path, a.remote)
    entry = dict(id=a.id, privacy_tier=a.privacy, kind=a.kind, pool=pool, whitelist=a.whitelist.split(',') if a.whitelist else None,
                 allow_unknown_pool=a.allow_unknown_pool)
    if pool == 'pool:drive':
        # Drive replicas are registered by path; size and sha256 are verified on download.
        if a.path.startswith(('/', '~')):
            drive = cluster_json.drive_settings()
            raise SystemExit(f"{a.path} is a path on this computer. One on Drive begins at the top of {drive['remote']}:, such as {drive['folder']}/data.tar.zst")
        entry.update(path=a.path.rstrip('/'), bytes=0, sha256='')
    else:
        entry.update(_measure_on(a.remote, a.path) if a.remote else _measure(a.path), force=a.force)
    return hub_api.post('/v1/stage', dict(register=entry))


def unregister(a):
    return hub_api.post('/v1/stage', dict(unregister=dict(id=a.id, pool=a.pool)))


def copy(a):
    """`a.to` has pools, nodes, or the word `all`: wherever a node is online and the data is not there yet. A Hub without a GPU does not get it then."""
    targets = [x.strip() for x in a.to.split(',') if x.strip()]
    dst_base = '/dev/shm' if a.to_shm else a.dst_base
    if any(not x.startswith('pool:') for x in targets):
        snap = hub_api.get('/v1/snapshot')
        pool_of = pools_of_nodes(snap)
        if targets == ['all']:
            gpus, hub = {slot['host'] for slot in snap['slots'].values() if slot['index'] is not None}, cluster_json.colab_relay_pool()
            online = {pool for node, pool in pool_of.items() if not snap['hosts'][node].get('stale') and (node in gpus or pool != hub)}
            targets = sorted(online - {*(snap['replicas'].get(a.id) or ()), a.from_pool, 'pool:drive'})
        else:
            targets = [x if x.startswith('pool:') else pool_of.get(x, 'pool:' + x) for x in targets]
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
    """Unpack the outputs of a job that are on Google Drive into a directory here."""
    archived = hub_api.get('/v1/task/' + a.task)['output_locations'].get('drive_archive') or {}
    arc = archived.get('path')
    if not arc:
        why = {'archiving': ' yet', 'archive_failed': f". The copy failed: {archived.get('err')}"}
        raise SystemExit(f'The outputs of {a.task} are not on Google Drive' + why.get(archived.get('state'), '. `relay.drive_auto_archive_runs` in cluster.json sends them there'))
    drive = cluster_json.drive_settings()
    dec = 'zstd -d -q -c |' if arc.endswith('.zst') else ('gzip -d -c |' if arc.endswith('.gz') else '')
    os.makedirs(a.out, exist_ok=True)
    cmd = (f"set -o pipefail; {shlex.quote(drive['rclone'])} --config {shlex.quote(a.rclone_conf or drive['rclone_conf'])} "
           f"cat {shlex.quote(drive['remote'] + ':' + arc)} | {dec} tar -xf - -C {shlex.quote(a.out)}")
    r = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, env=google_drive.environment(drive['proxy']))
    if r.returncode:
        raise SystemExit(f'failed to pull {arc}: {r.stderr[-300:]}')
    return dict(task=a.task, archive=arc, out=os.path.abspath(a.out), ok=True)
