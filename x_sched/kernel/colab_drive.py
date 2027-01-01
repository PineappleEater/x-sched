"""Large files for Colab go over Google Drive: uploaded once, named by their sha256, and checked again on the machine."""
from __future__ import annotations

import configparser
import json
import os
import re
import subprocess
from pathlib import Path

from ..cluster import cluster_json
from . import drive
from .colab_bundle import safe_rel, sha256
from .colab_sessions import STATE, now, read_json, write_json

DRIVE = cluster_json.drive_settings()
REMOTE = DRIVE['remote'] + ':'
CACHE = DRIVE['folder'] + '/xk-cache/sha256'        # <CACHE>/<sha256[:2]>/<sha256>
ENV_CACHE = DRIVE['folder'] + '/xk-envs'            # <ENV_CACHE>/<tag>/<tag>-<lock_sha[:16]>.tar.zst
ARCHIVES = ('.tar', '.tar.zst', '.tar.gz', '.tgz')


def rclone(args, timeout=600, conf=None):
    env = dict(drive.environment(DRIVE['proxy']), RCLONE_CONFIG=conf or DRIVE['rclone_conf'])
    p = subprocess.run([DRIVE['rclone']] + args + ['--retries', '2', '--low-level-retries', '3', '--timeout', '60s'],
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'rclone {args[0]} failed')      # Suppress rclone output to avoid leaking sensitive details
    return p.stdout


def drive_ls(path, recursive=True):
    out = rclone(['lsjson', '--hash', '--files-only'] + (['-R'] if recursive else []) + [REMOTE + path], timeout=300)
    return json.loads(out or '[]')


def catalog():
    return read_json(STATE / 'drive-catalog.json', {}) or {}


def prewarm_files(files, budget=None, log=print):
    """Upload [(rel_path, local_path)] -> Drive entries [{id, path, sha256, bytes}], deduplicating by sha256.
    Raises ValueError if upload size exceeds budget (avoid burning session CU on large uploads)."""
    cat, items, todo = catalog(), [], []
    for rel, p in files:
        sha, size = sha256(p), p.stat().st_size
        ent = cat.get(sha)
        if not ent:
            try:
                got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
            except RuntimeError:
                got = []                 # Directory does not exist yet
            if got and (got[0].get('Hashes') or {}).get('sha256') == sha:
                ent = cat[sha] = dict(id=got[0]['ID'], bytes=got[0]['Size'])
        if ent:
            items.append(dict(id=ent['id'], path=rel, sha256=sha, bytes=size))
        else:
            todo.append((rel, p, sha, size))
    need = sum(x[3] for x in todo)
    if budget is not None and need > budget:
        raise ValueError(f'{need / 2**20:.0f} MiB of inputs not prewarmed to Drive (> {budget / 2**20:.0f} MiB); run '
                         f'`python -m x_sched.kernel.colab prewarm <script>` first, or use # drive_inputs=')
    for rel, p, sha, size in todo:
        t0 = now()
        rclone(['copyto', str(p), f'{REMOTE}{CACHE}/{sha[:2]}/{sha}'], timeout=max(600, size // (256 * 1024)))
        got = [x for x in drive_ls(f'{CACHE}/{sha[:2]}', recursive=False) if x.get('Name') == sha]
        if not got or (got[0].get('Hashes') or {}).get('sha256') != sha:
            raise RuntimeError(f'Drive sha256 mismatch for {rel}')
        cat[sha] = dict(id=got[0]['ID'], bytes=size, first=rel, ts=now())
        write_json(STATE / 'drive-catalog.json', cat)
        items.append(dict(id=got[0]['ID'], path=rel, sha256=sha, bytes=size))
        log(f'[colab] prewarmed {rel} {size / 2**20:.1f} MiB -> Drive in {now() - t0:.0f}s')
    write_json(STATE / 'drive-catalog.json', cat)
    return items


def drive_inputs(text):
    """Parse `# drive_inputs=<path on Drive>:<path in the workspace>[,...]` and hub-supplied XK_DRIVE_INPUTS into Drive entries.
    The latter are the data in `# needs=`. As on other nodes each is a directory: an archive is unpacked there, and a single file goes into it."""
    labels = [x for x in (os.environ.get('XK_DRIVE_INPUTS') or '').split(',') if x.strip()]
    specs = list(labels)
    for m in re.finditer(r'^\s*#\s*drive_inputs=(\S+)', text, re.M):
        specs += m[1].split(',')
    items = []
    if specs:
        for spec in specs:
            src, _, dst = spec.partition(':')
            src, dst = src.strip().strip('/'), dst.strip().rstrip('/')
            if not safe_rel(src) or not safe_rel(dst):
                raise ValueError(f'invalid drive_inputs path: {spec}')
            stat = json.loads(rclone(['lsjson', '--stat', '--hash', REMOTE + src], timeout=120) or '{}')
            needed, archive = spec in labels and not stat.get('IsDir'), src.endswith(ARCHIVES)
            rows = drive_ls(src) if stat.get('IsDir') else [dict(stat, Path=src.split('/')[-1] if needed and not archive else '')]
            for r in rows:
                sha = (r.get('Hashes') or {}).get('sha256')
                rel = dst + ('/' + r['Path'] if r['Path'] else '')
                if not sha or not safe_rel(rel):
                    raise ValueError(f'Drive file missing sha256 or unsafe path: {src}/{r["Path"]}')
                items.append(dict(id=r['ID'], path=rel, sha256=sha, bytes=r['Size'], unpack='' if not (needed and archive) else 'zstd' if src.endswith('.zst') else 'tar'))
    return items


def access_token():
    """A token that opens Drive for the next 10 minutes or more, for the machine to download its inputs. It cannot get another one. Never log it."""
    def ask_drive(conf):
        try:
            rclone(['about', REMOTE], timeout=120, conf=conf)
        except RuntimeError:             # what counts is whether rclone has got a new token before
            pass
    try:
        found = drive.lasting_token(DRIVE['rclone_conf'], DRIVE['remote'], 1500, now(), ask_drive)
    except (OSError, KeyError, ValueError, configparser.Error) as e:             # `e` itself may quote the file
        raise RuntimeError(f"no token for {REMOTE} in {DRIVE['rclone_conf']} ({type(e).__name__}). `rclone config` creates it") from None
    if found.ends - now() < 600:
        raise RuntimeError(f'rclone did not get a new token for Drive. Try: rclone about {REMOTE}')
    return found.token['access_token']


class EnvSpecError(Exception):
    pass


def env_spec(tag):
    """Build manifest entry and bundle files for # env=<tag> from envs/<tag>/ + build_env.sh,
    attaching existing Drive cache metadata or target upload folder ID when available."""
    sd = Path(cluster_json.envs_dir(cluster_json.load_cluster_profile().get('hub_extra') or {}))
    if not re.fullmatch(r'[\w.+-]+', tag) or not all((sd / tag / f).is_file() for f in ('lock.txt', 'python_version', 'probe.py')) \
            or not (sd / 'build_env.sh').is_file():
        raise EnvSpecError(f'incomplete env spec in {sd / tag} (requires lock.txt, python_version, probe.py, and build_env.sh)')
    files = [('_xkenv/build_env.sh', sd / 'build_env.sh')] + [(f'_xkenv/{tag}/{p.name}', p) for p in sorted((sd / tag).iterdir()) if p.is_file()]
    lsha = sha256(sd / tag / 'lock.txt')
    name = f'{tag}-{lsha[:16]}.tar.zst'
    spec = dict(tag=tag, lock_sha=lsha, name=name, cache=None, folder=None)
    try:
        folder = f'{ENV_CACHE}/{tag}'
        got = [x for x in drive_ls(folder, recursive=False) if x.get('Name') == name and (x.get('Hashes') or {}).get('sha256')]
        if got:
            spec['cache'] = dict(id=got[0]['ID'], sha256=got[0]['Hashes']['sha256'], bytes=got[0]['Size'])
    except RuntimeError:
        try:
            rclone(['mkdir', f'{REMOTE}{ENV_CACHE}/{tag}'], timeout=120)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            pass
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if not spec['cache']:
        try:
            st = json.loads(rclone(['lsjson', '--stat', f'{REMOTE}{ENV_CACHE}/{tag}'], timeout=120) or '{}')
            spec['folder'] = st.get('ID') if st.get('IsDir') else None
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            pass
    return spec, files
