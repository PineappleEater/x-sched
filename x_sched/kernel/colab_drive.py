"""Large files for Colab go over Google Drive: uploaded once, named by their sha256, and checked again on the machine."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

from .colab_bundle import safe_rel, sha256
from .colab_sessions import _COLAB_CFG, _MODULE_NAME, now, read_json, STATE, write_json, WS

ENV_CACHE = 'phd-data/xk-envs'          # Drive env cache path: <ENV_CACHE>/<tag>/<tag>-<lock_sha[:16]>.tar.zst
RCLONE = os.path.expanduser(os.environ.get('XK_RCLONE') or str(_COLAB_CFG['rclone']))
RCLONE_CONF = os.path.expanduser('~/.config/rclone/own-client.conf')
TOKEN_CONF = os.path.expanduser(os.environ.get('XK_RCLONE_CONF') or str(_COLAB_CFG['rclone_conf']))  # Short-lived access token config
CACHE = 'phd-data/xk-cache/sha256'


def rclone(args, timeout=600):
    env = dict(os.environ, RCLONE_CONFIG=RCLONE_CONF)
    p = subprocess.run([RCLONE] + args + ['--retries', '2', '--low-level-retries', '3', '--timeout', '60s'],
                       capture_output=True, text=True, timeout=timeout, env=env)
    if p.returncode:
        raise RuntimeError(f'rclone {args[0]} failed')      # Suppress rclone output to avoid leaking sensitive details
    return p.stdout


def drive_ls(path, recursive=True):
    out = rclone(['lsjson', '--hash', '--files-only'] + (['-R'] if recursive else []) + ['gdrive-own:' + path], timeout=300)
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
        rclone(['copyto', str(p), f'gdrive-own:{CACHE}/{sha[:2]}/{sha}'], timeout=max(600, size // (256 * 1024)))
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
    """Parse `# drive_inputs=phd-data/<line>/<path>:<dest_rel>[,...]` and hub-supplied XK_DRIVE_INPUTS into Drive entries."""
    labels = [x for x in (os.environ.get('XK_DRIVE_INPUTS') or '').split(',') if x.strip()]
    specs = list(labels)
    for m in re.finditer(r'^\s*#\s*drive_inputs=(\S+)', text, re.M):
        specs += m[1].split(',')
    items = []
    if specs:
        for spec in specs:
            src, _, dst = spec.partition(':')
            src, dst = src.strip().strip('/'), dst.strip().rstrip('/')
            if not src.startswith('phd-data/') or not safe_rel(src.replace('phd-data/', '', 1)) or not safe_rel(dst):
                raise ValueError(f'invalid drive_inputs path: {spec}')
            stat = json.loads(rclone(['lsjson', '--stat', '--hash', 'gdrive-own:' + src], timeout=120) or '{}')
            rows = drive_ls(src) if stat.get('IsDir') else [dict(stat, Path='')]
            for r in rows:
                sha = (r.get('Hashes') or {}).get('sha256')
                rel = dst + ('/' + r['Path'] if r['Path'] else '')
                if not sha or not safe_rel(rel):
                    raise ValueError(f'Drive file missing sha256 or unsafe path: {src}/{r["Path"]}')
                items.append(dict(id=r['ID'], path=rel, sha256=sha, bytes=r['Size'],
                                  # Labeled dataset archives are unpacked into $XP_DATA/<label> on the VM after sha256 check
                                  unpack=spec in labels and rel.endswith(('.tar', '.tar.zst'))))
    return items


def access_token():
    """Return a short-lived Drive access token (no refresh token), renewing locally if <25 min remains. Never log."""
    import configparser
    from datetime import datetime
    def read():
        c = configparser.ConfigParser(interpolation=None)
        c.read(TOKEN_CONF)
        tok = json.loads(c['gdrive']['token'])
        return tok['access_token'], datetime.fromisoformat(tok['expiry'].replace('Z', '+00:00')).timestamp()
    try:
        tok, exp = read()
    except (KeyError, OSError, ValueError):
        tok, exp = None, 0
    if exp - now() < 1500:
        mod = str(_COLAB_CFG.get('token_renew_module') or 'source_drive')
        if _MODULE_NAME.fullmatch(mod):
            subprocess.run([sys.executable, '-c', f'import {mod}; {mod}.renew([], local=True, log=False)'],
                           cwd=str(WS), capture_output=True, timeout=120)
        tok, exp = read()
    if exp - now() < 600:
        raise RuntimeError('Drive access token renewal failed')
    return tok


class EnvSpecError(Exception):
    pass


def env_spec(tag):
    """Build manifest entry and bundle files for # env=<tag> from tools/envs/<tag>/ + build_env.sh,
    attaching existing Drive cache metadata or target upload folder ID when available."""
    sd = WS / 'tools' / 'envs'
    if not re.fullmatch(r'[\w.+-]+', tag) or not all((sd / tag / f).is_file() for f in ('lock.txt', 'python_version', 'probe.py')) \
            or not (sd / 'build_env.sh').is_file():
        raise EnvSpecError(f'incomplete env spec in tools/envs/{tag}/ (requires lock.txt, python_version, probe.py, and build_env.sh)')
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
            rclone(['mkdir', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            pass
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if not spec['cache']:
        try:
            st = json.loads(rclone(['lsjson', '--stat', f'gdrive-own:{ENV_CACHE}/{tag}'], timeout=120) or '{}')
            spec['folder'] = st.get('ID') if st.get('IsDir') else None
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
            pass
    return spec, files
