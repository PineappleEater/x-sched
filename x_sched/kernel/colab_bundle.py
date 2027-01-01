"""What goes to a Colab machine and what comes back: code, inputs, the recipe of an environment, and results.

Files whose names look like credentials or private data stay here."""
from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import tarfile
import time
from pathlib import Path, PurePosixPath

from ..cluster import cluster_json
from .colab_sessions import WS, whole_policy
from .secret_names import is_secret, looks_secret

PART = 2 * 1024**2                      # Per-chunk CLI upload size (retried 3x per chunk for slow uplinks)
RESULT_MAX = 2 * 1024**3
DENIED_CRED_ONLY = re.compile(r'(^|/)(\.ssh|\.git|\.secrets)(/|$)|(^|/)\.env(\.|$)|id_ed25519|rclone[^/]*\.conf$', re.I)
_PATH_GUARD = cluster_json.script_path_guard()
DENIED = re.compile(r'(^|/)(private|keys|\.ssh|\.config|\.git' + ('|tests?' if _PATH_GUARD else '') + r')(/|$)|(^|/)\.env|credential|id_ed25519', re.I)


def _no_privacy_enabled():
    p = whole_policy()
    return bool(p.get('no_privacy_rules') or (p.get('colab') or {}).get('no_privacy_rules'))


def _hard_exclude_patterns():
    return tuple(str(x).strip().lower() for x in (whole_policy().get('privacy_hard_exclude') or ()) if str(x or '').strip())


def safe_rel(p, chosen=False):
    """Whether a path may go to a Colab VM or come back from it. `chosen`: its name alone does not keep it back, because the submission has
    already sorted out the secrets, as in the code of a job, or because it is a result."""
    q, private = PurePosixPath(p), not _no_privacy_enabled()
    if not p or q.is_absolute() or '..' in q.parts or '\\' in p or DENIED_CRED_ONLY.search(p) or not chosen and is_secret(p):
        return False
    if private and ((_PATH_GUARD or not chosen) and DENIED.search(p) or not chosen and looks_secret(p)):
        return False
    pl = str(p).lower()
    if any(pat in pl for pat in _hard_exclude_patterns()):
        return False
    return True


def say_left_out(names):
    if names:
        print(f"[colab] not sent, because the names look like credentials or private data: {', '.join(names[:5])}"
              + (f' and {len(names) - 5} more' if len(names) > 5 else ''))


def collect_inputs(work, needs):
    """Resolve needs_files (workspace-relative) -> [(rel_path, abs_path)]. Fail-closed on missing or denied paths."""
    files, left_out = [], []
    for n in needs:
        if not safe_rel(n):
            raise ValueError(f'{n} does not go to Colab, because its name looks like a credential or private data')
        p = Path(work) / n
        if p.is_symlink() and not p.resolve().exists() or not p.exists():
            raise FileNotFoundError(f'input missing: {n}')
        if p.is_dir():
            for q in sorted(p.rglob('*')):
                r = str(q.relative_to(work))
                if q.is_file() and '__pycache__' not in r:
                    if safe_rel(r):
                        files.append((r, q))
                    else:
                        left_out.append(r)
        else:
            files.append((n, p))
    say_left_out(left_out)
    return files


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(4 << 20), b''):
            h.update(b)
    return h.hexdigest()


def build_bundle(work, script, needs, outputs, env, tmp, max_bytes, files=None):
    files = collect_inputs(work, needs) if files is None else files
    total = sum(p.stat().st_size for _, p in files)
    if total > max_bytes:
        raise ValueError(f'inputs {total / 2**30:.2f} GiB > staging cap {max_bytes / 2**30:.2f} GiB')
    tar = Path(tmp) / 'in.tar'
    with tarfile.open(tar, 'w') as t:
        t.add(script, arcname='job.sh')
        for r, p in files:
            t.add(p.resolve(), arcname=r)
    man = dict(files=[dict(path='job.sh', sha256=sha256(script))] + [dict(path=r, sha256=sha256(p)) for r, p in files],
               outputs=list(outputs), env=env, tar_sha256=sha256(tar), result_max=RESULT_MAX,
               parts=max(1, -(-tar.stat().st_size // PART)))
    return tar, man


def code_snapshot(sha, dst):
    """Extract a hub code snapshot <sha>.tgz into dst and return [(rel_path, local_path)], or None if absent/invalid."""
    for c in (Path(os.path.expanduser('~/.xkernel/code')) / f'{sha}.tgz', WS / '_xk_colab' / 'code' / f'{sha}.tgz'):
        if not c.is_file() or sha256(c) != sha:
            continue
        out = []
        with tarfile.open(c) as tf:
            packed = [m for m in tf.getmembers() if m.isfile() and '__pycache__' not in m.name]
            ms = [m for m in packed if safe_rel(m.name, chosen=True)]
            tf.extractall(dst, members=ms, filter='data')
        say_left_out([m.name for m in packed if m not in ms])
        for m in ms:
            out.append((m.name, Path(dst) / m.name))
        return out
    return None


def _refresh_extracted_mtimes(extract_base, members, *, floor_ts):
    """Ensure every freshly returned Colab output file has mtime >= floor_ts.
    Ephemeral Colab jobs often copy fixtures via shutil.copy2 or tar -x, preserving
    old timestamps that would otherwise trip strict_after output verification (rc=6)."""
    base = Path(extract_base)
    touch_ts = max(time.time(), float(floor_ts))
    updated = 0
    for m in members:
        if not m.isfile():
            continue
        dst = base / m.name
        try:
            if dst.stat().st_mtime < floor_ts:
                os.utime(dst, (touch_ts, touch_ts))
                updated += 1
        except OSError:
            pass
    return updated


def returned_files(members, outputs, inputs, work):
    """What to unpack of a result archive, and which files to leave alone because the user has a credential or private file with that name."""
    members = [m for m in members if safe_rel(m.name, chosen=True)]
    if outputs:                # Match glob patterns on extraction to mirror VM-side packing
        return [m for m in members if (m.isfile() or m.isdir())
                and any(m.name == o or m.name.startswith(o.rstrip('/') + '/')
                        or (any(ch in o for ch in '*?[') and fnmatch.fnmatchcase(m.name, o)) for o in outputs)], []
    # Auto-collected outputs: never overwrite uploaded inputs, data/, or _xkenv/
    members = [m for m in members if m.isfile() and m.name not in inputs and not m.name.startswith(('data/', '_xkenv/'))]
    mine = [m.name for m in members if not safe_rel(m.name) and os.path.lexists(os.path.join(work, m.name))]
    return [m for m in members if m.name not in mine], mine
