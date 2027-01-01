"""Small JSON files, fingerprints of files and directories, and links between directories."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import time


def fsha(path: str) -> str:
    """Return hex SHA-256 digest of a single file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _read_text(path) -> str:
    with open(os.path.expanduser(path), encoding='utf-8') as f:       # the settings of a node name files, too
        return f.read()


def dir_id(path: str) -> str:
    """Identify a directory, so that the same path on another machine is not taken for it."""
    st, machine = os.stat(path), ''
    try:
        with open('/etc/machine-id', encoding='ascii') as f:
            machine = f.read().strip()               # cloned machines and containers may share it
    except (OSError, ValueError):
        pass
    born = getattr(st, 'st_birthtime', '')           # macOS: the hostname there can change with the network
    return hashlib.sha256(f"{machine}:{born or socket.gethostname()}:{st.st_ino}".encode()).hexdigest()[:24]


def same_dir(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def link_dir(src: str, dst: str) -> bool:
    """Make `dst` a link to the directory `src`, unless something is there already. Return whether both are the same directory.

    The link ends in `/.`, which tells it from links that a user made (see `own_link`). It takes the place of earlier links that lead
    nowhere or to directories below `src`, because it leads there as well. Nothing else is removed, not even an empty directory."""
    if same_dir(src, dst):
        return True
    above = [os.path.dirname(dst)]
    while (up := os.path.dirname(above[-1])) != above[-1]:
        above.append(up)
    if os.path.join(os.path.realpath(dst), '').startswith(os.path.join(os.path.realpath(src), '')) or any(map(own_link, above)):
        return False                                     # a link there would lead in circles, or get into another project
    for pause in (0, 0.05):                              # once more, in case another process was doing the same
        time.sleep(pause)
        with contextlib.suppress(OSError):
            if own_link(dst) and not os.path.exists(dst):
                os.unlink(dst)
        with contextlib.suppress(OSError):
            if (links := links_in(dst)) and all(not os.path.exists(p) or same_dir(p, os.path.join(src, os.path.relpath(p, dst))) for p in links):
                for _, dirs, files, here in os.fwalk(dst, topdown=False):    # does not follow a link that another process puts there now
                    for name in dirs + files:
                        if name == '.DS_Store' or own_link(name, here):
                            os.unlink(name, dir_fd=here)
                        elif name in dirs:
                            os.rmdir(name, dir_fd=here)
                os.rmdir(dst)
        with contextlib.suppress(OSError):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.join(src, '.'), dst)      # fails if anything is there
        if same_dir(src, dst):
            return True
    return False


def own_link(path: str, dir_fd: int | None = None) -> str:
    """The directory that `path` leads to if `link_dir` made it, or ''."""
    try:
        target = os.readlink(path, dir_fd=dir_fd)
    except OSError:                                      # not a link
        return ''
    return target[:-2] if target.endswith('/.') else ''


def links_in(top: str) -> list[str]:
    """The links that `link_dir` made below the directory `top`, or [] if it holds anything else, apart from what the Finder leaves."""
    out: list[str] = []
    if os.path.islink(top) or not os.path.isdir(top) or not os.access(top, os.R_OK | os.X_OK):
        return out
    for p in (os.path.join(top, name) for name in os.listdir(top) if name != '.DS_Store'):
        if not (below := [p] if own_link(p) else links_in(p)):
            return []
        out += below
    return out


def tree_sha256(path: str) -> str:
    """File: content sha256; directory: sha256 of sorted (relpath, file sha256) manifest."""
    if os.path.isfile(path):
        return fsha(path)
    h = hashlib.sha256()
    for d, dirs, files in sorted(os.walk(path)):
        dirs.sort()
        for n in sorted(files):
            p = os.path.join(d, n)
            h.update(f'{os.path.relpath(p, path)}\0{fsha(p)}\n'.encode())
    return h.hexdigest()


def _read_json(path, default=None):
    try:
        return json.loads(_read_text(path))
    except (OSError, ValueError):
        return default


def _safe_log(obj):
    """Best-effort JSON stdout log; never crash the agent if agent.out hits EDQUOT/ENOSPC."""
    try:
        print(json.dumps(obj, ensure_ascii=False), flush=True)
    except OSError:
        pass


def _write_json(path, obj):
    tmp = path + '.tmp'
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.unlink(tmp)
        except OSError:
            pass
        raise
