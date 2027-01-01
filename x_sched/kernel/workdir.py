"""Where a job runs: what clients record at submission, and what the Hub checks and passes on to the agent.

`x-sched run` jobs name a directory (`workdir`): a node runs them there or not at all. `dir_needs` and `dir_files` tell it whether
its copy is the same project and the same version. Jobs with `--code`, and all jobs from `x-sched ctl submit`, bring their code
along. It goes to `place`, a directory below the workspace of the node; `code_dir` and `dir_id` let the machine they came from run
them in place.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import os
import re
import unicodedata

from . import job_env, script_paths
from .agent import links_in

# The Hub finds the files in these headers by their place in the workspace of a node, so a job that uses one has to have a place there.
WORKSPACE_HEADERS = ('code', 'needs_files', 'outputs', 'checkpoint_files')


def here() -> str:
    """The current directory as the shell shows it. Other nodes may have the same symlink but not its target."""
    cwd, shown = os.getcwd(), os.environ.get('PWD') or ''
    try:
        return shown if os.path.isabs(shown) and os.path.samefile(shown, cwd) else cwd
    except OSError:
        return cwd


def absolute(path: str = '') -> str:
    return os.path.normpath(os.path.join(here(), os.path.expanduser(path or '.')))


def tilde(path: str) -> str:
    """Shorten the home directory for display."""
    home = os.path.expanduser('~')
    return '~' + path[len(home):] if path == home or path.startswith(home + os.sep) else path


def _inside(path: str, root: str) -> str | None:
    """`path` relative to `root`, or None if it is elsewhere. Either may be written with a symlink."""
    for p, r in ((path, root), (os.path.realpath(path), os.path.realpath(root))) if root else ():
        rel = os.path.relpath(p, r)
        if rel != '..' and not rel.startswith('..' + os.sep):
            return rel
    return None


def _places(path: str, root: str) -> list[str]:
    """How another node may know `path`: the same path, the same place in the home directory, or the same place under `root`."""
    out, home = [path], os.path.expanduser('~')
    if (rel := _inside(path, home)) is not None:
        out.append(os.path.normpath(os.path.join('~', rel)))
    if (rel := _inside(path, root)) is not None:
        out.append(rel)
    if (real := os.path.realpath(path)) != path:
        out.append(real)
    return out


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _in_use(work: str, where: str, real: str) -> bool:
    """True if this machine has a directory at `where` in its workspace that is neither `real` nor put there by x-sched. It may be a new
    project that is still empty."""
    there = os.path.join(work, where)
    records = glob.glob(os.path.join(glob.escape(work), '.x-sched', 'code-*.json'))
    return os.path.isdir(there) and os.path.realpath(there) != real and not links_in(there) and not any(where in _read_json(r) for r in records)


def _agree(a: str, dir_a: str, b: str, dir_b: str) -> bool:
    """Whether two directories can have the places `a` and `b`. One may be below the other if the directories are, too."""
    if len(a) > len(b):
        a, dir_a, b, dir_b = b, dir_b, a, dir_a
    return not (b + '/').startswith(a + '/') or dir_b == dir_a + b[len(a):]


def place(path: str, work_root: str = '', record: str = '') -> str:
    """Where nodes keep their copy of the directory `path`, relative to their workspace: `~/proj/a` goes to `proj/a`.

    A directory inside `work_root`, the workspace of this machine, has the same place in every workspace. The result is safe to use
    in a shell command. Two directories of this machine do not share a place, or their jobs would overwrite each other's files. The
    second one goes to a place like `a-3f9a1c`, and so does one whose path has special characters. The file `record` keeps what was
    decided, because a project whose place changed would leave its results behind."""
    work, real, places = os.path.expanduser(work_root), os.path.realpath(path), _read_json(record) if record else {}
    others = {where: d for where, d in places.items() if d != real and os.path.isdir(d)}
    known = next((where for where, d in places.items() if d == real), '')
    if known and all(_agree(known, real, w, d) for w, d in others.items()):
        return known
    first, rel = next((i, r) for i, root in enumerate((work, os.path.expanduser('~'), os.sep)) if (r := _inside(path, root)) is not None)
    where = rel = '' if rel == '.' else unicodedata.normalize('NFC', rel)

    def free(name):
        return not (work and _in_use(work, name, real)) and all(_agree(name, real, w, d) for w, d in others.items())

    if where and not (re.fullmatch(r'(?!-)[\w.-]+(/(?!-)[\w.-]+)*', where) and free(where)):
        short = re.sub(r'[^\w.-]|^-', '_', os.path.basename(rel))[:64]
        names = [f"{short}-{hashlib.sha256(key.encode('utf-8', 'surrogateescape')).hexdigest()[:6]}" for key in (f'{first}/{rel}', real)]
        where = next(filter(free, names), names[-1])     # one path can lead to several directories, one after another
    if where and record:
        with contextlib.suppress(OSError):
            with open(tmp := f'{record}.{os.getpid()}', 'w', encoding='utf-8') as f:
                json.dump({**{w: d for w, d in _read_json(record).items() if d != real}, where: real}, f, ensure_ascii=False, indent=1)
            os.replace(tmp, record)
    return where


def placed(header: dict | None, paths) -> list[str]:
    """Paths relative to the directory of a job, as paths relative to the workspace of a node, without `./` and the like."""
    where = (header or {}).get('place') or ''
    return [os.path.normpath(os.path.join(where, str(p).strip().strip('"\''))) for p in paths]


def submission(directory: str = '', work_root: str = '', venv: str = '') -> dict:
    """Header fields that run a job in `directory` (default: the current one) with `venv` or the active environment.

    `work_root` is the workspace of the submitting machine; directories inside it map to the workspace of each node."""
    path = absolute(directory)
    fields = {'workdir': _places(path, os.path.expanduser(work_root))}
    if env := venv or os.environ.get('VIRTUAL_ENV') or os.environ.get('CONDA_PREFIX'):
        fields['venv'] = _places(os.path.normpath(os.path.join(path, os.path.expanduser(env))), path)
    return fields


def workspace_headers(header: dict) -> list[str]:
    """Names of the headers that tie a job to the workspace."""
    return [k for k in WORKSPACE_HEADERS if header.get(k) and header[k] != ['none']]


LOCATION = ('workdir', 'venv', 'code_dir', 'place', 'dir_id', 'dir_files', 'dir_needs')


def task_fields(h: dict) -> dict:
    """Check the location headers of a submission and return those to store with the task."""
    out = {}
    for key in ('workdir', 'venv'):
        places = [h[key]] if isinstance(h.get(key), str) else list(h.get(key) or [])
        places = [p for p in places if p != '']
        if not places:
            continue
        if not all(isinstance(p, str) and len(p) <= 4096 and p.isprintable() for p in places) or not places[0].startswith(('/', '~')):
            raise ValueError(f'{key} must be an absolute path or start with ~/: {places[0]!r}')
        out[key] = places[:8]
    if 'workdir' in out and (tied := workspace_headers(h)):
        raise ValueError(f"workdir cannot be combined with # {tied[0]}=, whose paths are relative to the workspace of a node")
    if bad := [str(o) for o in h.get('outputs') or () if str(o).strip() and script_paths.norm(o) is None]:     # the Hub could not look for it
        raise ValueError(f"# outputs= takes files or directories below the directory of the job, relative to it and without special characters: {bad[0]!r}")
    if h.get('env_vars'):
        out['env_vars'] = job_env.check(h['env_vars'])
    if h.get('code_dir'):
        out['code_dir'] = str(h['code_dir'])
    if h.get('place'):
        out['place'] = str(h['place'])
        if not re.fullmatch(r'[\w.-]+(/[\w.-]+)*', out['place']) or {'.', '..'} & set(out['place'].split('/')):
            raise ValueError(f"place must be a plain path relative to the workspace: {out['place']!r}")
    for key in ('keep_files', 'extras'):
        if h.get(key):
            out[key] = [str(p) for p in h[key]]
    if out and h.get('dir_id'):
        out['dir_id'] = str(h['dir_id'])
    if 'workdir' in out and h.get('dir_files'):
        files = {str(k): str(v) for k, v in dict(h['dir_files']).items()}
        needs = [str(x) for x in h.get('dir_needs') or []]
        if len(files) > 64 or any(len(k) > 1024 or os.path.isabs(k) or len(v) > 64 for k, v in files.items()) or set(needs) - set(files):
            raise ValueError('dir_files must be up to 64 paths relative to the directory with their checksums')
        out.update(dir_files=files, dir_needs=needs)
    return out


def run_fields(hdr: dict, in_workspace: bool = False) -> dict:
    """The part of the agent's `run` command that says where to run. `in_workspace`: the Hub looks up files of this job there."""
    out = {k: hdr[k] for k in ('workdir', 'venv', 'env_vars', 'code_dir', 'place', 'keep_files', 'extras', 'dir_id', 'dir_files', 'dir_needs') if hdr.get(k)}
    if in_workspace and 'code_dir' in out:
        out.update(in_workspace=True, outputs=[o for o in placed(None, hdr.get('outputs') or ()) if o != 'none'])
    return out
