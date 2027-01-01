"""Which files of a project are its code, and how they are packed for a job."""
import contextlib
import functools
import gzip
import hashlib
import io
import os
import re
import sys
import tarfile

from ..kernel.agent import DATA
from ..kernel.secret_names import BACKUP, is_secret, looks_secret, SOURCE_EXT
from . import hub_api


def _code_exclude():
    """`code_exclude` as it is in cluster.json now. A mistake in that file must not send what the user wants to keep here."""
    path = os.path.expanduser(os.environ.get('XK_CLUSTER_CONFIG') or os.path.join(hub_api._state_dir(), 'cluster.json'))
    if not os.path.isfile(path):
        return hub_api.client_file().get('code_exclude') or ()
    try:
        return hub_api._settings(path, os.stat(path).st_mtime_ns).get('code_exclude') or ()
    except (OSError, ValueError) as e:
        raise SystemExit(f'Nothing was sent, because {path} cannot be read and may name files to leave out: {e}') from None


# ---------------------------------------------------------------- Code shipping with jobs
CODE_MAX_FILE = 20 * 2**20          # Larger files are data and stay behind
CODE_MAX_TOTAL = 64 * 2**20
_CODE_CACHE = re.compile(r'(^|/)(\.git|\.hg|\.svn|\.x-sched|__pycache__|\.?venv|\.tox|\.(mypy|pytest|ruff)_cache|\.ipynb_checkpoints|node_modules)(/|$)|'
                         r'\.py[co]$|(^|/)\.DS_Store$')
LIKE_SECRET, LIKE_RESULT, WRITTEN, IGNORED, UNSURE = 'looks like a secret', 'probably a result', 'the code writes it', 'ignored by Git', 'Git cannot say if it is ignored'


def _not_code(rel):
    """Why a path is not packed with the code of a job: 'cache', 'excluded' (in cluster.json), 'secret', LIKE_SECRET, 'data', or '' if it is."""
    rel = BACKUP.sub('', rel)
    if _CODE_CACHE.search(rel):
        return 'cache'
    for rx in _code_exclude():
        try:
            if re.search(rx, rel, re.I):
                return 'excluded'
        except (re.error, TypeError) as e:
            raise SystemExit(f'code_exclude in cluster.json has {rx!r}, which is not a regular expression: {e}') from None
    return 'secret' if is_secret(rel) else LIKE_SECRET if looks_secret(rel) else 'data' if DATA.search(rel) else ''


def _norm_code_rel(rel: str) -> str | None:
    """Normalize a relative path inside a code snapshot; return None for empty, absolute, or '..' traversal paths."""
    raw = str(rel or '').replace('\\', '/').strip()
    while raw.startswith('./'):
        raw = raw[2:]
    raw = raw.strip('/')
    if not raw or os.path.isabs(raw) or (len(raw) >= 2 and raw[1] == ':'):
        return None
    norm = os.path.normpath(raw).replace('\\', '/')
    if norm in ('', '.', '..') or norm.startswith('../') or '/..' in norm or '..' in norm.split('/'):
        return None
    return norm


class GitFails(SystemExit):
    """There is a repository, but Git cannot read it. `why` is what Git says."""
    why = ''


def _repository(folder):
    """The top directory of the repository that `folder` is in, or ''."""
    while not os.path.lexists(os.path.join(folder, '.git')):
        folder, below = os.path.dirname(folder), folder
        if folder == below:
            return ''
    return folder


def _git(folder, *args, stdin=''):
    """What a Git command lists in `folder`, or None if that is not in a repository."""
    import subprocess
    try:
        r = subprocess.run(['git', '-C', folder, *args, '-z'], input=stdin.encode('utf-8', 'surrogateescape'), capture_output=True, timeout=60)
        if r.returncode == 0 or r.returncode == 1 and args[0] == 'check-ignore' and b'xcode-select' not in r.stderr:       # 1: nothing is ignored
            return [x for x in r.stdout.decode('utf-8', 'surrogateescape').split('\0') if x]
        why = r.stderr.decode('utf-8', 'replace').strip()
    except (OSError, subprocess.SubprocessError) as e:
        why = str(e)
    if not (top := _repository(os.path.realpath(folder))):
        return None
    why = (why.splitlines() or ['unknown error'])[0]
    err = GitFails(f'Git cannot say which files of {top} it ignores: {why}. Fix that, or name single files in --code.')
    err.why = why
    raise err


def _project_files(root):
    """Paths of all files of a project: those that Git does not ignore, or every file if it is not in a Git repository."""
    listed = _git(root, 'ls-files', '-co', '--exclude-standard')
    if not listed:                                                             # or a repository around it ignores the whole project
        return _files_below(root)
    out, envs = [], {rel[:-len('pyvenv.cfg')] for rel in listed if rel.endswith('/pyvenv.cfg')}
    for rel in listed:
        if any(rel.startswith(env) for env in envs):                           # a virtual environment that Git does not ignore
            continue
        path = os.path.join(root, rel)
        if os.path.isdir(path) and not os.path.islink(path):                   # a submodule or another repository
            out += [os.path.join(rel, f) for f in _project_files(path)]
        elif os.path.lexists(path):
            out.append(rel)
    return out


def _ignored_by_git(root, files):
    """{file: why it stays behind} of those `files` below `root` that Git ignores: the file, a link on the way to it, or what a link leads to.

    Repositories can be nested, and Git answers only for one of them. So each is asked about its files and about the next one inside it,
    from the inside out to that of the project. A repository that ignores the whole project, such as a home directory with only a few
    files in Git, has nothing to say about it."""
    project, repository, silent, questions, ignored, unsure = os.path.realpath(root), functools.lru_cache(None)(_repository), set(), {}, {}, {}

    def around(path):
        while top := repository(os.path.dirname(path)):
            yield top, os.path.relpath(path, top)
            path = top

    for top, rel in around(project) if files else ():
        with contextlib.suppress(GitFails):
            silent.update([top] if _git(top, 'check-ignore', '--stdin', stdin=rel) else ())
    for f in files:
        full, parts = os.path.join(root, f), f.split('/')
        links = [p for p in (os.path.join(root, *parts[:i]) for i in range(1, len(parts))) if os.path.islink(p)]
        for path in {os.path.realpath(full), *(os.path.join(os.path.realpath(os.path.dirname(p)), os.path.basename(p)) for p in (full, *links))}:
            for top, rel in around(path):
                if top not in silent:
                    questions.setdefault(top, {}).setdefault(rel, set()).add(f)
                if (project + os.sep).startswith(os.path.join(top, '')):
                    break
    for top, paths in questions.items():
        try:
            for rel in _git(top, 'check-ignore', '--stdin', stdin='\0'.join(paths)) or ():
                ignored.update(dict.fromkeys(paths[rel], IGNORED))
        except GitFails as e:
            unsure.update({f: f'{UNSURE}: {e.why}' for asked in paths.values() for f in asked})
    return {**unsure, **ignored}


def _files_below(top):
    out = []
    for d, ds, fs in os.walk(top):
        rel_d = '' if d == top else os.path.relpath(d, top)
        links = [x for x in ds if os.path.islink(os.path.join(d, x))]
        ds[:] = sorted(x for x in ds if x not in links and not _CODE_CACHE.search(os.path.join(rel_d, x) + '/')
                       and not os.path.exists(os.path.join(d, x, 'pyvenv.cfg')))
        out += [os.path.join(rel_d, f) for f in sorted(fs + links)]
    return out


def _below(rel, out):
    """Whether a path is the declared output `out` or below it. As in a shell, `*` stands for part of one name."""
    import fnmatch
    names, pattern = rel.split('/'), out.rstrip('/').split('/')
    return len(names) >= len(pattern) and all(map(fnmatch.fnmatchcase, names, pattern))


def pack_code(paths, root, left_out=None, chosen=(), inputs=(), skip=(), used=()):
    """Pack job code paths (relative to root) into a deterministic tar.gz (sorted, mtime=0, uid=0) -> (sha256, bytes).

    Directories are packed without caches, secrets, data, large files and what Git ignores. A data file is packed if `paths` names the
    file itself or is below a directory in `inputs`, one that only looks like a secret if it is in `chosen`. What is found below a path
    or pattern in `skip` is a result and not packed, except for source code in the directories `used`, such as `models/net.py`.
    `left_out` collects {path: why} of what stays behind."""
    root_abs, home, state = os.path.abspath(root), os.path.realpath(os.path.expanduser('~')), os.path.join(os.path.realpath(hub_api._state_dir()), '')
    top, real_dirs = os.path.realpath(root_abs), {}

    def reason(rel, named):
        full = os.path.join(root_abs, rel)
        folder, name = os.path.split(full)
        if folder not in real_dirs:
            real_dirs[folder] = os.path.realpath(folder)
        real = os.path.realpath(full) if os.path.islink(full) else os.path.join(real_dirs[folder], name)
        base = next(d for d in (top, home, '/private' if sys.platform == 'darwin' else home, '') if real.startswith(d + os.sep))
        annexed = f'{os.sep}.git{os.sep}annex{os.sep}' in real                                         # git-annex and DataLad keep all large files there
        whys = {_not_code(f) for f in {rel, rel if annexed else os.path.relpath(real, base or os.sep)}}       # a link is sent as the file it leads to
        why = 'secret' if (real + os.sep).startswith(state) else next((w for w in ('secret', 'excluded', 'cache', LIKE_SECRET, 'data') if w in whys), '')
        if why and not (why == 'data' and named or why == LIKE_SECRET and rel in chosen):
            return why
        if os.path.isdir(full):
            return 'a link to a directory'
        if not os.path.isfile(full):
            return 'a broken link' if os.path.islink(full) else 'not a file'
        if base != top and (os.stat(real).st_uid != os.getuid() or any(part.startswith('.') for part in os.path.relpath(real, home).split(os.sep) if part != '..')):
            return 'a link out of the project'
        if os.path.getsize(full) > CODE_MAX_FILE:
            return f'{os.path.getsize(full) / 2**20:.0f} MiB'
        with open(full, 'rb') as fh:
            return 'secret' if re.match(rb'\s*-----BEGIN [A-Z ]*PRIVATE KEY', fh.read(64)) else ''
    files, left = set(), {}
    for raw in paths:
        p = os.path.normpath(os.path.join(root_abs, str(raw).strip().replace('\\', '/').lstrip('/')))
        rel = os.path.relpath(p, root_abs)
        if rel == '..' or rel.startswith('../'):
            continue
        named = os.path.isfile(p) or raw in inputs
        for f in [rel] if os.path.isfile(p) else [os.path.normpath(os.path.join(rel, x)) for x in (_files_below if named else _project_files)(p)]:
            if not named and (made := next((out for out in skip if _below(f, out)), None)):
                source = f.lower().endswith(SOURCE_EXT)
                if not (source and any(_below(d, made) and f.startswith(d + '/') for d in used)):
                    if source or '*' in made and f.lower().endswith(_SETTINGS_EXT):      # maybe not a result
                        left[f] = 'below # outputs='
                    continue
            if why := reason(f, named):
                left[f] = why
            else:
                files.add(f)
    if left_out is not None:
        left_out.update({f: why for f, why in left.items() if f not in files and why not in ('cache', 'excluded')})
    if not files:
        return None, None
    sizes = {}
    for f in files:
        part = '/'.join(f.split('/')[:-1][:2]) or f
        sizes[part] = sizes.get(part, 0) + os.path.getsize(os.path.join(root_abs, f))

    def too_large(size):
        most = ', '.join(f'{k} ({v / 2**20:.0f} MiB)' for k, v in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0]))[:3])
        return SystemExit(f'code snapshot {size / 2**20:.0f} MiB exceeds the limit of {CODE_MAX_TOTAL / 2**20:.0f} MiB. Largest parts: {most}. '
                          'Name fewer paths in --code (# code=, # needs_files=), or leave data out with .gitignore when you send the whole project')
    if sum(sizes.values()) > 8 * CODE_MAX_TOTAL:                               # do not read a dataset only to refuse it
        raise too_large(sum(sizes.values()))
    buf = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w', dereference=True) as tf:       # a link is sent as the file it points to
            for f in sorted(files):
                with open(os.path.join(root_abs, f), 'rb') as fh:
                    ti = tf.gettarinfo(fileobj=fh, arcname=f)
                    ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, '', ''
                    ti.pax_headers = {}
                    tf.addfile(ti, fh)
    data = buf.getvalue()
    if len(data) > CODE_MAX_TOTAL:
        raise too_large(len(data))
    return hashlib.sha256(data).hexdigest(), data


_SETTINGS_EXT = ('.yaml', '.yml', '.toml', '.cfg', '.ini', '.conf', '.gin', '.json')
