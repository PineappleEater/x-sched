#!/usr/bin/env python3
"""x-sched CLI (xctl). Connection: XK_HUB (default http://127.0.0.1:18800), XK_ID (default admin),
XK_KEY_FILE (default ~/.xkernel/keys/admin.key). Actor identity: XP_ACTOR env var or --why.

  submit  --name N (--script F | --cmd C) [header options...] [--array N --item-proto stdin|env --fairness-group G --privacy restricted --pools a,b]
          --kind train-small|train-large|eval|llm-serve|cpu|api (or # kind= in script; optional in default profile, required under strict-lab)
          [--packed K --pack-rng per-run|init-only --ckpts N --workers N --concurrency N --perf-receipt FILE | --<rule>-exempt REASON]
          (gate rules in x_sched/gates/perf_gate.py KIND_RULES)
          [--halving group:metric:min|max:rungs:keep[:min_members[:timeout_x]]] (see x_sched/gates/halving.py)
  plan [validate|apply] FILE.json | status | list | show N | why N | receipt N | eta [FAMILY_PREFIX]
  cancel N | retry N [--cascade] | migrate N... --to POOLS [--replace] | set-priority N P | set-gpu N GIB | set-ram N GIB
  family list|hold|resume|colab-reset [FAMILY] | gpu-access HOST IDX STATE [--evict now --confirmed] | max-cards HOST N
  backlog add ... | backlog list | advice
  stage register ID PATH [--pool P] [--privacy restricted --whitelist a,b] | stage copy ID --to POOL [--from POOL] | stage unregister ID [--pool P] | stage pull-run TASK
  portable status | rollout PREFIX...|all|none | revert PREFIX | env-register TAG PATH --pool P | env-build TAG --pool P | sync NAME | adopt PREFIX...
          (portable jobs transfer checkpoints, artifacts, and envs via the hub; hard pins require a valid pin_reason
           under strict-lab (x_sched/gates/pin_policy.py); adopt registers done-job artifacts and copies them add-only back to home)"""
import argparse, base64, contextlib, functools, gzip, hashlib, io, json, os, re, sys, tarfile, time
import http.client

from . import workdir
from .agent import DATA, Client, dir_id, tree_sha256
from .machine_policy import access_text
from .secret_names import BACKUP, SOURCE_EXT, is_secret, looks_secret


def _state_dir():
    return os.path.expanduser(os.environ.get('XK_STATE_DIR', '~/.xkernel'))


@functools.lru_cache(maxsize=8)
def _settings(path, _mtime_ns):
    with open(path, encoding='utf-8') as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError('it is not a JSON object')
    return data


def client_file():
    """Settings that `x-sched up` saves for clients in ~/.xkernel/xctl.json."""
    path = os.path.join(_state_dir(), 'xctl.json')
    try:
        return _settings(path, os.stat(path).st_mtime_ns)
    except (OSError, ValueError):
        return {}


def _code_exclude():
    """`code_exclude` as it is in cluster.json now. A mistake in that file must not send what the user wants to keep here."""
    path = os.path.expanduser(os.environ.get('XK_CLUSTER_CONFIG') or os.path.join(_state_dir(), 'cluster.json'))
    if not os.path.isfile(path):
        return client_file().get('code_exclude') or ()
    try:
        return _settings(path, os.stat(path).st_mtime_ns).get('code_exclude') or ()
    except (OSError, ValueError) as e:
        raise SystemExit(f'Nothing was sent, because {path} cannot be read and may name files to leave out: {e}') from None


def resolve_client_config(env=os.environ):
    """Resolve (hub_url, principal_id, key_file) from env vars, ~/.xkernel/xctl.json, or cluster.json.
    Eliminates the need to `source ~/.xkernel/env.sh` in every new shell while keeping explicit env vars highest priority."""
    state_dir, d = _state_dir(), client_file()
    cfg_hub, cfg_id, cfg_key = (str(d.get(k) or '').strip() for k in ('hub', 'id', 'key_file'))
    if not cfg_hub or not cfg_key:
        cluster_json = os.environ.get('XK_CLUSTER_CONFIG') or os.path.join(state_dir, 'cluster.json')
        if cluster_json and os.path.isfile(os.path.expanduser(cluster_json)):
            try:
                with open(os.path.expanduser(cluster_json), encoding='utf-8') as fh:
                    cd = json.load(fh) or {}
                c_state = os.path.expanduser(str(cd.get('state_dir') or state_dir))
                listen = str((cd.get('hub') or {}).get('listen') or '127.0.0.1:18800').strip()
                host, _, port = listen.rpartition(':')
                if not cfg_hub and port.isdigit():
                    h = '127.0.0.1' if host in ('', '0.0.0.0', 'localhost', '127.0.0.1') else host
                    cfg_hub = f'http://{h}:{port}'
                if not cfg_key:
                    cfg_key = os.path.join(c_state, 'keys', 'admin.key')
            except (OSError, ValueError):
                pass
    hub_url = env.get('XK_HUB') or cfg_hub or 'http://127.0.0.1:18800'
    who = env.get('XK_ID') or cfg_id or 'admin'
    key_file = os.path.expanduser(env.get('XK_KEY_FILE') or cfg_key or os.path.join(state_dir, 'keys', 'admin.key'))
    return hub_url, who, key_file


class NotInitialized(SystemExit):
    """There is no key file yet. A SystemExit so that library callers see the same behaviour as before."""


class _HubClient(Client):
    key_file = ''

    def call(self, *args, **kwargs):
        try:
            return super().call(*args, **kwargs)
        except (OSError, http.client.HTTPException, ValueError) as e:
            e.hub_target = (self.hub, self.key_file)      # lets x_sched.user_errors name the Hub and key
            raise


def client():
    hub_url, who, key_file = resolve_client_config()
    if not os.path.isfile(key_file):
        raise NotInitialized(
            f"x-sched is not initialized yet (missing key file: {key_file}).\n"
            "Start a local cluster with:  x-sched up\n"
            "Or try the zero-setup demo:  x-sched demo"
        )
    with open(key_file, 'rb') as fh:
        key = fh.read().strip()
    hub = _HubClient(hub_url, who, key)
    hub.key_file = key_file
    return hub


def post(path, obj, actor=None):
    return client().call('POST', path, dict(obj, actor=actor or os.environ.get('XP_ACTOR')))


def get(path):
    return client().call('GET', path)


def _resolve_stage_pool(a, snap_fn=get):
    import difflib, socket
    raw = (getattr(a, 'pool', None) or '').strip()
    if raw in ('', 'auto'):
        if (getattr(a, 'path', None) or '').startswith('phd-data/'):
            return 'pool:drive'
        if not getattr(a, 'remote', None):
            for cand in (os.environ.get('XK_AGENT_CFG'), os.path.expanduser('~/.xkernel/agent.json'), 'agent.json'):
                if cand and os.path.isfile(cand):
                    try:
                        pl = (json.load(open(cand)) or {}).get('pool')
                        if pl:
                            raw = str(pl).strip()
                            break
                    except (OSError, ValueError):
                        pass
    snap = None
    try:
        snap = snap_fn('/v1/snapshot')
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
    root_abs, home, state = os.path.abspath(root), os.path.realpath(os.path.expanduser('~')), os.path.join(os.path.realpath(_state_dir()), '')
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


_OUTPUT_FLAG = re.compile(r'^-o$|^--?([a-z]+[-_])*(save|dump)s?([-_]|$)|'                         # `--save-config`, but not `--log-config`
                          r'^--?(?!.*(config|cfg|conf|settings|template|schema)$)([a-z]+[-_])*(out|output|log|result|metric|report|pred|prediction)s?([-_]|$)')
_SETTINGS_EXT = ('.yaml', '.yml', '.toml', '.cfg', '.ini', '.conf', '.gin', '.json')
_CODE_STATIC_EXT = ('.md', '.json', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.txt', '.csv')
_CODE_STATIC_SKIP_DIRS = frozenset({
    'outputs', 'output', 'runs', 'results', 'logs', '_scratch', 'scratch', 'wandb', 'mlruns', 'multirun',
    'cache', 'checkpoints', 'ckpt', 'tmp', 'data', '__pycache__', '.git',
})
_CODE_STATIC_MAX_BYTES = 1024 * 1024
_STDLIB_NAMES = getattr(sys, 'stdlib_module_names', frozenset({
    'abc', 'argparse', 'ast', 'asyncio', 'base64', 'bisect', 'builtins', 'collections',
    'concurrent', 'contextlib', 'copy', 'csv', 'ctypes', 'dataclasses', 'datetime',
    'decimal', 'difflib', 'enum', 'errno', 'fcntl', 'fnmatch', 'functools', 'gc',
    'glob', 'gzip', 'hashlib', 'heapq', 'http', 'importlib', 'inspect', 'io',
    'itertools', 'json', 'logging', 'math', 'mmap', 'multiprocessing', 'numbers',
    'operator', 'os', 'pathlib', 'pickle', 'platform', 'pprint', 'queue', 'random',
    're', 'resource', 'shlex', 'shutil', 'signal', 'socket', 'sqlite3', 'ssl', 'stat',
    'statistics', 'string', 'struct', 'subprocess', 'sys', 'tarfile', 'tempfile',
    'textwrap', 'threading', 'time', 'traceback', 'types', 'typing', 'unicodedata',
    'unittest', 'urllib', 'uuid', 'warnings', 'weakref', 'xml', 'zipfile', 'zlib',
}))


def _ast_eval_path(node, env, cur_file_abs):
    """Statically evaluate common Python path expressions (Path(__file__).resolve().parents[k] / 'sub', os.path.join/dirname, list concat)."""
    import ast
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = []
        for el in node.elts:
            v = _ast_eval_path(el, env, cur_file_abs)
            if isinstance(v, str):
                items.append(v)
            elif isinstance(v, list):
                items.extend(x for x in v if isinstance(x, str))
        return items
    if isinstance(node, ast.BinOp):
        lv = _ast_eval_path(node.left, env, cur_file_abs)
        rv = _ast_eval_path(node.right, env, cur_file_abs)
        if isinstance(node.op, ast.Div):
            if isinstance(lv, str) and isinstance(rv, str) and lv and rv:
                return os.path.normpath(os.path.join(lv, rv))
            return None
        if isinstance(node.op, ast.Add):
            if isinstance(lv, list) or isinstance(rv, list):
                out = []
                if isinstance(lv, list):
                    out.extend(x for x in lv if isinstance(x, str))
                if isinstance(rv, list):
                    out.extend(x for x in rv if isinstance(x, str))
                return out
            if isinstance(lv, str) and isinstance(rv, str):
                return lv + rv
        return None
    if isinstance(node, ast.Attribute):
        bv = _ast_eval_path(node.value, env, cur_file_abs)
        if isinstance(bv, str):
            if node.attr == 'parent':
                return os.path.dirname(bv)
            if node.attr == 'parents':
                return ('__parents__', bv)
        return None
    if isinstance(node, ast.Subscript):
        bv = _ast_eval_path(node.value, env, cur_file_abs)
        if isinstance(bv, tuple) and len(bv) == 2 and bv[0] == '__parents__':
            sl = node.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, int) and 0 <= sl.value <= 16:
                cur = bv[1]
                for _ in range(sl.value + 1):
                    cur = os.path.dirname(cur)
                return cur
        return None
    if isinstance(node, ast.Call):
        fn = node.func
        fname = ''
        if isinstance(fn, ast.Name):
            fname = fn.id
        elif isinstance(fn, ast.Attribute):
            fname = fn.attr
            if fname == 'resolve' and not node.args:
                bv = _ast_eval_path(fn.value, env, cur_file_abs)
                return os.path.abspath(bv) if isinstance(bv, str) else None
            if fname in ('dirname', 'abspath', 'realpath', 'normpath') and len(node.args) == 1:
                av = _ast_eval_path(node.args[0], env, cur_file_abs)
                if not isinstance(av, str):
                    return None
                if fname == 'dirname':
                    return os.path.dirname(av)
                if fname == 'abspath':
                    return os.path.abspath(av)
                if fname == 'realpath':
                    return os.path.realpath(av)
                return os.path.normpath(av)
            if fname == 'join' and node.args:
                vals = [_ast_eval_path(a, env, cur_file_abs) for a in node.args]
                if vals and all(isinstance(x, str) and x for x in vals):
                    return os.path.normpath(os.path.join(*vals))
                return None
        if fname in ('Path', 'PosixPath', 'PurePath', 'PurePosixPath', 'str') and len(node.args) == 1:
            av = _ast_eval_path(node.args[0], env, cur_file_abs)
            if isinstance(av, str) and av:
                return os.path.normpath(av) if fname != 'str' else av
        if fname == 'dirname' and len(node.args) == 1:
            av = _ast_eval_path(node.args[0], env, cur_file_abs)
            return os.path.dirname(av) if isinstance(av, str) else None
        if fname == 'join' and node.args:
            vals = [_ast_eval_path(a, env, cur_file_abs) for a in node.args]
            if vals and all(isinstance(x, str) and x for x in vals):
                return os.path.normpath(os.path.join(*vals))
    return None


def _is_sys_path_call(node):
    import ast
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr not in ('insert', 'append', 'extend'):
        return None
    v = node.func.value
    if isinstance(v, ast.Attribute) and v.attr == 'path' and isinstance(v.value, ast.Name) and v.value.id == 'sys':
        return node.func.attr
    return None


def _in_root_rel(path_abs, root_abs):
    try:
        ap = os.path.abspath(path_abs)
        if ap == root_abs:
            return ''
        if not ap.startswith(root_abs + os.sep):
            return None
        return _norm_code_rel(os.path.relpath(ap, root_abs))
    except ValueError:
        return None


def _file_args(node, env, file_abs):
    """(paths that an expression probably reads, paths that it probably writes).

    Reads: `open('a.json')`, `Path('a.txt').read_text()`, `read_csv('a.csv')`, 'conf/a.yaml', or the default in
    `add_argument('--config', default='a.json')`. Writes: `open('a.txt', 'w')`, `to_csv('a.csv')`, `torch.save(x, 'a.json')`."""
    import ast
    if isinstance(node, ast.Constant):                       # not JSON, which may be a result
        return [node.value] if isinstance(node.value, str) and node.value.lower().endswith(_SETTINGS_EXT[:-1]) else [], []
    if not isinstance(node, ast.Call):
        return [], []
    fn = node.func
    name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, 'id', '')
    keys, owner = {k.arg: k.value for k in node.keywords}, [fn.value] if isinstance(fn, ast.Attribute) else []
    texts = [a.value for a in (*node.args, keys.get('mode')) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    reads, writes = [], []
    if name in ('add_argument', 'option'):
        reads = [] if any(_OUTPUT_FLAG.search(t.lower()) for t in texts) else [keys.get('default')]
    elif name in ('write_text', 'write_bytes'):
        writes = owner
    elif name == 'save' and getattr(owner[:1] and owner[0], 'id', '') == 'wandb':                 # uploads a file
        reads = node.args[:1]
    elif re.match(r'(to_|write_|save|dump|imwrite|imsave)', name) or name == 'open' and any(re.fullmatch(r'[wax][bt+]*|r[bt]*\+[bt]*', t) for t in texts):
        writes = [*node.args, *keys.values(), *owner]
    elif re.match(r'(safe_|full_)?(open|load|read|parse|from)', name):
        reads = [*node.args[:1], *owner]
    return tuple([p for p in (_ast_eval_path(x, env, file_abs) for x in found) if isinstance(p, str)] for found in (reads, writes))


def _inspect_py_ast(file_abs, root_abs, start=''):
    """Parse a .py file for sys.path sibling directories, import statements, the files that it writes (`written`) and `extra_files`, the
    small text files and settings that it reads: {path: why it is not sent, or ''}. Relative paths begin at `start`, where the job does,
    by default the root."""
    import collections
    import ast
    try:
        with open(file_abs, encoding='utf-8', errors='replace') as fh:
            tree = ast.parse(fh.read(), filename=file_abs)
    except (OSError, SyntaxError, ValueError):
        return dict(sys_dirs=[], broken_sys_dirs=[], extra_files={}, written=set(), imports=[])

    env = {'__file__': file_abs}
    sys_raw = []

    def _collect_stmts(stmts):
        for st in stmts:
            if isinstance(st, ast.Assign):
                val = _ast_eval_path(st.value, env, file_abs)
                if val is not None:
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Name):
                            env[tgt.id] = val
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                val = _ast_eval_path(st.value, env, file_abs)
                if val is not None:
                    env[st.target.id] = val
            elif isinstance(st, ast.Expr):
                op = _is_sys_path_call(st.value)
                if op:
                    arg = st.value.args[1] if (op == 'insert' and len(st.value.args) >= 2) else (st.value.args[0] if st.value.args else None)
                    val = _ast_eval_path(arg, env, file_abs)
                    if isinstance(val, str):
                        sys_raw.append(val)
                    elif isinstance(val, list):
                        sys_raw.extend(x for x in val if isinstance(x, str))
            elif isinstance(st, ast.For) and isinstance(st.target, ast.Name):
                loop_var = st.target.id
                uses_sys = False
                for sub in ast.walk(st):
                    op = _is_sys_path_call(sub)
                    if op:
                        arg = sub.args[1] if (op == 'insert' and len(sub.args) >= 2) else (sub.args[0] if sub.args else None)
                        if isinstance(arg, ast.Name) and arg.id == loop_var:
                            uses_sys = True
                            break
                        if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.func.id == 'str' and len(arg.args) == 1 and isinstance(arg.args[0], ast.Name) and arg.args[0].id == loop_var:
                            uses_sys = True
                            break
                if uses_sys:
                    val = _ast_eval_path(st.iter, env, file_abs)
                    if isinstance(val, list):
                        sys_raw.extend(x for x in val if isinstance(x, str))
            elif isinstance(st, ast.If):
                _collect_stmts(st.body)
                _collect_stmts(st.orelse)

    _collect_stmts(tree.body)

    sys_dirs, broken_sys_dirs = [], []
    for sp in sys_raw:
        if sp and not os.path.isabs(sp) and os.path.isdir(os.path.join(root_abs, sp)):
            sp = os.path.join(root_abs, sp)                  # relative to the directory the job starts in
        if not sp or not os.path.isabs(sp):
            continue
        rel = _in_root_rel(sp, root_abs)
        if rel is None:
            continue
        ap = os.path.abspath(sp)
        if os.path.isdir(ap):
            if ap not in sys_dirs:
                sys_dirs.append(ap)
        elif rel and not _not_code(rel):
            if rel not in broken_sys_dirs:
                broken_sys_dirs.append(rel)

    extra_files, written, imports = {}, set(), []

    def reads(path, results=_CODE_STATIC_SKIP_DIRS - {'data'}, data=('data',)):
        full = os.path.join(start or root_abs, path)
        rel = _in_root_rel(full, root_abs) if path.lower().endswith(_CODE_STATIC_EXT + _SETTINGS_EXT) and os.path.isfile(full) else None
        if rel:
            dirs = set(rel.lower().split('/')[:-1])
            why = _not_code(rel) or (LIKE_RESULT if dirs & set(results) else
                                     'data' if dirs & set(data) or os.path.getsize(full) > _CODE_STATIC_MAX_BYTES else '')
            extra_files[rel] = why and extra_files.get(rel, why)

    def scan(body, env):
        """Go through statements in their order. A function knows the paths in variables of its module, but not those of other functions."""
        todo, functions = collections.deque(body), []
        while todo:
            node = todo.popleft()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node)
                todo.extendleft(reversed(node.decorator_list))
                continue
            todo.extendleft(reversed(list(ast.iter_child_nodes(node))))
            if isinstance(node, ast.Import):
                imports.extend((0, al.name, ()) for al in node.names if al.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append((int(node.level or 0), node.module or '', tuple(al.name for al in node.names if al.name and al.name != '*')))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                val = _ast_eval_path(node.value, env, file_abs)
                for tgt in node.targets if isinstance(node, ast.Assign) else [node.target]:
                    if isinstance(tgt, ast.Name):
                        env[tgt.id] = val
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div) or isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'join':
                val = _ast_eval_path(node, env, file_abs)
                if isinstance(val, str) and (os.path.isabs(val) or val.lower().endswith(_SETTINGS_EXT[:-1])):          # else it may be a result
                    reads(val)
            else:
                read, wrote = _file_args(node, env, file_abs)
                written.update(_in_root_rel(os.path.join(start or root_abs, path), root_abs) for path in wrote)
                for path in read:
                    reads(path)
            for key in node.keywords if isinstance(node, ast.Call) else ():      # Hydra: a directory next to the file that names it
                if key.arg == 'config_path' and isinstance(key.value, ast.Constant) and isinstance(key.value.value, str):
                    conf = os.path.normpath(os.path.join(os.path.dirname(file_abs), key.value.value))
                    rel = _in_root_rel(conf, root_abs)
                    for f in _files_below(conf) if rel else _project_files(conf) if rel == '' else ():
                        if f.lower().endswith(('.yaml', '.yml')) and not any(part.startswith('.') for part in f.split('/')):
                            reads(os.path.join(conf, f), **(dict(results=()) if rel else {}), data=())       # conf/data/ is a config group
        for fn in functions:
            scan(fn.body, dict(env))

    scan(tree.body, dict(env))
    return dict(sys_dirs=sys_dirs, broken_sys_dirs=broken_sys_dirs, extra_files=extra_files, written=written, imports=imports)


def _resolve_mod_in_dirs(mod_name, names, search_dirs, root_abs):
    """Resolve a module import against search_dirs; return the paths relative to the root."""
    parts = [p for p in str(mod_name or '').split('.') if p]
    if not parts and not names:
        return []
    found = []
    cands = []
    if parts:
        cands.append(parts)
        for nm in names or ():
            cands.append(parts + [nm])
    else:
        for nm in names or ():
            cands.append([nm])

    for sd in search_dirs:
        hit_here = False
        for cp in cands:
            py_p = os.path.join(sd, *cp[:-1], cp[-1] + '.py')
            pkg_p = os.path.join(sd, *cp, '__init__.py')
            for target in (py_p, pkg_p):
                if os.path.isfile(target):
                    rel = _in_root_rel(target, root_abs)
                    if not rel or _not_code(rel):
                        continue
                    if rel not in found:
                        found.append(rel)
                    # Also include parent __init__.py files for package modules.
                    cur_d = os.path.dirname(target)
                    while cur_d.startswith(sd) and len(cur_d) >= len(sd):
                        init_f = os.path.join(cur_d, '__init__.py')
                        if os.path.isfile(init_f):
                            irel = _in_root_rel(init_f, root_abs)
                            if irel and not _not_code(irel) and irel not in found:
                                found.append(irel)
                        if cur_d == sd:
                            break
                        cur_d = os.path.dirname(cur_d)
                    hit_here = True
        if hit_here and found:
            break
    return found


def _index_local_modules(seed_rels, root_abs, max_files=2000):
    """Index .py module names -> relative paths in the entry project subtree to detect unresolved local imports without flagging third-party packages."""
    scan_roots = set()
    for rel in seed_rels:
        parts = rel.split('/')
        if len(parts) >= 2 and parts[0] in ('topics', 'projects', 'experiments'):
            scan_roots.add(os.path.join(root_abs, parts[0], parts[1]))
        elif len(parts) >= 2:
            scan_roots.add(os.path.join(root_abs, parts[0]))
        else:
            scan_roots.add(root_abs)
    mod_map = {}
    scanned = 0
    for sr in sorted(scan_roots):
        if not os.path.isdir(sr):
            continue
        for d, ds, fs in os.walk(sr):
            rel_d = _in_root_rel(d, root_abs) or ''
            ds[:] = sorted(
                x for x in ds
                if x.lower() not in _CODE_STATIC_SKIP_DIRS
                and not _CODE_CACHE.search((rel_d + '/' + x + '/').lstrip('/'))
            )
            for f in sorted(fs):
                if not f.endswith('.py'):
                    continue
                scanned += 1
                if scanned > max_files:
                    return mod_map
                rf = _in_root_rel(os.path.join(d, f), root_abs)
                if not rf or _not_code(rf):
                    continue
                if f == '__init__.py':
                    mname = os.path.basename(d)
                else:
                    mname = f[:-3]
                if mname and mname not in mod_map:
                    mod_map[mname] = rf
    return mod_map


def _path_covered_by(rel, declared_code):
    r = _norm_code_rel(rel)
    if not r:
        return True
    for raw in declared_code or ():
        if os.path.normpath(str(raw)) == '.':
            return True
        c = _norm_code_rel(raw)
        if not c:
            continue
        if r == c or r.startswith(c + '/'):
            return True
    return False


_RUNS_FILES = re.compile(r'(python[\d.]*|(ba|z|da|k)?sh|source|\.|torchrun|accelerate|deepspeed|srun|mpirun|mpiexec|uv|poetry|conda|mamba|'
                         r'env|time|timeout|nohup|nice|exec|\S+\.(py|sh))')


def _named_files(script, root_abs, cwd=''):
    """The files that a shell script names, relative to the root: `scripts`, `settings` and `data`, and the directories that it adds to
    PYTHONPATH as `imports`. `outside`: scripts and settings that are not below the root, `absent`: scripts that do not exist, both as
    the script names them.

    `cwd` is where the script starts, by default at the root."""
    cwd = cwd or root_abs
    text = '\n'.join(line for line in (script or '').splitlines() if not line.lstrip().startswith('#'))
    text = re.sub(r'\$\{?(?:XP_WORK|PWD)\}?/', '', re.sub(r'>+\s*\S+', ' ', text))              # what it writes is not code
    bases = [cwd] + [os.path.join(cwd, d) for d in re.findall(r'(?:^|[;&|({\n]|\b(?:then|do|else)\s)[^\S\n]*cd\s+["\']?([^\s"\';&|)]+)', text)]
    imports = [os.path.normpath(os.path.join(cwd, d)) for v in re.findall(r'PYTHONPATH=["\']?([^\s"\']+)', text) for d in v.split(':') if d]
    imports = [d for d in imports if os.path.isdir(d) and _in_root_rel(d, root_abs) is not None]
    found, words, before = dict(scripts=[], settings=[], data=[], results=[], outside=[], absent=[]), [], ''
    for word in re.findall(r'[^\s\'"`=;:|&<>(){}\[\],$]+', text):
        words.append((before, word))
        before = word
    words += [(before, a or b) for before, a, b in re.findall(r'(\S{0,64})[\s=](?:"([^"\n]+)"|\'([^\'\n]+)\')', text)]      # with spaces, for example
    for before, word in words:
        *dirs, low = word.lower().split('/')
        kind = 'scripts' if low.endswith(('.py', '.sh')) else 'settings' if low.endswith(_SETTINGS_EXT) else 'data'
        if kind != 'scripts' and _OUTPUT_FLAG.search(before.lower()):
            if kind == 'data':
                continue
            kind = 'results'
        if low.endswith('.json') and _CODE_STATIC_SKIP_DIRS.intersection(dirs):
            kind = 'data'
        for base in bases:
            path = os.path.join(base, word)
            if os.path.isfile(path):
                rel = _in_root_rel(path, root_abs)
                if rel:
                    found[kind].append(rel)
                elif rel is None and kind in ('scripts', 'settings') and not os.path.isabs(word):
                    found['outside'].append(word)
                break
    runs, brought = [], set(re.findall(r'>\s*["\']?([\w./+-]+)', script or ''))
    for part in re.split(r'[;&|\n(){}]+', re.sub(r'(?m)(^|\s)#.*$', '', text)):
        words = re.sub(r'^(\s*(then|do|else|if|while|until|!|\w+=\S*)(?=\s))*', '', part).split()
        files = [w for w in words if re.fullmatch(r'[\w.+-][\w./+-]*\.(py|sh)', w)]
        if files and _RUNS_FILES.fullmatch(os.path.basename(words[0])):
            runs += [w for w in files if w not in brought]
        brought.update(files)                                # curl, cp or git may bring one that is not here
    if all(map(os.path.isdir, bases)):                       # else the script goes to a directory that is not here or not known
        found['absent'] = [w for w in runs if not any(os.path.lexists(os.path.join(base, w)) for base in bases)]
    for mod in re.findall(r'\s-m\s+([A-Za-z_][\w.]*)', text):
        found['scripts'] += _resolve_mod_in_dirs(mod, ('__main__',), bases + imports, root_abs)
    return {**{kind: list(dict.fromkeys(files)) for kind, files in found.items()}, 'imports': imports}


def _trace_code(script, root_abs, declared_code=None, siblings=True, max_files=256, cwd='', cache=None):
    """Follow a job script to the local code it uses: scripts, settings files, imported modules and small files that they open.

    `siblings` adds the other modules next to each script and what they use, in case one is imported in a way that this cannot see. They are
    also in `maybe`. `refused`: {path: why} of files that the code reads and that are not sent. `cache`: a dict that calls for the same
    directory share, to read each file once."""
    out, queue, seen_py, seed_rels, shells, beside, cache = set(), [], set(), [], set(), [], {} if cache is None else cache

    def ignored(files):
        if (key := ('ignored', *sorted(files))) not in cache:
            cache[key] = _ignored_by_git(root_abs, key[1:])
        return cache[key]

    def enqueue(rel):
        nr = _norm_code_rel(rel)
        if not nr or _not_code(nr) or not os.path.isfile(os.path.join(root_abs, nr)):
            return
        out.add(nr)
        if nr.endswith('.py') and nr not in seen_py and len(seen_py) < max_files:
            seen_py.add(nr)
            queue.append(nr)

    named = _named_files(script, root_abs, cwd)
    todo, sys_dirs = list(named['scripts']), named['imports']
    out.update(named['settings'])
    while todo:
        nr = todo.pop(0)
        seed_rels.append(nr)
        enqueue(nr)
        if nr.endswith('.sh') and nr not in shells:                          # a shell script may start others
            shells.add(nr)
            try:
                with open(os.path.join(root_abs, nr), encoding='utf-8', errors='replace') as fh:
                    more = _named_files(fh.read(), root_abs, cwd)
            except OSError:
                continue
            todo += [x for x in more['scripts'] if x not in seed_rels]
            out.update(more['settings'])
            sys_dirs += [x for x in more['imports'] if x not in sys_dirs]
        if siblings:
            d = os.path.dirname(nr)
            beside += [os.path.join(d, f) for f in sorted(os.listdir(os.path.join(root_abs, d))) if f.endswith('.py')]

    for raw in declared_code or ():
        nr = _norm_code_rel(raw)
        if not nr or _not_code(nr):
            continue
        fp = os.path.join(root_abs, nr)
        for f in [nr] if os.path.isfile(fp) else [nr + '/' + x for x in sorted(os.listdir(fp))] if os.path.isdir(fp) else []:
            if f.endswith('.py'):
                seed_rels.append(f)
                enqueue(f)

    unresolved_raw, broken_sys, read, sure, written, kept = [], [], {}, set(), set(), {}
    qi, used = 0, None                                                       # what the command certainly uses, once that is known
    while qi < len(queue) or used is None:
        if qi == len(queue):
            used = set(out)
            kept = ignored({f for f in beside if f not in out})
            for f in beside:
                enqueue(f if f not in kept else '')
            continue
        cur_rel = queue[qi]
        qi += 1
        cur_abs = os.path.join(root_abs, cur_rel)
        cur_dir = os.path.dirname(cur_abs)
        info = cache[cur_abs] = cache.get(cur_abs) or _inspect_py_ast(cur_abs, root_abs, cwd)
        for bd in info['broken_sys_dirs']:
            broken_sys.append((cur_rel, bd))
        for ef, why in info['extra_files'].items():
            read[ef] = why and read.get(ef, why)
        if used is None:
            sure.update(info['extra_files'])
            written |= info['written']
        sys_dirs += [d for d in info['sys_dirs'] if d not in sys_dirs]        # sys.path is shared by all modules of the process
        search_dirs = list(dict.fromkeys([cur_dir, *sys_dirs, root_abs]))
        for level, mod, names in info['imports']:
            if level > 0:
                base = cur_dir
                for _ in range(level - 1):
                    base = os.path.dirname(base)
                if _in_root_rel(base, root_abs) is None:
                    unresolved_raw.append((cur_rel, '.' * level + mod, 'relative'))
                    continue
                rels = _resolve_mod_in_dirs(mod, names, [base], root_abs)
                if rels:
                    for r in rels:
                        enqueue(r)
                elif used is None:
                    unresolved_raw.append((cur_rel, '.' * level + (mod or (names[0] if names else '')), 'relative'))
            else:
                top = (mod or '').split('.')[0]
                if not top or top in _STDLIB_NAMES:
                    continue
                rels = _resolve_mod_in_dirs(mod, names, search_dirs, root_abs)
                if rels:
                    for r in rels:
                        enqueue(r)
                elif used is None:
                    unresolved_raw.append((cur_rel, mod, 'abs'))
    read.update({f: WRITTEN for f in written & read.keys() if not read[f]})
    read.update(ignored({f for f, why in read.items() if not why}))
    out.update(f for f, why in read.items() if not why)
    kept.update((f, read[f]) for f in sure)
    return dict(named, paths=sorted(out), maybe=out - used - sure, refused={f: why for f, why in sorted(kept.items()) if f not in out}, seeds=seed_rels,
                unresolved=unresolved_raw, broken_sys=broken_sys)


def analyze_code_imports(script, root, declared_code=None, max_files=256, cache=None):
    """Recursively analyze imports, sys.path sibling directories, and small static config files via AST;
    returns dict(paths=[...], scripts=[...], settings=[...], unresolved=[dict(src, module, candidate, hint), ...])."""
    root_abs = os.path.abspath(root or os.getcwd())
    seen = _trace_code(script, root_abs, declared_code, max_files=max_files, cache=cache)
    out, seed_rels, unresolved_raw, broken_sys = (seen[k] for k in ('paths', 'seeds', 'unresolved', 'broken_sys'))
    warnings = []
    seen_warn = set()
    # 1) Static sys.path entries in the job script pointing at a nonexistent workspace directory
    for src_rel, bd in broken_sys:
        key = ('broken_sys', bd)
        if key not in seen_warn:
            seen_warn.add(key)
            warnings.append(dict(
                src=src_rel, module=bd, candidate=bd,
                hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} adds nonexistent workspace directory {bd} to sys.path; verify the path or add # code=",
            ))

    # 2) Unresolved relative imports, or unresolved absolute imports matching a local workspace module (ignore third-party packages)
    local_mod_index = None
    for src_rel, mod_name, kind in unresolved_raw:
        if kind == 'relative':
            key = ('rel', src_rel, mod_name)
            if key not in seen_warn:
                seen_warn.add(key)
                warnings.append(dict(
                    src=src_rel, module=mod_name, candidate='',
                    hint=f"LINT_CODE_IMPORT_UNRESOLVED: relative import '{mod_name}' in {src_rel} could not be resolved in workspace and may fail with IMPORT_ERR on remote nodes; verify or add # code=",
                ))
            continue
        if local_mod_index is None:
            local_mod_index = _index_local_modules(seed_rels or list(out), root_abs)
        top = mod_name.split('.')[0]
        cand = local_mod_index.get(top)
        if cand and cand not in out and not (declared_code and _path_covered_by(cand, declared_code)):
            key = ('local_cand', top, cand)
            if key not in seen_warn:
                seen_warn.add(key)
                gone = mod_name != top and cand.endswith('/__init__.py')         # the package is here but not this part of it
                warnings.append(dict(
                    src=src_rel, module=mod_name, candidate=cand,
                    hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} imports '{mod_name}', " + (
                        f'which is not in {os.path.dirname(cand)}/. A node may still have an old copy from an earlier job' if gone else
                        f'which was not packed via static sys.path (found {cand} in workspace); add # code={cand}'),
                ))

    return dict(paths=out, scripts=seen['scripts'], settings=seen['settings'], unresolved=warnings)


def _holds_home(path):
    """True for the home directory and those above it: too much to treat as one project."""
    return path == os.sep or _in_root_rel(os.path.expanduser('~'), path) is not None


def dir_files(script, root, limit=64):
    """What lets a node check its own copy of a project: {path: short sha256} of the code and settings that a job uses, and
    `dir_needs`, the scripts that it cannot run without. A command may name `../train.py`, if that is not above the home directory."""
    top = cwd = os.path.abspath(root)
    for _ in range(max((up.count('..') for up in re.findall(r'(?:\.\./)+', script or '')), default=0)):
        if _holds_home(os.path.dirname(top)):
            break
        top = os.path.dirname(top)
    seen = _trace_code(script, top, siblings=False, cwd=cwd)
    out, needs = {}, []
    for rel in list(dict.fromkeys(seen['scripts'] + seen['settings'] + seen['paths']))[:limit]:
        path = os.path.join(top, rel)
        try:
            with open(path, 'rb') as fh:
                out[os.path.relpath(path, cwd)] = hashlib.sha256(fh.read()).hexdigest()[:16]
        except OSError:
            continue
        needs += [os.path.relpath(path, cwd)] if rel in seen['scripts'] else []
    return dict(dir_files=out, dir_needs=needs) if out else {}


def auto_code(script, root):
    """Infer code paths via recursive AST analysis when neither # code= nor # needs_files= is declared."""
    return analyze_code_imports(script, root)['paths']


def check_code_imports(specs, root=None):
    """Check job specs for local imports that cannot be found; return structured warnings."""
    from .schema import header
    root_abs = os.path.abspath(root or os.environ.get('XK_CODE_ROOT') or os.getcwd())
    warns, cache = [], {}
    for sp in specs:
        name = sp.get('name') or '?'
        script = sp.get('script') or ''
        h = header(script)
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        decl = h.get('code') or h.get('needs_files') or None
        if isinstance(decl, str):
            decl = [x.strip() for x in decl.split(',') if x.strip()]
        res = analyze_code_imports(script, root_abs, declared_code=decl, cache=cache)
        for u in res['unresolved']:
            warns.append(dict(u, job=name, hint=f"{name}: {u['hint']}"))
    return warns


def _uses_perf_kit(script, paths, root):
    """Return True if the job script or any packed .py file references perf_kit, so tools/perf_kit is bundled automatically."""
    if 'perf_kit' in (script or ''):
        return True
    checked = 0
    for rel in paths or ():
        p = os.path.join(root, str(rel).strip().strip('/'))
        if os.path.isfile(p) and p.endswith('.py'):
            try:
                if 'perf_kit' in open(p, encoding='utf-8', errors='ignore').read(65536):
                    return True
            except OSError:
                pass
            checked += 1
            if checked >= 64:
                break
        elif os.path.isdir(p):
            for d, ds, fs in os.walk(p):
                ds[:] = [x for x in ds if not _CODE_CACHE.search(os.path.relpath(os.path.join(d, x), root) + '/')]
                for f in fs:
                    if not f.endswith('.py'):
                        continue
                    try:
                        if 'perf_kit' in open(os.path.join(d, f), encoding='utf-8', errors='ignore').read(65536):
                            return True
                    except OSError:
                        pass
                    checked += 1
                    if checked >= 64:
                        return False
    return False


def run_location(h, directory='', script='', send=False):
    """Header fields that run a job in an existing directory, by default the current one, with the active environment.

    With `send`, only the environment: the job brings its code along (see `ship_code`) and runs in the workspace of a node."""
    fields = workdir.submission(directory or h.get('workdir') or '', client_file().get('work') or '', h.get('venv') or '')
    if send:
        fields.pop('workdir')
    elif os.path.isdir(here := fields['workdir'][0]):
        fields.update(dir_id=dir_id(here), **dir_files(script, here))
    workdir.task_fields({**h, **fields})             # ValueError if the Hub would reject the combination
    return fields


def sweep_input(fields, path):
    """`dir_files` and `dir_needs` of a job that also reads the settings file `path`. `fields`: from `run_location`."""
    root = (fields.get('workdir') or [''])[0]
    rel = _in_root_rel(os.path.join(root, path), root) if root else None
    if not rel or not os.path.isfile(os.path.join(root, rel)):
        return {}
    with open(os.path.join(root, rel), 'rb') as fh:
        files = {rel: hashlib.sha256(fh.read()).hexdigest()[:16], **(fields.get('dir_files') or {})}
    return dict(dir_files=dict(list(files.items())[:64]), dir_needs=[rel, *(fields.get('dir_needs') or [])])


def _ignored_but_named(root, script, files, cache):
    """What Git ignores in a project although the command or its code names it, such as `data/`. Other nodes do not have it."""
    if 'ignored' not in cache:
        cache['ignored'] = []
        with contextlib.suppress(GitFails):
            cache['ignored'] = [f for f in _git(root, 'ls-files', '-oi', '--exclude-standard', '--directory') or () if not f.endswith('.pyc')]
    if not cache['ignored']:
        return []
    if (key := ('text', *files)) not in cache:
        code, other = '', ''
        for f in files:
            with open(os.path.join(root, f), encoding='utf-8', errors='replace') as fh:
                code, other = (code + fh.read(), other) if f.endswith('.py') else (code, other + '\n' + fh.read())
        cache[key] = code, other, set(re.findall(r'[\w.-]+', code + '\n' + other))
    code, other, words = cache[key]
    other, words = script + other, words.union(re.findall(r'[\w.-]+', script))

    def names(f):
        last = os.path.basename(f.rstrip('/'))
        if last not in words and re.fullmatch(r'[\w.-]+', last):               # searching all the code for each of a thousand object files would take long
            return False
        path = r'(?<![\w./-])(?:\./|\$\w+/|\$?\{\w+\}/)?' + re.escape(f.rstrip('/'))
        return re.search(path + r'(?=[/\'"])', code) or re.search(path + r'(?=[/\'"\s]|$)', other)               # in Python, `data` alone is a variable
    return [f for f in cache['ignored'] if names(f)]


def _top_ignored(root, files):
    """The paths that Git ignores and that hold those of the `files` that it ignores: `data` for `data/raw/x.csv`, or the file itself."""
    way = {f: ['/'.join(f.split('/')[:i + 1]) for i in range(f.count('/') + 1)] for f in files}
    ignored = _ignored_by_git(root, {p for ps in way.values() for p in ps})
    return {next(p for p in ps if p in ignored) for f, ps in way.items() if f in ignored}


def _extras(root, names, cache):
    """What Git ignores in a project, also of the `names` that go along. `--code .` does not send it, so nodes keep what they have of it when a
    job does not bring it."""
    if 'listed' not in cache:
        cache['listed'] = cache['left'] = frozenset()
        with contextlib.suppress(GitFails):
            cache['listed'] = frozenset(_git(root, 'ls-files', '-co', '--exclude-standard') or ())
        if cache['listed']:                                                    # else `--code .` sends everything, see `_project_files`
            there = sorted((f for f in cache['ignored'] if not _CODE_CACHE.search(f)), key=lambda f: (not f.endswith('/'), f.count('/')))
            cache['left'] = _top_ignored(root, [f.rstrip('/') for f in there[:100]])        # every job carries this list
    return sorted(cache['left'] | _top_ignored(root, names - cache['listed'])) if cache['listed'] else []


def _is_small(path):
    """Whether an input exists here and can travel with the code of a job. The Hub moves larger ones between nodes."""
    size, files = 0, [path] if os.path.isfile(path) else [os.path.join(path, f) for f in _files_below(path)]
    for f in files:
        size += os.path.getsize(f) if os.path.isfile(f) else 0
        if size > CODE_MAX_FILE:
            return False
    return bool(files)


def _listed(left):
    """{path: why} as text. Files that stay behind for the same reason in one directory are counted, not named."""
    groups, out = {}, []
    for f, why in sorted(left.items()):
        groups.setdefault((f.split('/')[0] + '/' if '/' in f else '', why), []).append(f)
    for (top, why), files in groups.items():
        n = len(files)
        out.append(f'{top} ({n} files, {why})' if top and n > 3 else f"{', '.join(files[:5])}{f' and {n - 5} more' if n > 5 else ''} ({why})")
    return '; '.join(out[:12]) + (f'; and more in {len(out) - 12} other places' if len(out) > 12 else '')


def ship_code(specs, root=None, say=lambda text: print(text, file=sys.stderr)):
    """Send the code of each job to the Hub as a snapshot: the files that its command uses and the paths in `# code=`.

    `code_dir` tells the machine that submits the job to run it there, without unpacking a copy. Other nodes unpack it below `place`.
    `say` reports what was sent and what stays behind."""
    from .agent import link_dir
    from .schema import header
    root, work = workdir.absolute(root or os.environ.get('XK_CODE_ROOT') or ''), client_file().get('work') or ''
    jobs = []
    for sp in specs:
        h = header(sp.get('script') or '')
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        if h.get('workdir'):                         # Runs where its files already are: nothing to pack
            try:
                sp.setdefault('header', {}).update(run_location(h, script=sp.get('script') or ''))
            except ValueError as e:
                raise SystemExit(f"{sp.get('name')}: {e}") from None
        else:
            jobs.append((sp, h))
    if not jobs or os.environ.get('XK_NO_CODE_SHIP'):
        return specs
    has_perf_kit, place = os.path.isdir(os.path.join(root, 'tools', 'perf_kit')), workdir.place(root, work, os.path.join(_state_dir(), 'places.json'))
    results = {sp.get('name'): workdir.placed(dict(place=place), h.get('outputs') or ()) for sp, h in jobs}
    results.update(parent_outputs({p for _, h in jobs for p in h.get('after') or () if p not in results}))
    plan, left_out, prefix, cache = [], {}, place and place + '/', {}
    for sp, h in jobs:                               # Look for mistakes before anything is uploaded
        name, script, inputs = sp.get('name'), sp.get('script') or '', h.get('needs_files') or []
        code = [os.path.relpath(os.path.join(root, os.path.expanduser(p)), root) for p in h.get('code') or ()]
        if gone := [p for p in code if p.startswith('..') or not os.path.exists(os.path.join(root, p))]:
            raise SystemExit(f"{name}: --code names {', '.join(gone)}, which is not in {root}. Paths are relative to the directory you submit from.")
        if '.' in code and _holds_home(root):
            raise SystemExit(f'{name}: this would send your whole home directory. Submit from the directory of the project, or name the files to send in --code.')
        used = _trace_code(script, root, cache=cache)
        if code and (above := [f for f in used['outside'] if not f.endswith('.json')]):
            top = os.path.commonpath([root, *(os.path.normpath(os.path.join(root, f)) for f in above)])
            raise SystemExit(f"{name}: the command uses {', '.join(above[:3])}, but only files below {workdir.tilde(root)} can be sent. "
                             f'Submit from {workdir.tilde(top)} instead, or name it with -C, and write the paths in the command relative to it.')
        small = [p for p in inputs if _is_small(os.path.join(root, p))]
        mine, others = ([o.removeprefix(prefix) for job in jobs_ for o in results.get(job) or () if o.startswith(prefix)] for jobs_ in ([name], h.get('after') or ()))
        # The job, or one before it, writes these. An old copy from here could pass for the result.
        old = {f for f in used['paths'] if f in mine + others or not f.lower().endswith(SOURCE_EXT) and any(
            _below(f, out) for out in (others if f in used['settings'] else mine + others))}
        paths = list(dict.fromkeys(code + small + [f for f in sorted(used['paths'], key=lambda f: f not in used['scripts']) if f not in old]))
        if has_perf_kit and 'tools/perf_kit' not in paths and _uses_perf_kit(script, paths, root):
            paths.append('tools/perf_kit')
        dirs = sorted({os.path.dirname(f) for f in used['paths'] if '/' in f and f.lower().endswith(SOURCE_EXT)})
        plan.append((sp, h, paths, used, dict(chosen=code, inputs=small, skip=mine + others, used=dirs)))
        left_out.update({f: 'below # outputs=' for f in old - used['maybe'] if f not in paths})
        left_out.update({f: 'outside of this directory' for f in used['outside']})
        left_out.update({f: 'not found here' for f in used['absent']})
        left_out.update({f: LIKE_RESULT for f in used['results'] if f not in paths and not _path_covered_by(f, mine + others)})
        left_out.update({f: 'data' for f in used['data'] if f not in paths and not _path_covered_by(f, inputs + mine + others)})
        left_out.update({f: why for f, why in used['refused'].items() if f not in paths and why not in ('cache', 'excluded')})
        left_out.update({f: f'over {CODE_MAX_FILE >> 20} MiB' if os.path.exists(os.path.join(root, f)) else 'not found here' for f in inputs
                         if f not in small and not any(_below(f, out) for out in others)})
        left_out.update({f: IGNORED for f in _ignored_but_named(root, script, used['paths'], cache)
                         if not any(_below(f, p) or _below(p, f) for p in [*code, *small, *mine, *others, *left_out])})
        if prefix and work and (inputs or any(results.get(job) for job in (name, *(h.get('after') or ())))):
            link_dir(root, os.path.join(os.path.expanduser(work), place))      # where the Hub looks for files of the project on this machine
    sent, packed, found = set(), {}, {}
    here = dir_id(root)
    for sp, h, paths, used, how in plan:
        hdr_out = sp.setdefault('header', {})
        hdr_out.update(code_dir=root, dir_id=here, place=place)
        if absent := [p for p in h.get('needs_files') or [] if not os.path.exists(os.path.join(root, p))]:      # a node may have the only copy
            hdr_out['keep_files'] = absent
        if h.get('code_sha'):
            continue
        if not paths:
            found.update({(False, ''): None} if any(not f.startswith('.') for f in os.listdir(root)) else {})
            continue
        pkey = json.dumps([sorted(paths), how])
        if pkey not in packed:
            left = {}
            sha, data = pack_code(paths, root, left, **how)
            names = set(tarfile.open(fileobj=io.BytesIO(data)).getnames()) if sha else set()
            packed[pkey] = sha, data, names, _extras(root, names, cache)
            left_out.update(left)
        sha, data, names, extras = packed[pkey]
        if not sha:
            say(f'Nothing was sent: {workdir.tilde(root)} has no files that go along with a job.')
            continue
        if extras:
            hdr_out['extras'] = extras
        for f in names:
            left_out.pop(f, None)
        code = [os.path.normpath(p) for p in h.get('code') or ()]
        brought = [p for p in paths if (p in names or any(f.startswith(p.rstrip('/') + '/') for f in names)) and not (code and _path_covered_by(p, code))]
        if brought or not code:
            sure = [p for p in brought if p not in used['maybe']]
            others = f"{len(brought) - len(sure)} other file{'s' * (len(brought) - len(sure) > 1)} that it may use" if len(sure) < len(brought) else ''
            found[bool(code), ', and '.join(filter(None, [', '.join(sure[:3]) + (f' and {len(sure) - 3} more' if len(sure) > 3 else ''), others]))] = None
        if sha not in sent:
            post('/v1/code', dict(sha=sha, data=base64.b64encode(data).decode()))
            sent.add(sha)
        hdr_out['code_sha'] = sha
        hdr_out['code'] = paths + [f for f in used['data'] if f in names and f not in paths]       # the command names these itself
    if left_out:
        reasons = set(left_out.values())
        say(f'Not sent with the code: {_listed(left_out)}.'
            + (' To send such a file anyway, name the file itself in --code.' if any(why.startswith(('data', 'below # outputs=', LIKE_SECRET, LIKE_RESULT, WRITTEN, IGNORED, UNSURE)) for why in reasons) else
               ' x-sched does not send secrets.' if 'secret' in reasons else '')
            + (f' Put {lots} into the directory of the project on the node yourself, by default ~/workspace/{place}.' if (
                lots := f'files over {CODE_MAX_FILE >> 20} MiB' if any(why.endswith('MiB') for why in reasons) else
                'a lot of data' if any(f.endswith('/') for f in left_out) else '') else ''))
    for declared, files in found:                    # What a job reads in other ways cannot be seen from here: `_base_` configs, make, ...
        say(f'Also sent what the command uses: {files}.' if declared else
            f'Sent the code that the command uses: {files}. A node has other files only as earlier jobs brought them. To send the whole project, add --code .' if files else
            'No code was sent. If the job needs files of the project, add --code .')
    return specs


def parent_outputs(names):
    """{job: the outputs that it declares, relative to the workspace of a node}. A job that reads them has to run in the workspace as well."""
    out = {}
    for name in names:
        try:
            hdr = (get(f'/v1/task/{name}').get('task') or {}).get('hdr') or {}
        except (OSError, ValueError, SystemExit):    # the Hub rejects unknown names when the job is submitted
            continue
        if hdr.get('outputs'):
            out[name] = workdir.placed(hdr, hdr['outputs'])
    return out


PLAN_META_KEYS = ('issuer', 'watch_eta', 'on_timeout')
GATE_FLAGS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
              'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
              'perf_lint_exempt', 'stream_predictions')       # Must match perf_gate.GATE_KEYS


def _gate_mod(name):
    """Import an efficiency-gate module from the x_sched.gates package (perf_gate, pin_policy, halving, ...)."""
    import importlib
    return importlib.import_module(f'..gates.{name}', __package__)


def _cluster_mod():
    from . import cluster
    return cluster


def _attach_receipt_busy(specs, hs, perf_gate, root):
    """Attach measured gpu_busy from perf_receipt onto spec headers so scheduling honors high-SM receipts from run #1."""
    for sp, h in zip(specs, hs):
        hdr = sp.setdefault('header', {})
        rec_raw = str(hdr.get('perf_receipt') or h.get('perf_receipt') or '').strip()
        if not rec_raw:
            continue
        rec_p = rec_raw.split()[0]
        hdr.setdefault('perf_receipt', rec_p)
        if 'receipt_gpu_busy' not in hdr and hasattr(perf_gate, 'receipt_busy'):
            rb = perf_gate.receipt_busy(rec_p, root)
            if isinstance(rb, (int, float)) and 0.0 < rb <= 1.0:
                hdr['receipt_gpu_busy'] = round(float(rb), 3)


def perf_check(specs, extra=None, dry=False):
    """Run the performance gate (x_sched/gates/perf_gate.py via the gate registry): validate # kind=,
    per-kind rules, and # perf_receipt= according to the active policy profile; always stamps optional
    # kind= and receipt_gpu_busy onto each spec so scheduling honors them even under the default profile."""
    from .schema import header
    perf_gate = _gate_mod('perf_gate')
    reg = _gate_mod('registry')
    hs = perf_gate.merged_headers(specs, header)
    root = os.environ.get('XK_CODE_ROOT') or os.getcwd()
    _cl = _cluster_mod()
    mode = _cl.perf_gate_mode() if _cl else 'off'
    prior, tasks, free_cards = 0.0, None, None
    if mode != 'off':
        gpu_h = sum(perf_gate.job_gpu_h(h) for h in hs)
        cards = {h.get('card') for h in hs} - {'', None}
        if gpu_h > 0:                            # Query hub snapshot for prior card GPU-h, probe counts, and free cards
            try:
                snap = get('/v1/snapshot')
                tasks = snap.get('tasks')
                busy_slots = {a.get('slot') for a in (snap.get('attempts') or {}).values()
                              if a.get('state') in ('starting', 'running') and a.get('slot')}
                free_cards = sum(1 for sid, s in (snap.get('slots') or {}).items()
                                 if s.get('state') == 'up' and sid not in busy_slots and float(s.get('vram') or 0) >= 8.0)
            except (Exception, SystemExit):      # noqa: BLE001  Submit itself will fail if hub is unreachable
                tasks, free_cards = None, None
        if 0 < gpu_h < perf_gate.GATE_GPU_H and cards and tasks is not None:
            prior = perf_gate.prior_card_gpu_h(tasks, cards)
    ctx = dict(
        header_fn=header,
        root=root,
        extra=extra,
        dry=dry,
        perf_gate_mode=mode,
        prior_gpu_h=prior,
        tasks=tasks,
        free_cards=free_cards,
    )
    gate = reg.default_registry().get('perf_gate') or reg.PerfGate()
    res = gate.check(specs, ctx)
    _attach_receipt_busy(specs, hs, perf_gate, root)
    if mode == 'off':
        return 'off'
    if mode == 'warn':
        if res.verdict == 'warn' and res.warnings:
            sys.stderr.write('[perf_gate warn] Performance gate rejected submission:\n  ' + '\n  '.join(res.warnings) + '\n')
            return 'warn'
        for w in res.warnings:
            print('Warning: ' + w, file=sys.stderr)
        return res.verdict or 'ok'
    if not res.ok:
        raise SystemExit('Performance gate rejected submission:\n  ' + '\n  '.join(res.errors))
    for w in res.warnings:
        print('Warning: ' + w, file=sys.stderr)
    return res.verdict or 'ok'


def pin_policy():
    return _gate_mod('pin_policy')


def pin_check(specs):
    """Validate placement pin policies via x_sched/gates/pin_policy.py according to pin_gate_mode/policy_profile."""
    from .schema import header
    reg = _gate_mod('registry')
    _cl = _cluster_mod()
    mode = _cl.pin_gate_mode() if _cl else 'off'
    gate = reg.default_registry().get('pin_policy') or reg.PinPolicyGate()
    res = gate.check(specs, dict(header_fn=header, pin_gate_mode=mode))
    if res.warnings:
        sys.stderr.write(
            '[pin_policy warn] ' + '; '.join(res.warnings[:20])
            + (f' ... and {len(res.warnings) - 20} more' if len(res.warnings) > 20 else '') + '\n'
        )
    if not res.ok or res.errors:
        bad = res.errors or ['rejected']
        raise SystemExit('pin policy rejected (x_sched/gates/pin_policy.py):\n' + '\n'.join(bad[:20]) +
                         (f'\n... and {len(bad) - 20} more' if len(bad) > 20 else ''))
    return res.verdict or 'ok'


def custom_gates_check(specs, extra=None, dry=False):
    """Run any custom submission gates registered programmatically, via cluster.json/XK_GATES, or entry points."""
    from .schema import header
    reg = _gate_mod('registry')
    _cl = _cluster_mod()
    prof = _cl.load_cluster_profile() if _cl else {}
    pol = _cl.policy_settings(profile=prof) if _cl else {'policy_profile': 'default', 'perf_gate_mode': 'off', 'pin_gate_mode': 'off'}
    r = reg.load_configured_gates(profile=prof)
    root = os.environ.get('XK_CODE_ROOT') or os.getcwd()
    ctx = dict(header_fn=header, root=root, extra=extra, dry=dry, policy=pol, cluster_profile=prof, **pol)
    results = r.run(specs, ctx, skip=('pin_policy', 'perf_gate'))
    for res in results:
        for w in res.warnings:
            sys.stderr.write(f'[gate:{res.gate} warn] {w}\n')
        if not res.ok or res.errors:
            errs = res.errors or ['rejected']
            raise SystemExit(f'gate {res.gate} rejected submission:\n  ' + '\n  '.join(errs))
    return results


class Several(argparse.Action):
    """An option for several values, with commas between them. The option can also be repeated, and none of them is lost."""

    def __call__(self, parser, namespace, values, option_string=None):
        before = getattr(namespace, self.dest)
        setattr(namespace, self.dest, f'{before},{values}' if before else values)


def submit_args(p):
    p.add_argument('--name', required=True)
    p.add_argument('--script')
    p.add_argument('--cmd')
    for k in ('--needs', '--machines', '--after', '--pools', '--requires-cap', '--outputs', '--code', '--needs-files'):
        p.add_argument(k, action=Several)
    for k in ('--card', '--line', '--why', '--pin-reason', '--probe', '--util-waiver', '--item-proto', '--fairness-group', '--privacy', '--workdir',
              '--halving', '--issuer', '--agent', '--session', '--watch-eta', '--on-timeout') + tuple('--' + g.replace('_', '-') for g in GATE_FLAGS):
        p.add_argument(k)
    p.add_argument('--priority', type=int, help='Priority (smaller number = higher priority: 1=urgent, 3/5=normal, 9=low)')
    for k in ('--cpu', '--cpu-max', '--max-retries', '--array', '--max-workers', '--smoked', '--gpus'):
        p.add_argument(k, type=int)
    for k in ('--gpu-gib', '--est-h', '--host-mem-gib', '--smoke-util', '--sm'):
        p.add_argument(k, type=float)
    for k in ('--anywhere', '--resumable', '--filler', '--exclusive-gpu', '--auto-promote'):
        p.add_argument(k, action='store_true')


def _warn_priority_polarity(priority, *, op='submit', task='', script=''):
    """Warn when callers pass priority > 10 (x-sched uses smaller number = higher priority)."""
    val = priority
    if val is None and script:
        m = re.search(r'(?m)^#\s*priority\s*=\s*(-?\d+)\b', script)
        if m:
            val = int(m.group(1))
    if val is None:
        return ''
    try:
        iv = int(val)
    except (TypeError, ValueError):
        return ''
    if iv <= 10:
        return ''
    who = f' {task}' if task else ''
    msg = (
        f'[xctl hint] x-sched priority uses smaller-is-higher (1=urgent, 3/5=normal, 9=low); '
        f'{op}{who} priority={iv} ranks BELOW smaller numbers. Use 1 or 2 to raise priority.'
    )
    print(msg, file=sys.stderr)
    return msg


def _default_env_register_sha(tag):
    """Auto-resolve envs/<tag>/lock.txt SHA256 when portable env-register omits --sha."""
    t = str(tag or '').strip()
    if not t or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', t):
        return ''
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for root in (os.path.join(base, 'envs'), os.path.join(os.path.dirname(base), 'tools', 'envs')):
        p = os.path.join(root, t, 'lock.txt')
        try:
            with open(p, 'rb') as f:
                return hashlib.sha256(f.read()).hexdigest()
        except OSError:
            continue
    return ''


def spec_from_args(a, filler=False):
    """Build a submit spec from CLI options (--machines is a hard whitelist unless --anywhere is set;
    --probe/--smoke-util/--util-waiver are accepted as no-ops for backwards compatibility)."""
    if bool(a.script) == bool(a.cmd):
        raise SystemExit('submit: give exactly one of --script / --cmd')
    from .schema import header
    try:
        script = open(a.script).read() if a.script else f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{a.cmd}\n'
        header(script)
    except (OSError, ValueError) as e:
        raise SystemExit(f'submit: {e}' if isinstance(e, OSError) else f'submit: {a.script or "--cmd"}: {e}') from None
    h = dict(gpu_gib=a.gpu_gib, gpus=a.gpus, cpu=a.cpu, priority=a.priority, line=a.line, card=a.card, est_h=a.est_h, host_mem_gib=a.host_mem_gib,
             max_retries=a.max_retries, why=a.why, pin_reason=a.pin_reason, items=a.array, item_proto=a.item_proto,
             fairness_group=a.fairness_group, privacy=a.privacy, max_workers=a.max_workers, sm=a.sm, workdir=getattr(a, 'workdir', None))
    _warn_priority_polarity(a.priority, op='submit', task=getattr(a, 'name', ''), script=script)
    for k in ('needs', 'machines', 'after', 'pools', 'requires_cap', 'outputs', 'code', 'needs_files'):
        v = getattr(a, k, None)
        if v is not None:
            vals = [x.strip() for x in v.split(',') if x.strip()]
            if k == 'pools':
                from .schema import norm_pools
                vals = norm_pools(vals)
            h[k] = vals
    if a.resumable:
        h['resumable'] = '1'
    if a.anywhere:
        h['anywhere'] = '1'
    if a.exclusive_gpu:
        h['exclusive_gpu'] = '1'
    if a.filler or filler:
        h['filler'] = 1
        h.setdefault('priority', None)
        h['priority'] = a.priority if a.priority is not None else 9
    if a.gpu_gib and a.cpu is None and '# cpu=' not in script:
        h['cpu'] = 2                       # GPU jobs without cpu= default to 2 cores
    if getattr(a, 'halving', None):
        h['halving'] = halving_spec(a.halving, 'submit')
    if getattr(a, 'issuer', None):
        h['issuer'] = a.issuer
    elif getattr(a, 'agent', None) or getattr(a, 'session', None):
        from . import provenance as _prov
        h['issuer'] = _prov.format_session_key(getattr(a, 'agent', None), getattr(a, 'session', None))
    return dict(name=a.name, script=script, header={k: v for k, v in h.items() if v is not None})


def stamp_provenance(specs, explicit_issuer=None, env=None):
    """Auto-attach immutable provenance fields (issuer_session/issuer_label/submitted_via) without rejecting."""
    from . import provenance as _prov
    from .schema import header as _parse_header
    first_actor = None
    for sp in specs:
        h = sp.setdefault('header', {})
        sh = {}
        try:
            sh = _parse_header(sp.get('script') or '')
        except Exception:  # noqa: BLE001
            sh = {}
        explicit = (
            explicit_issuer
            or h.pop('issuer', None)
            or sh.get('issuer')
            or h.get('issuer_session')
            or sh.get('issuer_session')
        )
        card = h.get('card') or sh.get('card') or ''
        line = h.get('line') or sh.get('line') or ''
        p = _prov.detect_provenance(env=env, explicit_issuer=explicit, card=card, line=line)
        for k in ('issuer_session', 'issuer_label', 'submitted_via'):
            if not h.get(k) and not sh.get(k) and p.get(k):
                h[k] = p[k]
        if first_actor is None:
            lbl = h.get('issuer_label') or sh.get('issuer_label') or ''
            sk = h.get('issuer_session') or sh.get('issuer_session') or ''
            first_actor = f'{lbl} ({_prov.short_session(sk)})' if (lbl and sk) else (lbl or _prov.short_session(sk) or None)
    return first_actor


def halving_spec(v, where):
    """Parse and canonicalize a successive-halving spec, exiting immediately on syntax errors."""
    halving = _gate_mod('halving')
    try:
        return halving.canon(halving.parse(v))
    except ValueError as e:
        raise SystemExit(f'{where}: {e}')


def plan_halving(raw):
    """Pop top-level and per-job 'halving' specs (job 'halving': false opts out), returning one canonical spec per expanded job."""
    top, dflt, out = raw.pop('halving', None), raw.get('defaults') or {}, []
    for j in raw.get('jobs') or []:
        v = j.pop('halving', top) if isinstance(j, dict) else top
        folds = j.get('expand_folds', dflt.get('expand_folds')) if isinstance(j, dict) else None
        out += [halving_spec(v, 'plan') if v not in (None, False, '', 0) else None] * len(folds or [None])
    return out


PLAN_HEADER = ('gpu_gib', 'gpus', 'cpu', 'priority', 'line', 'card', 'est_h', 'est_s', 'host_mem_gib', 'after', 'needs', 'needs_files',
               'checkpoint_files', 'machines', 'max_retries', 'why', 'output_key', 'pin_reason', 'fairness_group',
               'pools', 'requires_cap', 'outputs', 'sm', 'issuer_session', 'issuer_label', 'submitted_via', 'workdir', 'venv')
PLAN_LISTS = ('after', 'needs', 'needs_files', 'checkpoint_files', 'machines', 'pools', 'requires_cap', 'outputs')


def _expand_plan_jobs(raw):
    """Apply plan `defaults` to every job and expand `expand_folds` ([0, 1, ...] with `name_tpl` containing {fold},
    optional `fold_tpl`) into one job per fold."""
    defaults = raw.get('defaults') or {}
    if not isinstance(defaults, dict):
        raise ValueError('plan defaults must be an object')
    jobs = []
    for raw_job in raw['jobs']:
        if not isinstance(raw_job, dict):
            raise ValueError('plan job must be an object')
        job = {**defaults, **raw_job}
        folds = job.pop('expand_folds', None)
        if folds is None:
            jobs.append(job)
            continue
        if (not isinstance(folds, list) or not folds or len(folds) > 128
                or any(type(f) is not int or f < 0 for f in folds) or len(set(folds)) != len(folds)):
            raise ValueError('expand_folds must contain distinct nonnegative integers')
        tpl, fold_tpl = job.pop('name_tpl', ''), job.pop('fold_tpl', '{fold}')
        if not isinstance(tpl, str) or '{fold}' not in tpl or not isinstance(fold_tpl, str):
            raise ValueError('expand_folds requires name_tpl containing {fold}')
        for fold in folds:
            try:
                jobs.append({**job, 'name': tpl.format(fold=fold), 'fold': fold_tpl.format(fold=fold)})
            except (KeyError, ValueError, IndexError) as e:
                raise ValueError(f'invalid fold template: {e}') from e
    return jobs


def plan_specs(path):
    """Plan JSON -> submit specs. Format: {version, name, line, card, retry: {max_attempts}, defaults: {...},
    halving, jobs: [{name, cmd | script, est_h, gpu_gib, after, pools, ..., expand_folds, name_tpl}]}.
    Top-level perf-gate flags and issuer/watch_eta/on_timeout are read by the `plan` command from the raw file."""
    with open(path) as f:
        plan = json.load(f)
    if not isinstance(plan, dict) or not isinstance(plan.get('jobs'), list):
        raise ValueError('plan must be an object with a "jobs" list')
    raw = {k: v for k, v in plan.items() if k not in GATE_FLAGS and k not in PLAN_META_KEYS}
    hv = plan_halving(raw)
    jobs = _expand_plan_jobs(raw)
    if len(hv) != len(jobs):
        raise SystemExit(f"plan: {len(hv)} halving declarations do not match {len(jobs)} expanded jobs "
                         f"(expand_folds outside defaults?)")
    base = os.path.dirname(os.path.abspath(path))
    retries = (raw.get('retry') or {}).get('max_attempts')
    out = []
    for j in jobs:
        if not j.get('name'):
            raise ValueError('every plan job needs a name')
        if j.get('gate'):
            raise SystemExit(f"plan: job {j['name']} uses a metric gate, which is not supported; split it into a separate CPU job")
        if j.get('script'):
            sp = j['script'] if os.path.isabs(j['script']) else os.path.join(base, j['script'])
            script = open(sp).read()
        elif j.get('cmd'):
            script = f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{j["cmd"]}\n'
        else:
            raise ValueError(f"plan job {j['name']} needs cmd or script")
        h = {k: j[k] for k in PLAN_HEADER if j.get(k) not in (None, '', [])}
        for k in ('line', 'card'):
            if not h.get(k) and raw.get(k):
                h[k] = raw[k]
        for k in PLAN_LISTS:
            if isinstance(h.get(k), str):
                h[k] = [x.strip() for x in h[k].split(',') if x.strip()]
        if h.get('pools'):
            from .schema import norm_pools
            h['pools'] = norm_pools(h['pools'])
        for k in ('resumable', 'exclusive_gpu', 'anywhere'):
            if j.get(k) in (True, 1, '1', 'true'):
                h[k] = '1'
        if j.get('filler') in (True, 1, '1'):
            h['filler'] = 1
        if 'max_retries' not in h and retries is not None:
            h['max_retries'] = max(0, int(retries) - 1)
        if h.get('gpu_gib') and 'cpu' not in h:
            h['cpu'] = 2
        if j.get('pin_mode', 'none') != 'none' and h.get('machines') and not h.get('pin_reason'):
            h['pin_reason'] = 'plan pin_mode=' + str(j['pin_mode'])
        if hv[len(out)]:
            h['halving'] = hv[len(out)]
        out.append(dict(name=j['name'], script=script, header=h))
    return out


def _stage_register_remote_cmd(path):
    """Run remote stage-register checksum at idle IO/CPU priority so ROTA=1 HDD scans never starve training."""
    import shlex
    q = shlex.quote(path)
    return (
        f'if command -v ionice >/dev/null 2>&1; then '
        f'ionice -c3 nice -n 19 python3 - {q}; '
        f'else nice -n 19 python3 - {q}; fi'
    )


def _apply_local_stage_register_ionice(path):
    """Best-effort lower local stage-register process IO priority on rotational (ROTA=1) disks."""
    try:
        from ..perf_kit import pagecache_warm as _pcw
        return bool(_pcw.apply_idle_ionice_if_rotational(path))
    except Exception:  # noqa: BLE001
        return False


def show_submit(r, as_json):
    if as_json:
        return print(json.dumps(r, ensure_ascii=False, indent=1))
    for n in r['accepted']:
        print(f'submitted {n}')
    for n, w in (r.get('warnings') or {}).items():
        print(f'WARNING {n}: {w}', file=sys.stderr)
    for n, why in r['rejected'].items():
        print(f'REJECTED {n}: ' + '; '.join(why))
    if r['rejected']:
        raise SystemExit(2)


def fmt_age(ts):
    if not ts:
        return '-'
    s = time.time() - ts
    return f'{s / 3600:.1f}h' if s >= 3600 else f'{s / 60:.0f}m' if s >= 60 else f'{s:.0f}s'


def cmd_status(a):
    v = get('/v1/snapshot')
    if a.json:
        return print(json.dumps(v, ensure_ascii=False, indent=1))
    print(f"hub round {fmt_age(v['ts'])} ago · solve {v.get('solve_ms')} ms · agent {str(v.get('agent_sha'))[:12]}")
    run = [x for x in v['attempts'].values() if x['state'] in ('starting', 'running')]
    for h, hv in sorted(v['hosts'].items()):
        flag = ' STALE' if hv['stale'] else ' paused' if hv['paused'] else ''
        hr = [x for x in run if x['host'] == h]
        ram = sum((x.get('booked') or {}).get('ram', 0) for x in hr)
        # Booked resources reflect solver accounting (calibrated from family stats and live P95*1.15 after warmup)
        acct = f" · host RAM booked {ram:.0f}/{hv['ram']:.0f}G" if hv.get('ram') else ''
        print(f"{h:12s} {hv['pool']:14s} heartbeat {fmt_age(hv['last'])}{flag}{acct}")
        if h in (v.get('offline') or {}):
            print(f"  {v['offline'].pop(h)}")
        for sid, s in sorted(v['slots'].items()):
            if s['host'] == h:
                on = [x for x in run if x['slot'] == sid]
                jobs = [x['task'] + ('(drain)' if x['draining'] else '') + (f"[RAMx{x['ram_over']:.1f}]" if x.get('ram_over') else '') for x in on]
                bk = sum((x.get('booked') or {}).get('vram', 0) for x in on)
                bk = f" booked {bk:5.1f}G" if on and s['index'] is not None else ''
                print(f"  {sid:16s} {s['tier']:5s} {s['vram']:6.1f}G {s['state']:10s}{bk} {', '.join(jobs) or access_text(s) or ('idle ' + fmt_age(s['idle_since']))}")
    for h, why in sorted((v.get('offline') or {}).items()):
        print(f'{h:12s} {why}')
    c = {}
    for t in v['tasks'].values():
        c[t['state']] = c.get(t['state'], 0) + 1
    print('tasks: ' + ', '.join(f'{k}={n}' for k, n in sorted(c.items())))
    pin = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('pin_no_reason')]
    if pin:
        print(f"pending jobs pinned without reason: {len(pin)} across {len({t.get('family') for t in pin})} families (run `xctl why <job>` for details)")
    un = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('auto_unpinned')]
    if un:
        print(f"pending jobs auto-softened to soft preference: {len(un)}")
    print('note: down = slot unavailable (occupied by external process, gpu-access off, or not reported); '
          'paused = agent PAUSE file or disk/memory/temperature guard active.')


def build_receipt_text(doc):
    """Build a perf_gate-compatible performance receipt draft from a measured hub /v1/task/<name> document."""
    import math
    t = doc.get('task') or {}
    atts = doc.get('attempts') or []
    pick = None
    for a in reversed(atts):
        if a.get('receipt') and a.get('state') in ('done', 'running'):
            pick = a
            break
    if pick is None:
        pick = next((a for a in reversed(atts) if a.get('receipt')), atts[-1] if atts else {})
    r = (pick or {}).get('receipt') or {}
    samples = (pick or {}).get('samples') or {}
    aid = (pick or {}).get('id') or t.get('id') or '?'
    slot = (pick or {}).get('slot') or '?'
    req = t.get('req') or {}
    # Measured GPU busy ratio (prefer solo gpu_busy_ratio, fall back to card_util_avg)
    busy, bwin, bnote = r.get('gpu_busy_ratio'), float(r.get('window_s') or 0), ''
    if busy is None and r.get('card_util_avg') is not None:
        busy = r.get('card_util_avg')
        bwin = float(r.get('card_util_window_s') or 0)
        bnote = f', card_util_avg, card_jobs={r.get("card_jobs", "?")}'
    busy_s = (f"{float(busy):.3f} @ xkernel receipt {aid} (slot={slot}, window={int(bwin)}s{bnote})"
              if busy is not None else f"<TBD: no GPU busy samples for {aid}>")
    # Measured peak VRAM and recommended --gpu-gib
    v_samples = [float(x) for x in (samples.get('vram') or []) if isinstance(x, (int, float)) and x > 0]
    vpeak = max([float(r.get('vram_peak_gib') or 0), max(v_samples) if v_samples else 0.0])
    if vpeak <= 0:
        vpeak = float(req.get('vram') or 0)
        vsrc = 'req (no peak sample yet)'
    else:
        vsrc = f'xkernel measured peak {aid}'
    rec_vram = None
    if vpeak > 0:
        try:
            rec_vram = _gate_mod('perf_gate').recommend_vram_gib(vpeak)
        except Exception:                        # noqa: BLE001
            rec_vram = float(math.ceil(vpeak * 1.15))
    vram_s = f"{vpeak:.2f} GiB ({vsrc})" if vpeak > 0 else "<TBD>"
    # Measured CPU utilization
    cores, granted = r.get('cpu_cores_avg'), r.get('cpu_granted') or req.get('cpu')
    if cores is not None and granted and float(granted) > 0:
        cpu_s = f"{float(cores):.2f}/{float(granted):g} ({min(1.0, float(cores) / float(granted)):.0%}, window={int(r.get('cpu_window_s') or bwin)}s)"
    else:
        cpu_s = f"<TBD: no CPU core samples for {aid}>"
    # Step rate / per-run elapsed time
    rate = float(r.get('rate_per_s') or 0)
    elapsed = float(r.get('elapsed_s') or 0)
    if elapsed <= 0 and (pick or {}).get('started_ts'):
        elapsed = max(0.0, float((pick.get('finished_ts') or time.time()) - pick['started_ts']))
    if rate > 0:
        step_s = f"{1.0 / rate:.4f} s/step ({rate:.2f} step/s)"
        n1_s = f"{rate:.2f} step/s @ {slot}, vram={vpeak:.2f}GiB"
    elif elapsed > 0:
        step_s = f"{elapsed:.1f} s/run (elapsed @ {slot})"
        n1_s = f"{elapsed:.1f} s/run @ {slot}, vram={vpeak:.2f}GiB"
    else:
        step_s, n1_s = "<TBD>", "<TBD>"
    lines = [
        f"# Auto-generated from xkernel task {t.get('id', '?')} (attempt {aid}, state {(pick or {}).get('state', '?')}, slot {slot})",
        f"# Recommended VRAM request: --gpu-gib {rec_vram:g}" if rec_vram else "# Recommended VRAM request: measured peak * 1.15",
        f"gpu_busy: {busy_s}",
        f"vram_peak: {vram_s}",
        f"cpu_util: {cpu_s}",
        f"step_s: {step_s}",
        f"n1_step_s: {n1_s}",
        "tf32: on — enabled automatically by agent TORCH_STARTUP",
        "no_thread_pin: on — agent injects OMP/MKL/OPENBLAS thread limits and PASSIVE",
        "# Fill each script-level optimization below with `on` or `off — <reason>` (>=15 GPU-h also requires top_ops / fusion / equiv_test):",
        "amp: <TODO: on or off — reason>",
        "num_workers: <TODO: on or off — reason>",
        "pin_memory: <TODO: on or off — reason>",
        "prefetch: <TODO: on or off — reason>",
        "batch_fill: <TODO: on or off — reason>",
        "compile: <TODO: on or off — reason>",
        "preprocess_parallel: <TODO: on or off — reason>",
        "request_concurrency: <TODO: on or off — reason>",
    ]
    return '\n'.join(lines) + '\n', dict(task=t.get('id'), attempt=aid, slot=slot, gpu_busy=busy,
                                         vram_peak_gib=round(vpeak, 2) if vpeak else None,
                                         recommended_gpu_gib=rec_vram, cpu_cores_avg=cores, cpu_granted=granted,
                                         cuda_procs=r.get('cuda_procs'))


def cmd_list(a):
    v = get('/v1/snapshot')
    rows = [(n, t) for n, t in sorted(v['tasks'].items(), key=lambda kv: kv[1]['submit_ts'])
            if (not a.state or t['state'] == a.state) and (not a.line or t['line'] == a.line)]
    if a.json:
        return print(json.dumps(dict(rows), ensure_ascii=False, indent=1))
    for n, t in rows:
        items = f" items {t['done']}/{t['items']}" if t['items'] else ''
        print(f"{t['state']:9s} p{t['priority']:<3d} {t['line']:10s} {t['gpu_gib']:5.1f}G {n}{items}")


def _auto_watch_eta(specs, eta, on_timeout=None):
    """Register an ETA watch via scripts/xwatch.py on submit when --watch-eta is given and the script is present."""
    if not eta or not specs:
        return None
    xw = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'xwatch.py')
    if not os.path.isfile(xw):
        return None
    import subprocess
    from . import provenance as _prov
    line = next((sp.get('header', {}).get('line') for sp in specs if sp.get('header', {}).get('line')), '')
    sess = os.environ.get('MIRASIM_SESSION_KEY') or _prov.detect_provenance().get('issuer_session') or ''
    if not line and not sess:
        return None
    jobs = ','.join(sp['name'] for sp in specs[:12]) if len(specs) <= 8 else (os.path.commonprefix([sp['name'] for sp in specs]).rstrip('-_') + '*')
    if jobs == '*':
        jobs = ','.join(sp['name'] for sp in specs[:12])
    act = (on_timeout or '').strip() or 'check `xctl status`/`xctl why` to report remaining progress and blockers'
    what = f"track batch {specs[0]['name']}" + (f" ({len(specs)} jobs)" if len(specs) > 1 else '')
    cmd = [sys.executable, xw, 'add', '--what', what, '--job', jobs, '--deadline', str(eta), '--on-timeout', act]
    if line:
        cmd += ['--line', line]
    if sess:
        cmd += ['--session', sess]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            sys.stderr.write(r.stdout.strip() + '\n')
            return r.stdout.strip()
    except Exception:
        pass
    return None


def check_perf_exempt_eval_hints(specs, raw=None):
    """Return non-blocking review hints when a perf_exempt eval job appears to underestimate est_h."""
    try:
        pg = _gate_mod('perf_gate')
        from .schema import header as _hdr
        hs = pg.merged_headers(specs, _hdr)
    except Exception:  # noqa: BLE001
        return []
    extra = {k: (raw or {}).get(k) for k in GATE_FLAGS}
    out = []
    for sp, h in zip(specs, hs):
        try:
            d = pg.job_directives(sp.get('script') or '', extra)
            msg = pg.eval_exempt_hint(sp.get('name') or '', sp.get('script') or '', h=h, d=d)
        except Exception:  # noqa: BLE001
            msg = None
        if msg:
            out.append(dict(job=sp.get('name'), kind='eval_perf_exempt_est_h', hint=msg))
    return out


def check_plan_eta_scale(specs, raw=None, root=None):
    """detect under-scaled est_h vs manifest clips / packed / epochs AND >2x discrepancy vs perf_receipt step_s."""
    raw = raw if isinstance(raw, dict) else {}
    raw_jobs = {j.get('name'): j for j in (raw.get('jobs') or []) if isinstance(j, dict) and j.get('name')}
    root = root or os.environ.get('XK_CODE_ROOT') or os.getcwd()
    try:
        pg = _gate_mod('perf_gate')
    except Exception:  # noqa: BLE001
        pg = None
    warnings = []
    _CLIP_RE = re.compile(r'(?:clips|n_clips|samples|n_samples)\s*[:=]\s*(\d+)', re.I)
    for sp in specs:
        name = sp.get('name') or ''
        hdr = sp.get('header') or {}
        rj = raw_jobs.get(name) or {}
        script = sp.get('script') or ''
        d = pg.job_directives(script, {k: raw.get(k) for k in GATE_FLAGS}) if pg else {}
        est_h = float(hdr.get('est_h') or (float(hdr.get('est_s') or 0) / 3600.0) or rj.get('est_h') or 0.0)
        if est_h <= 0:
            continue
        cur_clips = rj.get('manifest_clips') or raw.get('manifest_clips') or hdr.get('manifest_clips') or rj.get('clips') or hdr.get('clips')
        base_clips = rj.get('receipt_clips') or raw.get('receipt_clips') or hdr.get('receipt_clips')
        rec_p = hdr.get('perf_receipt') or d.get('perf_receipt') or rj.get('perf_receipt') or raw.get('perf_receipt')
        if rec_p:
            rec_p = str(rec_p).split()[0]
        rec_abs = (rec_p if os.path.isabs(rec_p) else os.path.join(root, rec_p)) if rec_p else ''
        if base_clips is None and rec_abs:
            try:
                with open(os.path.expanduser(rec_abs), encoding='utf-8', errors='ignore') as _rf:
                    txt = _rf.read(8192)
                m = _CLIP_RE.search(txt)
                if m:
                    base_clips = int(m.group(1))
            except OSError:
                pass
        ratios = []
        factor = 1.0
        job_packed = pg.extract_job_packed(script, h=hdr, raw_job=rj, d=d) if pg else (rj.get('packed') or hdr.get('packed'))
        for label, cv, bv in (
            ('clips', cur_clips, base_clips),
            ('packed', job_packed, rj.get('base_packed') or raw.get('base_packed')),
            ('epochs', rj.get('epochs') or hdr.get('epochs'), rj.get('base_epochs') or raw.get('base_epochs')),
        ):
            try:
                if cv is not None and bv is not None and float(cv) > 0 and float(bv) > 0:
                    r = float(cv) / float(bv)
                    factor *= r
                    ratios.append(f'{label} {float(cv):g}/{float(bv):g} (×{r:.2f})')
            except (TypeError, ValueError):
                pass
        if factor > 1.2:
            rec_h = round(est_h * factor, 2)
            warnings.append(dict(
                job=name, declared_est_h=round(est_h, 3), recommended_est_h=rec_h,
                scale_factor=round(factor, 2), basis=' × '.join(ratios),
                hint=f'{name}: est_h={est_h:g}h is not scaled by {" * ".join(ratios)}; consider raising to {rec_h}h (or check `xctl eta {name}`)',
            ))
        if pg and rec_p and not pg.is_probe(name, d):
            eta_mm = pg.receipt_eta_mismatch(
                name,
                est_h,
                rec_p,
                root,
                packed=job_packed,
                steps=pg.extract_job_steps(script, h=hdr, raw_job=rj),
                epochs=rj.get('epochs') or hdr.get('epochs') or raw.get('epochs'),
                clips=cur_clips,
                base_packed=rj.get('base_packed') or raw.get('base_packed'),
            )
            if eta_mm:
                warnings.append(eta_mm)
    return warnings


def main(argv=None):
    p = argparse.ArgumentParser(prog='xctl', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--json', action='store_true')
    sub = p.add_subparsers(dest='op', required=True)
    submit_args(sub.add_parser('submit'))
    pl = sub.add_parser('plan')
    pl.add_argument('args', nargs='*', help='[validate|apply] FILE (plan JSON; default action: apply)')
    pl.add_argument('--line')
    pl.add_argument('--watch-eta', dest='watch_eta', help='register an ETA watch after submit (e.g. 45m / 1.5h) if xwatch is installed')
    pl.add_argument('--on-timeout', dest='on_timeout', help='fallback action on --watch-eta timeout')
    pl.add_argument('--json', action='store_true', dest='plan_json')
    sub.add_parser('status').add_argument('-v', '--verbose', action='store_true')
    ls = sub.add_parser('list')
    ls.add_argument('--state')
    ls.add_argument('--line')
    for c in ('show', 'why', 'cancel'):
        sub.add_parser(c).add_argument('name')
    rc = sub.add_parser('receipt', help='generate a perf_gate receipt draft from a measured task run')
    rc.add_argument('name')
    rc.add_argument('--out', help='write receipt draft to file (default: stdout)')
    rt = sub.add_parser('retry')
    rt.add_argument('name')
    rt.add_argument('--cascade', action='store_true')
    mg = sub.add_parser('migrate')                 # Add or replace allowed pools/hosts on pending jobs
    mg.add_argument('names', nargs='+')
    mg.add_argument('--to', required=True, help='comma-separated pool names (pool:xxx) or host names (e.g. gpu-node-a / host:gpu-node-a)')
    mg.add_argument('--replace', action='store_true', help='replace existing pool/host whitelist (default: append)')
    fm = sub.add_parser('family')
    fm.add_argument('action', choices=['list', 'hold', 'resume', 'colab-reset'])   # colab-reset clears per-family Colab failure backoff
    fm.add_argument('family', nargs='?', default='')
    for c in ('set-gpu', 'set-ram'):
        g = sub.add_parser(c)
        g.add_argument('name')
        g.add_argument('gib', type=float)
    sp = sub.add_parser('set-priority', help='Update task priority (smaller number = higher priority: 1=urgent, 3/5=normal, 9=low)')
    sp.add_argument('name')
    sp.add_argument('priority', type=int, help='Smaller number = higher priority (1=urgent, 3/5=normal, 9=low)')
    ga = sub.add_parser('gpu-access', help='Lend a GPU, take it back, or switch it off')
    for k, what in (('host', 'name of the node'), ('index', 'number of the GPU'), ('state', 'use, lent or off')):
        ga.add_argument(k, help=what)
    ga.add_argument('--evict')
    ga.add_argument('--confirmed', action='store_true')
    ga.add_argument('--note', default='')
    mc = sub.add_parser('max-cards')
    mc.add_argument('host')
    mc.add_argument('n')
    mc.add_argument('--owner', help='restriction owner')
    mc.add_argument('--reason', help='reason for limiting cards')
    mc.add_argument('--expires', help='future ISO 8601 expiry with timezone')
    bl = sub.add_parser('backlog').add_subparsers(dest='bcmd', required=True)
    submit_args(bl.add_parser('add'))
    bl.add_parser('list')
    sub.add_parser('advice')
    sub.add_parser('eta').add_argument('family', nargs='?', default='', help='job family prefix; omit for all active/pending families')
    st = sub.add_parser('stage').add_subparsers(dest='scmd', required=True)
    su = st.add_parser('unregister')
    su.add_argument('id')
    su.add_argument('--pool', help='unregister replica from this pool only (default: all pools)')
    sr = st.add_parser('register')
    sr.add_argument('id')
    sr.add_argument('path')
    sr.add_argument('--pool', default=None, help='data pool (omit or pass auto to infer from path, local agent.json, or hostname)')
    sr.add_argument('--privacy', default='normal')
    sr.add_argument('--whitelist')
    sr.add_argument('--kind', default='dataset')
    sr.add_argument('--remote', help='SSH alias where PATH resides; computes size and sha256 remotely')
    sr.add_argument('--force', action='store_true', help='overwrite existing replica even if sha256 differs (default: reject)')
    sr.add_argument('--allow-unknown-pool', action='store_true', help='allow registering a pool not yet online in the cluster')
    sc = st.add_parser('copy')
    sc.add_argument('id')
    sc.add_argument('--to', required=True, help='target pool(s) (comma-separated, or `all` for all online compute pools)')
    sc.add_argument('--from', dest='from_pool')
    sc.add_argument('--delta', action='store_true', help='enable lossless temporal delta + zstd streaming for PackedShard binaries')
    sc.add_argument('--to-shm', action='store_true', help='stage directly to /dev/shm/<dir> on target hosts and register that replica')
    sc.add_argument('--dst-base', dest='dst_base', help='custom target parent directory (e.g. /dev/shm)')
    spr = st.add_parser('pull-run', help='download archived job outputs from the remote rclone store into a local directory')
    spr.add_argument('task')
    spr.add_argument('--out', default='.', help='destination directory for extraction (default: current directory)')
    spr.add_argument('--rclone-conf', dest='rclone_conf', help='optional path to rclone config file')
    po = sub.add_parser('portable').add_subparsers(dest='pcmd', required=True)
    po.add_parser('status')
    pr = po.add_parser('rollout')
    pr.add_argument('prefixes', nargs='+', help='job name prefixes; `all` enables all, `none` disables')
    pv = po.add_parser('revert')
    pv.add_argument('prefix')
    pe = po.add_parser('env-register')
    pe.add_argument('tag')
    pe.add_argument('path')
    pe.add_argument('--pool', required=True)
    pe.add_argument('--sha', default='')
    pb = po.add_parser('env-build')
    pb.add_argument('tag')
    pb.add_argument('--pool', required=True)
    ps = po.add_parser('sync')
    ps.add_argument('name')
    pa = po.add_parser('adopt')                       # Backfill done-job artifacts and sync add-only to home
    pa.add_argument('pattern', nargs='+', help='one or more job name prefixes')
    a, rest = p.parse_known_args(argv)
    if rest:
        if '--json' in rest:
            a.json, rest = True, [x for x in rest if x != '--json']
        if rest:
            p.error('unrecognized arguments: ' + ' '.join(rest))
    j = lambda r: print(json.dumps(r, ensure_ascii=False, indent=1))
    actor = getattr(a, 'why', None)
    if a.op == 'submit' or (a.op == 'backlog' and a.bcmd == 'add'):
        specs = [spec_from_args(a, filler=a.op == 'backlog')]
        prov_actor = stamp_provenance(specs, explicit_issuer=getattr(a, 'issuer', None))
        extra_flags = {g: getattr(a, g, None) for g in GATE_FLAGS}
        pin_check(specs)
        perf_check(specs, extra_flags)
        custom_gates_check(specs, extra_flags)
        for hint in check_perf_exempt_eval_hints(specs, extra_flags):
            sys.stderr.write('[xctl perf-hint] ' + hint['hint'] + '\n')
        for cw in check_code_imports(specs)[:8]:
            sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
        res = post('/v1/submit', dict(tasks=ship_code(specs)), actor or prov_actor)
        if getattr(a, 'watch_eta', None) and res.get('accepted'):
            _auto_watch_eta(specs, a.watch_eta, getattr(a, 'on_timeout', None))
        return show_submit(res, a.json)
    if a.op == 'plan':
        act = a.args[0] if a.args and a.args[0] in ('validate', 'apply') else 'apply'
        files = [x for x in a.args if x not in ('validate', 'apply')]
        if not files:
            return cmd_list(argparse.Namespace(state='pending', line=None, json=a.json))
        want_json = bool(a.json or getattr(a, 'plan_json', False))
        try:
            specs = plan_specs(files[0])
        except Exception as e:  # noqa: BLE001
            if want_json:
                print(json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False))
                raise SystemExit(1)
            raise SystemExit(f'plan: {e}')
        if a.line and any((sp['header'].get('line') or a.line) != a.line for sp in specs):
            raise SystemExit('plan: --line does not match the plan line')
        raw = json.load(open(files[0]))
        prov_actor = stamp_provenance(specs, explicit_issuer=raw.get('issuer'))
        extra_flags = {k: raw.get(k) for k in GATE_FLAGS}
        pin_check(specs)
        gate = perf_check(specs, extra_flags, dry=act == 'validate')
        custom_res = custom_gates_check(specs, extra_flags, dry=act == 'validate')
        eta_warn = check_plan_eta_scale(specs, raw)
        code_warn = check_code_imports(specs)
        exempt_hints = check_perf_exempt_eval_hints(specs, raw)
        for eh in exempt_hints[:8]:
            sys.stderr.write('[xctl perf-hint] ' + eh['hint'] + '\n')
        if act == 'validate':
            out_v = dict(ok=True, action='validate', jobs=[sp['name'] for sp in specs], perf_gate=gate)
            custom_warns = [f"{r.gate}: {w}" for r in custom_res for w in r.warnings]
            if custom_warns:
                out_v['custom_gate_warnings'] = custom_warns
            if exempt_hints:
                out_v['perf_exempt_hints'] = exempt_hints
            if eta_warn:
                out_v['eta_scale_warnings'] = eta_warn
            if code_warn:
                out_v['code_import_warnings'] = code_warn
                for cw in code_warn[:8]:
                    sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
            return print(json.dumps(out_v, ensure_ascii=False))
        if eta_warn:
            emitted = 0
            for ew in eta_warn:
                if gate != 'off' and ew.get('kind') == 'receipt_eta_mismatch':
                    continue
                sys.stderr.write('[xctl plan eta-scale] ' + ew['hint'] + '\n')
                emitted += 1
                if emitted >= 5:
                    break
        for cw in code_warn[:8]:
            sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
        res = post('/v1/submit', dict(tasks=ship_code(specs)), actor or prov_actor)
        w_eta = getattr(a, 'watch_eta', None) or raw.get('watch_eta')
        if w_eta and res.get('accepted'):
            _auto_watch_eta(specs, w_eta, getattr(a, 'on_timeout', None) or raw.get('on_timeout'))
        return show_submit(res, a.json or a.plan_json)
    if a.op == 'status':
        return cmd_status(a)
    if a.op == 'list' or (a.op == 'backlog' and a.bcmd == 'list'):
        if a.op == 'backlog':
            a.state, a.line = 'pending', None
        return cmd_list(a)
    if a.op == 'show':
        return j(get('/v1/task/' + a.name))
    if a.op == 'receipt':
        txt, meta = build_receipt_text(get('/v1/task/' + a.name))
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            open(a.out, 'w', encoding='utf-8').write(txt)
            return j(meta | {'written': a.out}) if a.json else print(f"wrote {a.out} (recommended --gpu-gib {meta.get('recommended_gpu_gib')})")
        return j(meta | {'text': txt}) if a.json else print(txt, end='')
    if a.op == 'why':
        return j(get('/v1/why/' + a.name))
    if a.op == 'advice':
        return j(get('/v1/advice'))
    if a.op == 'eta':
        from urllib.parse import quote
        r = get('/v1/eta' + ('?family=' + quote(a.family) if a.family else ''))
        if getattr(a, 'json', False):
            return j(r)
        fmt = lambda x: time.strftime('%m-%d %H:%M', time.localtime(x))
        for f, e in sorted(r.items(), key=lambda kv: kv[1]['eta_hi']):
            src = f"measured n={e['n_samples']}" if e['measured'] else 'unmeasured (est_s)'
            print(f"{f:<48} {e['line'] or '-':<8} pend {e['pending']:>3} run {e['running']:>3}  par {e['par']:>2} x {e['waves']} waves x {e['run_h']:.2f}h ({src})"
                  f" -> {fmt(e['eta_lo'])} - {fmt(e['eta_hi'])}")
        return 0
    if a.op == 'cancel':
        return j(post('/v1/cancel', dict(task=a.name)))
    if a.op == 'retry':
        out = [post('/v1/retry', dict(task=a.name))]
        if a.cascade:
            tasks = get('/v1/snapshot')['tasks']
            todo, seen = [a.name], {a.name}
            while todo:
                parent = todo.pop()
                for n, t in tasks.items():
                    if parent in t['after'] and n not in seen and t['state'] in ('failed', 'cancelled'):
                        seen.add(n)
                        todo.append(n)
                        out.append(post('/v1/retry', dict(task=n)))
        return j(out)
    if a.op == 'migrate':
        k = 'pools_set' if a.replace else 'pools_add'
        out = {}
        for n in a.names:
            try:
                res = post('/v1/update', dict(task=n, fields={k: [x.strip() for x in a.to.split(',') if x.strip()]}))
                hosts = (res.get('status') or {}).get('target_hosts') or (res.get('hdr') or {}).get('target_hosts')
                out[n] = dict(pools=res.get('pools'), hosts=hosts) if hosts else res.get('pools')
            except Exception as e:                 # noqa: BLE001  report per-job errors without aborting the batch
                out[n] = f'error: {e}'
        return j(out)
    if a.op == 'family':
        return j(post('/v1/family', dict(family=a.family, action=a.action)))
    if a.op in ('set-gpu', 'set-ram'):
        return j(post('/v1/update', dict(task=a.name, fields={'vram' if a.op == 'set-gpu' else 'ram': a.gib})))
    if a.op == 'set-priority':
        warn = _warn_priority_polarity(a.priority, op='set-priority', task=a.name)
        res = post('/v1/update', dict(task=a.name, fields=dict(priority=a.priority)))
        if warn and isinstance(res, dict):
            res = dict(res, priority_convention='smaller_is_higher', priority_warning=warn)
        return j(res)
    if a.op == 'gpu-access':
        setting = dict(state=a.state, note=a.note, since=time.strftime('%Y-%m-%dT%H:%M:%S%z'), by=os.environ.get('XP_ACTOR', 'xctl'))
        if a.evict:
            setting.update(evict=a.evict, confirmed=a.confirmed)
        return j(post('/v1/policy', dict(gpu_access={a.host: {a.index: setting}})))
    if a.op == 'max-cards':
        limit = None if a.n.lower() in ('none', 'null', '-', '') else int(a.n)
        payload = dict(max_cards={a.host: limit})
        meta = {key: getattr(a, key) for key in ('owner', 'reason', 'expires') if getattr(a, key) is not None}
        if meta:
            payload['max_cards_meta'] = {a.host: meta}
        return j(post('/v1/policy', payload))
    if a.op == 'stage' and a.scmd == 'unregister':
        return j(post('/v1/stage', dict(unregister=dict(id=a.id, pool=a.pool))))
    if a.op == 'stage' and a.scmd == 'register':
        a.pool = _resolve_stage_pool(a)
    if a.op == 'stage' and a.scmd == 'register' and a.pool == 'pool:drive':
        # Drive replicas are registered by path; size and sha256 are verified on download.
        if not a.path.startswith('phd-data/'):
            raise SystemExit('pool:drive path must start with phd-data/...')
        return j(post('/v1/stage', dict(register=dict(id=a.id, sha256='', bytes=0, privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                                                      path=a.path.rstrip('/'), whitelist=a.whitelist.split(',') if a.whitelist else None,
                                                      allow_unknown_pool=getattr(a, 'allow_unknown_pool', False)))))
    if a.op == 'stage' and a.scmd == 'register' and a.remote:
        import inspect, shlex
        from . import agent as _agent
        from . import relay as _relay
        code = ('import hashlib, json, os, sys\n'
                + (inspect.getsource(_agent.fsha) + '\n' if hasattr(_agent, 'fsha') else '')
                + inspect.getsource(_agent.tree_sha256) +
                'p = sys.argv[1]\n'
                'size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)\n'
                'print(json.dumps(dict(sha=tree_sha256(p), size=size, path=os.path.abspath(p))))\n')
        runner = _relay.Runner()
        rc, out_s, err_s = runner.run(runner.argv(a.remote, _stage_register_remote_cmd(a.path)), input=code, timeout=3600)
        if rc:
            raise SystemExit(f'remote checksum failed on {a.remote}: {err_s[-400:]}')
        m = json.loads(out_s.strip().splitlines()[-1])
        reg = dict(id=a.id, sha256=m['sha'], bytes=m['size'], privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                   path=m['path'], whitelist=a.whitelist.split(',') if a.whitelist else None, force=a.force,
                   allow_unknown_pool=getattr(a, 'allow_unknown_pool', False))
        return j(post('/v1/stage', dict(register=reg)))
    if a.op == 'stage' and a.scmd == 'register':
        _apply_local_stage_register_ionice(a.path)
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(a.path) for f in fs) if os.path.isdir(a.path) else os.path.getsize(a.path)
        reg = dict(id=a.id, sha256=tree_sha256(a.path), bytes=size, privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                   path=os.path.abspath(a.path), whitelist=a.whitelist.split(',') if a.whitelist else None, force=a.force,
                   allow_unknown_pool=getattr(a, 'allow_unknown_pool', False))
        return j(post('/v1/stage', dict(register=reg)))
    if a.op == 'stage' and a.scmd == 'copy':
        raw_targets = [x.strip() for x in a.to.split(',') if x.strip()]
        dst_base = '/dev/shm' if getattr(a, 'to_shm', False) else getattr(a, 'dst_base', None)
        if raw_targets == ['all'] or any(not x.startswith('pool:') for x in raw_targets):
            snap = get('/v1/snapshot')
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
            if getattr(a, 'delta', False):
                req['delta'] = True
            if dst_base:
                req['dst_base'] = dst_base
            out.append(post('/v1/stage', req))
        return j(out[0] if len(out) == 1 else dict(artifact=a.id, targets=targets, results=out))
    if a.op == 'stage' and a.scmd == 'pull-run':
        import shlex, shutil, subprocess
        tdoc = get('/v1/task/' + a.task)
        arc = ((((tdoc.get('status') or {}).get('drive_archive') or (tdoc.get('hdr') or {}).get('drive_archive')) or {}).get('path') or '').partition('@')[0]
        if not arc:
            snap = get('/v1/snapshot')
            arc = (((snap.get('artifacts') or {}).get('work:' + a.task) or {}).get('replicas', {}).get('pool:drive') or '').partition('@')[0]
        if not arc:
            raise SystemExit(f'{a.task} has no archived replica in the remote store (hdr.drive_archive is empty)')
        _cl = _cluster_mod()
        cs = _cl.colab_settings() if _cl else {'rclone': '~/.local/bin/rclone', 'rclone_conf_candidates': ('~/.config/rclone/own-client.conf', '~/.config/rclone/rclone.conf'), 'rclone_remote': 'gdrive-own'}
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
        return j(dict(task=a.task, archive=arc, out=os.path.abspath(a.out), ok=True))
    if a.op == 'portable':
        if a.pcmd == 'rollout':
            r = 'all' if a.prefixes == ['all'] else [] if a.prefixes == ['none'] else a.prefixes
            return j(post('/v1/portable', dict(rollout=r)))
        if a.pcmd == 'revert':
            return j(post('/v1/portable', dict(revert=a.prefix)))
        if a.pcmd == 'env-register':
            sha = str(a.sha or '').strip() or _default_env_register_sha(a.tag)
            return j(post('/v1/portable', dict(env_register=dict(tag=a.tag, path=a.path, pool=a.pool, sha=sha))))
        if a.pcmd == 'env-build':
            return j(post('/v1/portable', dict(env_build=dict(tag=a.tag, pool=a.pool))))
        if a.pcmd == 'sync':
            return j(post('/v1/portable', dict(sync=a.name)))
        if a.pcmd == 'adopt':
            return j(post('/v1/portable', dict(backfill=list(a.pattern))))
        return j(post('/v1/portable', {}))


def console_main(argv=None):
    """Entry point of the `xctl` command; `main()` itself keeps raising for library callers."""
    from ..user_errors import run_guarded
    return run_guarded(main, sys.argv[1:] if argv is None else argv, wants_json=lambda a: '--json' in a)


if __name__ == '__main__':
    main()
