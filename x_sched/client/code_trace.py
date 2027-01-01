"""Which files of a project a command uses: its scripts, the modules that they import, and the files that they name."""
import hashlib
import os
import re
import sys

from . import code_files



_OUTPUT_FLAG = re.compile(r'^-o$|^--?([a-z]+[-_])*(save|dump)s?([-_]|$)|'                         # `--save-config`, but not `--log-config`
                          r'^--?(?!.*(config|cfg|conf|settings|template|schema)$)([a-z]+[-_])*(out|output|log|result|metric|report|pred|prediction)s?([-_]|$)')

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
        return code_files._norm_code_rel(os.path.relpath(ap, root_abs))
    except ValueError:
        return None


def _file_args(node, env, file_abs):
    """(paths that an expression probably reads, paths that it probably writes).

    Reads: `open('a.json')`, `Path('a.txt').read_text()`, `read_csv('a.csv')`, 'conf/a.yaml', or the default in
    `add_argument('--config', default='a.json')`. Writes: `open('a.txt', 'w')`, `to_csv('a.csv')`, `torch.save(x, 'a.json')`."""
    import ast
    if isinstance(node, ast.Constant):                       # not JSON, which may be a result
        return [node.value] if isinstance(node.value, str) and node.value.lower().endswith(code_files._SETTINGS_EXT[:-1]) else [], []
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
        elif rel and not code_files._not_code(rel):
            if rel not in broken_sys_dirs:
                broken_sys_dirs.append(rel)

    extra_files, written, imports = {}, set(), []

    def reads(path, results=_CODE_STATIC_SKIP_DIRS - {'data'}, data=('data',)):
        full = os.path.join(start or root_abs, path)
        rel = _in_root_rel(full, root_abs) if path.lower().endswith(_CODE_STATIC_EXT + code_files._SETTINGS_EXT) and os.path.isfile(full) else None
        if rel:
            dirs = set(rel.lower().split('/')[:-1])
            why = code_files._not_code(rel) or (code_files.LIKE_RESULT if dirs & set(results) else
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
                if isinstance(val, str) and (os.path.isabs(val) or val.lower().endswith(code_files._SETTINGS_EXT[:-1])):          # else it may be a result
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
                    for f in code_files._files_below(conf) if rel else code_files._project_files(conf) if rel == '' else ():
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
                    if not rel or code_files._not_code(rel):
                        continue
                    if rel not in found:
                        found.append(rel)
                    # Also include parent __init__.py files for package modules.
                    cur_d = os.path.dirname(target)
                    while cur_d.startswith(sd) and len(cur_d) >= len(sd):
                        init_f = os.path.join(cur_d, '__init__.py')
                        if os.path.isfile(init_f):
                            irel = _in_root_rel(init_f, root_abs)
                            if irel and not code_files._not_code(irel) and irel not in found:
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
                and not code_files._CODE_CACHE.search((rel_d + '/' + x + '/').lstrip('/'))
            )
            for f in sorted(fs):
                if not f.endswith('.py'):
                    continue
                scanned += 1
                if scanned > max_files:
                    return mod_map
                rf = _in_root_rel(os.path.join(d, f), root_abs)
                if not rf or code_files._not_code(rf):
                    continue
                if f == '__init__.py':
                    mname = os.path.basename(d)
                else:
                    mname = f[:-3]
                if mname and mname not in mod_map:
                    mod_map[mname] = rf
    return mod_map


def _path_covered_by(rel, declared_code):
    r = code_files._norm_code_rel(rel)
    if not r:
        return True
    for raw in declared_code or ():
        if os.path.normpath(str(raw)) == '.':
            return True
        c = code_files._norm_code_rel(raw)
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
        kind = 'scripts' if low.endswith(('.py', '.sh')) else 'settings' if low.endswith(code_files._SETTINGS_EXT) else 'data'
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
            cache[key] = code_files._ignored_by_git(root_abs, key[1:])
        return cache[key]

    def enqueue(rel):
        nr = code_files._norm_code_rel(rel)
        if not nr or code_files._not_code(nr) or not os.path.isfile(os.path.join(root_abs, nr)):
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
        nr = code_files._norm_code_rel(raw)
        if not nr or code_files._not_code(nr):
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
    read.update({f: code_files.WRITTEN for f in written & read.keys() if not read[f]})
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


def check_code_imports(specs, root=None):
    """Check job specs for local imports that cannot be found; return structured warnings."""
    from ..kernel.schema import header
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
                ds[:] = [x for x in ds if not code_files._CODE_CACHE.search(os.path.relpath(os.path.join(d, x), root) + '/')]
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
