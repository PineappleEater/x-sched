#!/usr/bin/env python3
"""xkernel CLI（兼容 v3 xpool.py 子命令与参数）。连接：XK_HUB（默认 http://127.0.0.1:18800）、XK_ID（默认 admin）、
XK_KEY_FILE（默认 ~/.xkernel/keys/admin.key）。提交者自报身份：XP_ACTOR 环境变量或 --why。

  submit  --name N (--script F | --cmd C) [v3 参数…] [--array N --item-proto stdin|env --fairness-group G --privacy restricted --pools a,b]
          --kind train-small|train-large|eval|llm-serve|cpu|api（或脚本头 # kind=，必填）[--packed K --pack-rng per-run|init-only --ckpts N
          --workers N --concurrency N --perf-receipt 收据 | --<规则>-exempt 理由]（闸门规则见 tools/scripts/perf_gate.py KIND_RULES）
          [--halving group:metric:min|max:rungs:keep[:min_members[:timeout_x]]]（逐轮淘汰，见 tools/scripts/halving.py）
  import-v3 --db <v3 state.db> --blobs <dir> [--dry-run]   一次性导入 v3 的 PENDING/BLOCKED_DAG 队列（幂等）
  plan FILE.json | status | list | show N | why N | eta [族前缀] | cancel N | retry N [--cascade] | set-priority N P | set-gpu N GIB | set-ram N GIB | family list|hold|resume|colab-reset [FAMILY]
  gpu-access HOST IDX STATE [--evict now --confirmed] | max-cards HOST N | backlog add … | backlog list | advice
  stage register ID PATH --pool P [--privacy restricted --whitelist a,b] | stage copy ID --to POOL [--from POOL] | stage unregister ID [--pool P]
  portable status | rollout PREFIX…|all|none | revert PREFIX | env-register TAG PATH --pool P | env-build TAG --pool P | sync NAME | adopt PREFIX…
          （11-20 可移植作业：检查点/中间产物/环境由 hub 经 hub-host 中转搬运；钉子只认 pin_policy 枚举，data_local_only 已退役；
            adopt 回溯登记 done 作业的产物并 add-only 回 home，home 已有文件绝不覆盖）"""
import argparse, base64, gzip, hashlib, io, json, os, re, sys, tarfile, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import Client, tree_sha256


def client():
    key = open(os.path.expanduser(os.environ.get('XK_KEY_FILE', '~/.xkernel/keys/admin.key')), 'rb').read().strip()
    return Client(os.environ.get('XK_HUB', 'http://127.0.0.1:18800'), os.environ.get('XK_ID', 'admin'), key)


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
            raise SystemExit(f"无法自动推断数据池，请显式指定 --pool（已知池：{sorted(known)}）")
    elif raw in host_pool:
        raw = host_pool[raw]
    if host_pool and not getattr(a, 'allow_unknown_pool', False) and raw not in known:
        close = difflib.get_close_matches(raw, sorted(known), n=1, cutoff=0.5)
        hint = f"（若是笔误，可能想写 {close[0]}）" if close else ''
        print(f"提示：'{raw}' 不在在线主机的本机池里{hint}；交给 hub 按完整池表校验。", file=sys.stderr)
    return raw



# ---------------------------------------------------------------- 代码随作业下发（2026-11-18 用户：多机不再靠 rsync 同步代码）
CODE_MAX_FILE = 20 * 2**20          # 单文件 >20 MiB 视为数据，不随作业打包（仍按 needs_files 检查目标机是否已有）
CODE_MAX_TOTAL = 64 * 2**20
CODE_DENY = re.compile(r'(^|/)(tests?|sealed[^/]*|private|keys|\.ssh|\.git|__pycache__|\.venv[^/]*|venv[^/]*)(/|$)|'
                       r'(^|/)\.env|token|credential|id_ed25519|mimic|'
                       r'\.(pt|pth|ckpt|safetensors|bin|npy|npz|h5|parquet|tar|zst|zip|gz|mp4|mov|avi|mkv|wav|db|sqlite|sqlite3|pkl|pickle)$', re.I)
GIT_DIFF_ALLOW_EXT = ('.py', '.sh', '.json', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.txt', '.sql', '.c', '.cc', '.cpp', '.cu', '.h', '.hpp', '.mjs', '.js')


def git_snapshot_info(root):
    """Capture current Git HEAD commit and uncommitted small code/config diff archive (git_commit, diff_sha, diff_bytes)."""
    import subprocess
    if os.environ.get('XK_NO_GIT_SHIP'):
        return '', None, None
    try:
        r = subprocess.run(['git', '-C', root, 'rev-parse', '--verify', 'HEAD'],
                           capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return '', None, None
        commit = r.stdout.strip()
        if not re.fullmatch(r'[0-9a-f]{40}', commit):
            return '', None, None
        st = subprocess.run(['git', '-C', root, 'status', '--porcelain', '-z', '-unormal'],
                            capture_output=True, timeout=10)
        dirty = []
        if st.returncode == 0 and st.stdout:
            entries = st.stdout.split(b'\x00')
            i = 0
            while i < len(entries):
                ent = entries[i]
                i += 1
                if len(ent) < 4:
                    continue
                xy = ent[:2].decode('ascii', errors='ignore')
                rel = ent[3:].decode('utf-8', errors='surrogateescape')
                if 'R' in xy or 'C' in xy:
                    if i < len(entries):
                        rel = entries[i].decode('utf-8', errors='surrogateescape')
                        i += 1
                if 'D' in xy or not rel or CODE_DENY.search(rel):
                    continue
                if not rel.endswith(GIT_DIFF_ALLOW_EXT):
                    continue
                fp = os.path.join(root, rel)
                if os.path.isfile(fp) and os.path.getsize(fp) <= 2 * 2**20:
                    dirty.append(rel)
        if not dirty or len(dirty) > 256:
            return commit, None, None
        dsha, ddata = pack_code(dirty, root)
        return commit, dsha, ddata
    except Exception:  # noqa: BLE001
        return '', None, None


def _norm_code_rel(rel: str) -> str | None:
    """规范化代码快照内的相对路径；绝对路径、含 '..' 越界或空路径一律返回 None（防 unsafe path）。"""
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


def pack_code(paths, root):
    """作业代码快照：paths（相对 root 的文件或目录）→ (sha256, 字节)。确定性 tar.gz（排序、mtime=0、uid=0），跳过数据/敏感路径。"""
    root_abs = os.path.abspath(root)
    files = []
    for raw_rel in paths:
        rel = _norm_code_rel(raw_rel)
        if not rel:
            continue
        p = os.path.join(root_abs, rel)
        if os.path.isdir(p):
            for d, ds, fs in os.walk(p):
                rel_d = _norm_code_rel(os.path.relpath(d, root_abs))
                if rel_d is None and os.path.abspath(d) != root_abs:
                    ds[:] = []
                    continue
                ds[:] = sorted(x for x in ds if _norm_code_rel(os.path.relpath(os.path.join(d, x), root_abs))
                               and not CODE_DENY.search(os.path.relpath(os.path.join(d, x), root_abs).replace('\\', '/') + '/'))
                for f in sorted(fs):
                    rf = _norm_code_rel(os.path.relpath(os.path.join(d, f), root_abs))
                    if rf:
                        files.append(rf)
        elif os.path.isfile(p):
            files.append(rel)
    files = sorted({f for f in files if not CODE_DENY.search(f) and os.path.getsize(os.path.join(root_abs, f)) <= CODE_MAX_FILE})
    if not files:
        return None, None
    buf = io.BytesIO()
    with gzip.GzipFile(filename='', mode='wb', fileobj=buf, compresslevel=6, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w') as tf:
            for f in files:
                ti = tf.gettarinfo(os.path.join(root_abs, f), arcname=f)
                ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 0, 0, 0, '', ''
                ti.pax_headers = {}
                with open(os.path.join(root_abs, f), 'rb') as fh:
                    tf.addfile(ti, fh)
    data = buf.getvalue()
    if len(data) > CODE_MAX_TOTAL:
        raise SystemExit(f'代码快照 {len(data) / 2**20:.0f} MiB 超过 {CODE_MAX_TOTAL / 2**20:.0f} MiB：把 # code= / # needs_files= 收窄到代码目录')
    return hashlib.sha256(data).hexdigest(), data


_CODE_STATIC_EXT = ('.md', '.json', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.txt', '.csv')
_CODE_STATIC_SKIP_DIRS = frozenset({
    'outputs', 'output', 'runs', 'results', 'logs', '_scratch', 'scratch',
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
    """静态求值常见 Python 路径表达式（Path(__file__).resolve().parents[k] / 'sub'、os.path.join/dirname、列表拼接）。"""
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


def _inspect_py_ast(file_abs, root_abs):
    """解析单个 .py 的 sys.path 兄弟目录、静态文本/协议文件引用及全部 import 语句。"""
    import ast
    try:
        with open(file_abs, encoding='utf-8', errors='replace') as fh:
            tree = ast.parse(fh.read(), filename=file_abs)
    except (OSError, SyntaxError, ValueError):
        return dict(sys_dirs=[], broken_sys_dirs=[], extra_files=[], imports=[])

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
        if not sp or not os.path.isabs(sp):
            continue
        rel = _in_root_rel(sp, root_abs)
        if rel is None:
            continue
        ap = os.path.abspath(sp)
        if os.path.isdir(ap):
            if ap not in sys_dirs:
                sys_dirs.append(ap)
        elif rel and not CODE_DENY.search(rel):
            if rel not in broken_sys_dirs:
                broken_sys_dirs.append(rel)

    extra_files = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                if al.name:
                    imports.append((0, al.name, ()))
        elif isinstance(node, ast.ImportFrom):
            imports.append((int(node.level or 0), node.module or '', tuple(al.name for al in node.names if al.name and al.name != '*')))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            val = _ast_eval_path(node, env, file_abs)
            if isinstance(val, str) and os.path.isabs(val) and os.path.isfile(val):
                rel = _in_root_rel(val, root_abs)
                if (rel and not rel.startswith('tools/') and not CODE_DENY.search(rel)
                        and rel.lower().endswith(_CODE_STATIC_EXT)
                        and not (set(rel.lower().split('/')[:-1]) & _CODE_STATIC_SKIP_DIRS)):
                    try:
                        if os.path.getsize(val) <= _CODE_STATIC_MAX_BYTES and rel not in extra_files:
                            extra_files.append(rel)
                    except OSError:
                        pass
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'join':
            val = _ast_eval_path(node, env, file_abs)
            if isinstance(val, str) and os.path.isabs(val) and os.path.isfile(val):
                rel = _in_root_rel(val, root_abs)
                if (rel and not rel.startswith('tools/') and not CODE_DENY.search(rel)
                        and rel.lower().endswith(_CODE_STATIC_EXT)
                        and not (set(rel.lower().split('/')[:-1]) & _CODE_STATIC_SKIP_DIRS)):
                    try:
                        if os.path.getsize(val) <= _CODE_STATIC_MAX_BYTES and rel not in extra_files:
                            extra_files.append(rel)
                    except OSError:
                        pass

    return dict(sys_dirs=sys_dirs, broken_sys_dirs=broken_sys_dirs, extra_files=extra_files, imports=imports)


def _resolve_mod_in_dirs(mod_name, names, search_dirs, root_abs):
    """按 search_dirs 解析模块路径，返回 (resolved_rels, in_tools_bool)。"""
    parts = [p for p in str(mod_name or '').split('.') if p]
    if not parts and not names:
        return [], False
    found, in_tools = [], False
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
                    if not rel or CODE_DENY.search(rel):
                        continue
                    if rel.startswith('tools/'):
                        in_tools = True
                        hit_here = True
                        continue
                    if rel not in found:
                        found.append(rel)
                    # 若命中包内模块，顺带收集各级 __init__.py
                    cur_d = os.path.dirname(target)
                    while cur_d.startswith(sd) and len(cur_d) >= len(sd):
                        init_f = os.path.join(cur_d, '__init__.py')
                        if os.path.isfile(init_f):
                            irel = _in_root_rel(init_f, root_abs)
                            if irel and not irel.startswith('tools/') and not CODE_DENY.search(irel) and irel not in found:
                                found.append(irel)
                        if cur_d == sd:
                            break
                        cur_d = os.path.dirname(cur_d)
                    hit_here = True
        if hit_here and (found or in_tools):
            break
    return found, in_tools


def _index_local_modules(seed_rels, root_abs, max_files=2000):
    """扫描入口所属 topic 子树里的 .py 模块名 -> 相对路径（用于识别解析不了的本地 import，绝不误报第三方包）。"""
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
                and not CODE_DENY.search((rel_d + '/' + x + '/').lstrip('/'))
            )
            for f in sorted(fs):
                if not f.endswith('.py'):
                    continue
                scanned += 1
                if scanned > max_files:
                    return mod_map
                rf = _in_root_rel(os.path.join(d, f), root_abs)
                if not rf or rf.startswith('tools/') or CODE_DENY.search(rf):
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
        c = _norm_code_rel(raw)
        if not c:
            continue
        if r == c or r.startswith(c + '/'):
            return True
    return False


def analyze_code_imports(script, root, declared_code=None, max_files=256):
    """SF-20261203-2036-bae3：用 AST 递归解析入口及同目录模块的 import 与 sys.path 兄弟目录模块（含静态协议/配置小文件）；
    返回 dict(paths=[...], unresolved=[dict(src, module, candidate, hint), ...])。"""
    root_abs = os.path.abspath(root or os.getcwd())
    out = set()
    queue = []
    seen_py = set()
    seed_rels = []

    def _enqueue_py(rel):
        nr = _norm_code_rel(rel)
        if not nr or nr.startswith('tools/') or CODE_DENY.search(nr):
            return
        fp = os.path.join(root_abs, nr)
        if not os.path.isfile(fp):
            return
        out.add(nr)
        if nr.endswith('.py') and nr not in seen_py and len(seen_py) < max_files:
            seen_py.add(nr)
            queue.append(nr)

    for tok in re.findall(r'[\w./-]+\.(?:py|sh)\b', script or ''):
        tok = tok.lstrip('./')
        p = os.path.join(root_abs, tok)
        if tok and not tok.startswith(('tools/', '/')) and os.path.isfile(p):     # tools/ 由节点同步脚本管，不自动带
            nr = _norm_code_rel(tok)
            if not nr or CODE_DENY.search(nr):
                continue
            seed_rels.append(nr)
            out.add(nr)
            if nr.endswith('.py'):
                _enqueue_py(nr)
            d = os.path.dirname(nr)
            try:
                for f in sorted(os.listdir(os.path.dirname(p))):
                    if f.endswith('.py'):
                        _enqueue_py(os.path.join(d, f) if d else f)
            except OSError:
                pass

    if declared_code:
        for raw in declared_code:
            nr = _norm_code_rel(raw)
            if not nr or nr.startswith('tools/') or CODE_DENY.search(nr):
                continue
            fp = os.path.join(root_abs, nr)
            if os.path.isfile(fp) and nr.endswith('.py'):
                seed_rels.append(nr)
                _enqueue_py(nr)
            elif os.path.isdir(fp):
                for f in sorted(os.listdir(fp)):
                    if f.endswith('.py'):
                        seed_rels.append(nr + '/' + f)
                        _enqueue_py(nr + '/' + f)

    unresolved_raw = []
    broken_sys = []
    resolved_edges = []  # (src_rel, mod_name, target_rel)
    qi = 0
    while qi < len(queue):
        cur_rel = queue[qi]
        qi += 1
        cur_abs = os.path.join(root_abs, cur_rel)
        cur_dir = os.path.dirname(cur_abs)
        info = _inspect_py_ast(cur_abs, root_abs)
        for bd in info['broken_sys_dirs']:
            broken_sys.append((cur_rel, bd))
        for ef in info['extra_files']:
            out.add(ef)
            resolved_edges.append((cur_rel, os.path.basename(ef), ef))
        search_dirs = [cur_dir] + [d for d in info['sys_dirs'] if d != cur_dir]
        if root_abs not in search_dirs:
            search_dirs.append(root_abs)
        for level, mod, names in info['imports']:
            if level > 0:
                base = cur_dir
                for _ in range(level - 1):
                    base = os.path.dirname(base)
                if _in_root_rel(base, root_abs) is None:
                    unresolved_raw.append((cur_rel, '.' * level + mod, 'relative'))
                    continue
                rels, in_tools = _resolve_mod_in_dirs(mod, names, [base], root_abs)
                if rels:
                    for r in rels:
                        _enqueue_py(r)
                        resolved_edges.append((cur_rel, '.' * level + (mod or (names[0] if names else '')), r))
                elif not in_tools:
                    unresolved_raw.append((cur_rel, '.' * level + (mod or (names[0] if names else '')), 'relative'))
            else:
                top = (mod or '').split('.')[0]
                if not top or top in _STDLIB_NAMES:
                    continue
                rels, in_tools = _resolve_mod_in_dirs(mod, names, search_dirs, root_abs)
                if rels:
                    for r in rels:
                        _enqueue_py(r)
                        resolved_edges.append((cur_rel, mod, r))
                elif not in_tools:
                    unresolved_raw.append((cur_rel, mod, 'abs'))

    warnings = []
    seen_warn = set()
    # 1) 显式 # code= 漏了 AST 解析出的本地依赖模块/协议文件
    if declared_code:
        for src_rel, mod_name, tgt_rel in resolved_edges:
            if not _path_covered_by(tgt_rel, declared_code):
                key = ('missing_in_code', tgt_rel)
                if key not in seen_warn:
                    seen_warn.add(key)
                    warnings.append(dict(
                        src=src_rel, module=mod_name, candidate=tgt_rel,
                        hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} 引用了本地文件 {tgt_rel}（{mod_name}），但未包含在 # code= 中，请补 # code={tgt_rel}",
                    ))

    # 2) sys.path.insert 指向工作区内不存在的目录（多半路径拼写错误）
    for src_rel, bd in broken_sys:
        key = ('broken_sys', bd)
        if key not in seen_warn:
            seen_warn.add(key)
            warnings.append(dict(
                src=src_rel, module=bd, candidate=bd,
                hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} 的 sys.path 指向工作区内不存在的目录 {bd}，请核对路径或补 # code=",
            ))

    # 3) 相对导入解析失败，或未解析的绝对导入命中本地 topic 目录中的工作区模块（不误报第三方 pip 包）
    local_mod_index = None
    for src_rel, mod_name, kind in unresolved_raw:
        if kind == 'relative':
            key = ('rel', src_rel, mod_name)
            if key not in seen_warn:
                seen_warn.add(key)
                warnings.append(dict(
                    src=src_rel, module=mod_name, candidate='',
                    hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} 的相对导入 '{mod_name}' 在工作区无法解析，跨机可能报 IMPORT_ERR，请核对或补 # code=",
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
                warnings.append(dict(
                    src=src_rel, module=mod_name, candidate=cand,
                    hint=f"LINT_CODE_IMPORT_UNRESOLVED: {src_rel} 导入 '{mod_name}' 未能经静态 sys.path 自动打包（工作区发现 {cand}），请补 # code={cand}",
                ))

    return dict(paths=sorted(out), unresolved=warnings)


def auto_code(script, root):
    """没声明 # code= / # needs_files= 时：AST 递归解析入口及同目录 .py 的 import、sys.path 兄弟目录模块与静态协议/配置小文件。"""
    return analyze_code_imports(script, root)['paths']


def check_code_imports(specs, root=None):
    """提交/plan 校验前检查每个作业是否有未能自动解析或漏在 # code= 外的本地 import，返回结构化警告列表。"""
    from schema import header
    root_abs = os.path.abspath(root or os.environ.get('XK_CODE_ROOT') or os.getcwd())
    warns = []
    for sp in specs:
        name = sp.get('name') or '?'
        script = sp.get('script') or ''
        h = header(script)
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        decl = h.get('code') or h.get('needs_files') or None
        if isinstance(decl, str):
            decl = [x.strip() for x in decl.split(',') if x.strip()]
        res = analyze_code_imports(script, root_abs, declared_code=decl)
        for u in res['unresolved']:
            warns.append(dict(u, job=name, hint=f"{name}: {u['hint']}"))
    return warns


def _uses_perf_kit(script, paths, root):
    """2026-11-23：作业脚本或其打包的本地 .py 引用了 perf_kit 时，自动随代码快照携带 tools/perf_kit（避免跨机缺模块）。"""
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
                ds[:] = [x for x in ds if not CODE_DENY.search(os.path.relpath(os.path.join(d, x), root) + '/')]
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


def ship_code(specs, root=None):
    """Attach Git HEAD commit + uncommitted diff (git_commit / git_diff_sha), plus # code= tarball fallback."""
    from schema import header
    root = root or os.environ.get('XK_CODE_ROOT') or os.getcwd()
    if os.environ.get('XK_NO_CODE_SHIP'):
        return specs
    has_perf_kit = os.path.isdir(os.path.join(root, 'tools', 'perf_kit'))
    sent = set()
    packed = {}
    g_commit, g_diff_sha, g_diff_data = git_snapshot_info(root)
    if g_diff_sha and g_diff_data:
        post('/v1/code', dict(sha=g_diff_sha, data=base64.b64encode(g_diff_data).decode()))
        sent.add(g_diff_sha)
    for sp in specs:
        script = sp.get('script') or ''
        h = header(script)
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        hdr_out = sp.setdefault('header', {})
        if g_commit and not h.get('git_commit'):
            hdr_out['git_commit'] = g_commit
            if g_diff_sha and not h.get('git_diff_sha'):
                hdr_out['git_diff_sha'] = g_diff_sha
        paths = list(h.get('code') or h.get('needs_files') or auto_code(script, root))
        if has_perf_kit and 'tools/perf_kit' not in paths and _uses_perf_kit(script, paths, root):
            paths.append('tools/perf_kit')
        if not paths or h.get('code_sha'):
            continue
        pkey = tuple(sorted({str(p).strip().strip('/') for p in paths if str(p).strip().strip('/')}))
        if pkey not in packed:
            packed[pkey] = pack_code(paths, root)
        sha, data = packed[pkey]
        if not sha:
            continue
        if sha not in sent:
            post('/v1/code', dict(sha=sha, data=base64.b64encode(data).decode()))
            sent.add(sha)
        hdr_out['code_sha'] = sha
        hdr_out['code'] = paths
    return specs

PLAN_META_KEYS = ('issuer', 'watch_eta', 'on_timeout')
GATE_FLAGS = ('kind', 'kind_exempt', 'packed', 'pack_rng', 'pack_exempt', 'ckpts', 'parent_ckpts', 'ckpt_exempt', 'workers',
              'concurrency', 'concurrency_exempt', 'perf_receipt', 'perf_exempt', 'perf_probe', 'vram_exempt', 'probe_exempt',
              'perf_lint_exempt', 'stream_predictions')       # 与 perf_gate.GATE_KEYS 一致（测试核对）


def _gate_mod(name):
    import importlib
    if name in sys.modules:
        return sys.modules[name]
    try:
        return importlib.import_module(f'x_sched.gates.{name}')
    except ImportError:
        pass
    parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for sub in (('gates',), ('scripts',), ('scripts', 'xpool_pkg')):
        sdir = os.path.join(parent, *sub)
        if os.path.isfile(os.path.join(sdir, f'{name}.py')):
            if sdir not in sys.path:
                sys.path.insert(0, sdir)
            return importlib.import_module(name)
    raise ImportError(f'cannot locate gate module: {name}')


def _cluster_mod():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import cluster
        return cluster
    except ImportError:
        return None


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
    """性能闸门（用户 11-19：“必须写死，以后效率永远是第一位”“一个进程打包训练 8–16 个 run 必须用”；规则 executor-rules §1.9，
    实现 tools/scripts/perf_gate.py）：每个作业要 # kind= 并过该类规则；一次提交 GPU 作业合计 ≥15 GPU·h（同卡在池的也算）
    要 # perf_receipt=；各 *_exempt= 放行但记日志并告警。通过后 spec['kind'] / header 带上 kind。"""
    from schema import header
    perf_gate = _gate_mod('perf_gate')
    hs = perf_gate.merged_headers(specs, header)
    root = os.environ.get('XK_CODE_ROOT') or os.getcwd()
    _cl = _cluster_mod()
    mode = _cl.perf_gate_mode() if _cl else 'enforce'
    if mode == 'off':
        for sp, h in zip(specs, hs):
            if h.get('kind'):
                sp['kind'] = h['kind']
                sp.setdefault('header', {})['kind'] = h['kind']
        _attach_receipt_busy(specs, hs, perf_gate, root)
        return 'off'
    gpu_h, cards, prior = sum(perf_gate.job_gpu_h(h) for h in hs), {h.get('card') for h in hs} - {'', None}, 0.0
    tasks, free_cards = None, None
    if gpu_h > 0:                                # 11-21：同卡累计卡时 + 同卡同族探针计数 + 空卡弹性拆包计数
        try:
            snap = get('/v1/snapshot')
            tasks = snap.get('tasks')
            busy_slots = {a.get('slot') for a in (snap.get('attempts') or {}).values()
                          if a.get('state') in ('starting', 'running') and a.get('slot')}
            free_cards = sum(1 for sid, s in (snap.get('slots') or {}).items()
                             if s.get('state') == 'up' and sid not in busy_slots and float(s.get('vram') or 0) >= 8.0)
        except (Exception, SystemExit):          # noqa: BLE001  hub 不通时提交本身也会失败，这里不另报
            tasks, free_cards = None, None
    if 0 < gpu_h < perf_gate.GATE_GPU_H and cards and tasks is not None:
        prior = perf_gate.prior_card_gpu_h(tasks, cards)
    import inspect
    params = inspect.signature(perf_gate.enforce).parameters

    def _run_enforce():
        if 'free_cards' in params:
            return perf_gate.enforce(specs, header, root, extra, prior, dry=dry, tasks=tasks, free_cards=free_cards)
        if 'tasks' in params:
            return perf_gate.enforce(specs, header, root, extra, prior, dry=dry, tasks=tasks)
        if 'dry' in params:      # 11-20：兼容尚未升级的 perf_gate（另一工作流部署）
            return perf_gate.enforce(specs, header, root, extra, prior, dry=dry)
        if not dry:
            return perf_gate.enforce(specs, header, root, extra, prior)
        verdict, _, detail = perf_gate.evaluate(specs, header, root, extra, prior)
        if verdict == 'reject':
            raise SystemExit(detail)
        return verdict

    if mode == 'warn':
        try:
            res = _run_enforce()
            _attach_receipt_busy(specs, hs, perf_gate, root)
            return res
        except SystemExit as e:
            for sp, h in zip(specs, hs):
                if h.get('kind'):
                    sp['kind'] = h['kind']
                    sp.setdefault('header', {})['kind'] = h['kind']
            _attach_receipt_busy(specs, hs, perf_gate, root)
            sys.stderr.write(f"[perf_gate warn] {e}\n")
            return 'warn'
    res = _run_enforce()
    _attach_receipt_busy(specs, hs, perf_gate, root)
    return res


def pin_policy():
    return _gate_mod('pin_policy')


def pin_check(specs):
    """11-20 钉子准入（与 hub 同一份 tools/scripts/xpool_pkg/pin_policy.py）：硬钉（pools= / pin=hard / machines= 带理由）要
    pin_reason 枚举；data_local_only 已退役——改声明 # needs= / # outputs= / # env=，调度器搬检查点、数据和环境。
    huge_data 的 ≥300 GB 核对在 hub（只有 hub 知道标签大小）。"""
    from schema import header
    pp, bad = pin_policy(), []
    for sp in specs:
        h = header(sp.get('script') or '')
        h.update({k: v for k, v in (sp.get('header') or {}).items() if v is not None})
        reason = str(h.get('pin_reason') or '').strip()
        pinned = bool(h.get('pools')) or (bool(h.get('machines')) and not h.get('anywhere')) or str(h.get('exclusive_gpu')) == '1'
        hard = bool(h.get('pools')) or (bool(h.get('machines')) and not h.get('anywhere')
                                        and (str(h.get('pin') or '').lower() in ('hard', 'compliance') or bool(reason)))
        why = pp.admit(reason, hard=hard)
        why = why if pinned else [w for w in why if w.startswith('PIN_REASON_RETIRED')]
        bad += [f"{sp['name']}: {w}" for w in why]
    if bad:
        raise SystemExit('钉子准入拒收（tools/scripts/xpool_pkg/pin_policy.py）：\n' + '\n'.join(bad[:20]) +
                         (f'\n… 另有 {len(bad) - 20} 条' if len(bad) > 20 else ''))


def submit_args(p):
    p.add_argument('--name', required=True)
    p.add_argument('--script')
    p.add_argument('--cmd')
    for k in ('--card', '--line', '--needs', '--machines', '--after', '--why', '--pin-reason', '--probe', '--util-waiver',
              '--item-proto', '--fairness-group', '--privacy', '--pools', '--requires-cap', '--outputs', '--code', '--needs-files',
              '--halving', '--issuer', '--watch-eta', '--on-timeout') + tuple('--' + g.replace('_', '-') for g in GATE_FLAGS):
        p.add_argument(k)
    for k in ('--priority', '--cpu', '--cpu-max', '--max-retries', '--array', '--max-workers', '--smoked'):
        p.add_argument(k, type=int)
    for k in ('--gpu-gib', '--est-h', '--host-mem-gib', '--smoke-util', '--sm'):
        p.add_argument(k, type=float)
    for k in ('--anywhere', '--resumable', '--filler', '--exclusive-gpu', '--auto-promote'):
        p.add_argument(k, action='store_true')


def spec_from_args(a, filler=False):
    """v3 参数 → 提交规格。--machines 是硬白名单（加 --anywhere 才降为软偏好；声明 requires_cap=colab 时自动加上 Colab）；
    有 --after 且未 --anywhere 时跟前置作业在同一存储池跑；--probe/--smoke-util/--util-waiver 接受但忽略（宿主机收据代替）。"""
    if bool(a.script) == bool(a.cmd):
        raise SystemExit('submit: give exactly one of --script / --cmd')
    script = open(a.script).read() if a.script else f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{a.cmd}\n'
    h = dict(gpu_gib=a.gpu_gib, cpu=a.cpu, priority=a.priority, line=a.line, card=a.card, est_h=a.est_h, host_mem_gib=a.host_mem_gib,
             max_retries=a.max_retries, why=a.why, pin_reason=a.pin_reason, items=a.array, item_proto=a.item_proto,
             fairness_group=a.fairness_group, privacy=a.privacy, max_workers=a.max_workers, sm=a.sm)
    for k in ('needs', 'machines', 'after', 'pools', 'requires_cap', 'outputs', 'code', 'needs_files'):
        v = getattr(a, k, None)
        if v is not None:
            vals = [x.strip() for x in v.split(',') if x.strip()]
            if k == 'pools':
                from schema import norm_pools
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
        h['cpu'] = 2                       # 与 v3 节点一致：GPU 作业未写 cpu= 时按 2 核
    if getattr(a, 'halving', None):
        h['halving'] = halving_spec(a.halving, 'submit')
    if getattr(a, 'issuer', None):
        h['issuer'] = a.issuer
    return dict(name=a.name, script=script, header={k: v for k, v in h.items() if v is not None})


def stamp_provenance(specs, explicit_issuer=None, env=None):
    """Auto-attach immutable provenance fields (issuer_session/issuer_label/submitted_via) without rejecting."""
    import provenance as _prov
    first_actor = None
    for sp in specs:
        h = sp.setdefault('header', {})
        sh = {}
        try:
            sh = header(sp.get('script') or '')
        except Exception:  # noqa: BLE001
            sh = {}
        explicit = explicit_issuer or h.pop('issuer', None) or sh.get('issuer')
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
    """11-20 逐轮淘汰声明 → 规范串（不合法当场报错，不等 hub 拒收）。"""
    halving = _gate_mod('halving')
    try:
        return halving.canon(halving.parse(v))
    except ValueError as e:
        raise SystemExit(f'{where}: {e}')


def plan_halving(raw):
    """计划顶层 "halving"（对象或 group:metric:… 串）对全部作业生效；作业里 "halving": false 退出（如汇总作业），写对象/串则覆盖。
    v3 normalize 不认这个字段：先摘掉，返回按展开后作业顺序的声明列表（expand_folds 展开的作业继承同一声明）。"""
    top, dflt, out = raw.pop('halving', None), raw.get('defaults') or {}, []
    for j in raw.get('jobs') or []:
        v = j.pop('halving', top) if isinstance(j, dict) else top
        folds = j.get('expand_folds', dflt.get('expand_folds')) if isinstance(j, dict) else None
        out += [halving_spec(v, 'plan') if v not in (None, False, '', 0) else None] * len(folds or [None])
    return out


def plan_specs(path):
    """v3 计划 JSON：{version, name, line, card, retry:{max_attempts}, jobs:[{name, cmd|script, est_h, gpu_gib, after, …}]}。"""
    with open(path) as f:
        plan = json.load(f)
    retries = (plan.get('retry') or {}).get('max_attempts')
    out = []
    for j in plan['jobs']:
        script = open(j['script']).read() if j.get('script') else f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{j["cmd"]}\n'
        h = {k: j[k] for k in ('gpu_gib', 'cpu', 'priority', 'est_h', 'host_mem_gib', 'card', 'line', 'why', 'pin_reason') if j.get(k) is not None}
        h.setdefault('line', plan.get('line'))
        h.setdefault('card', plan.get('card'))
        for k in ('after', 'needs', 'machines', 'pools'):
            if j.get(k):
                vals = j[k] if isinstance(j[k], list) else [x.strip() for x in str(j[k]).split(',') if x.strip()]
                if k == 'pools':
                    from schema import norm_pools
                    vals = norm_pools(vals)
                h[k] = vals
        for k in ('resumable', 'exclusive_gpu'):
            if j.get(k):
                h[k] = '1'
        if j.get('filler'):
            h['filler'] = 1
        if retries is not None:
            h['max_retries'] = max(0, int(retries) - 1)
        if h.get('gpu_gib') and 'cpu' not in h:
            h['cpu'] = 2
        out.append(dict(name=j['name'], script=script, header={k: v for k, v in h.items() if v is not None}))
    return out


V3_HEADER = ('gpu_gib', 'cpu', 'priority', 'line', 'card', 'est_h', 'est_s', 'host_mem_gib', 'after', 'needs', 'needs_files',
             'checkpoint_files', 'machines', 'max_retries', 'why', 'output_key', 'pin_reason', 'fairness_group',
             'pools', 'requires_cap', 'outputs', 'sm', 'issuer_session', 'issuer_label', 'submitted_via',
             'measured_estimates_exempt', 'outputs_verify_exempt')


def v3_plan_specs(path):
    """2026-11-18：用 v3 自己的 plans.normalize 展开计划（expand_folds、defaults、模板与 v3 完全一致），再映射成提交规格。
    xpool_plan.py validate/apply → xpool.py plan → 这里。metric gate 暂不支持：明确拒收，不静默丢弃。"""
    scripts = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts')
    sys.path.insert(0, scripts)
    from xpool_pkg.plans import normalize
    # 性能闸门字段（plan 顶层）由 perf_check 读；issuer/watch_eta/on_timeout 由 cmd_plan 读原始文件（SF-20261203-1942-36ef），不进 normalize
    raw = {k: v for k, v in json.load(open(path)).items() if k not in GATE_FLAGS and k not in PLAN_META_KEYS}
    hv = plan_halving(raw)
    plan = normalize(raw, os.path.dirname(os.path.abspath(path)))
    if len(hv) != len(plan['jobs']):
        raise SystemExit(f"plan: halving 声明 {len(hv)} 条与展开后作业 {len(plan['jobs'])} 个对不上（expand_folds 写在 defaults 之外？）")
    retries = (raw.get('retry') or {}).get('max_attempts')
    out = []
    for j in plan['jobs']:
        if j.get('gate'):
            raise SystemExit(f"plan: job {j['name']} uses a metric gate, not supported by xkernel yet; split it into a separate CPU job")
        if j.get('script'):
            sp = j['script'] if os.path.isabs(j['script']) else os.path.join(os.path.dirname(os.path.abspath(path)), j['script'])
            script = open(sp).read()
        else:
            script = f'#!/usr/bin/env bash\nset -e\ncd "$XP_WORK"\n{j["cmd"]}\n'
        h = {k: j[k] for k in V3_HEADER if j.get(k) not in (None, '', [])}
        for k in ('after', 'needs', 'needs_files', 'checkpoint_files', 'machines', 'pools', 'requires_cap', 'outputs'):
            if isinstance(h.get(k), str):
                h[k] = [x.strip() for x in h[k].split(',') if x.strip()]
        if h.get('pools'):
            from schema import norm_pools
            h['pools'] = norm_pools(h['pools'])
        for k in ('resumable', 'exclusive_gpu', 'anywhere'):
            if j.get(k) in (True, 1, '1', 'true'):
                h[k] = '1'
        if j.get('filler') in (True, 1, '1'):
            h['filler'] = 1
        if 'max_retries' not in h and retries is not None:
            h['max_retries'] = max(0, int(retries) - 1)
        if j.get('pin_mode', 'none') != 'none' and h.get('machines') and not h.get('pin_reason'):
            h['pin_reason'] = 'v3 plan pin_mode=' + j['pin_mode']
        if hv[len(out)]:
            h['halving'] = hv[len(out)]
        out.append(dict(name=j['name'], script=script, header=h))
    return out


def v3_specs(db, blobs, existing=()):
    """只读打开 v3 库，取 PENDING/BLOCKED_DAG 作业 → 提交规格。父作业：v3 已 DONE 视为满足；也在导入范围内的转成内部依赖；
    RUNNING/DISPATCHING 记为外部父（hub 只读轮询 v3 库）；其他状态（FAILED/CANCELLED/找不到）连同其后代都不导入。"""
    import sqlite3
    con = sqlite3.connect(f'file:{os.path.abspath(db)}?mode=ro', uri=True, timeout=60)
    con.row_factory = sqlite3.Row
    col = lambda t, names: next(c for c in (r[1] for r in con.execute(f'PRAGMA table_info({t})')) if c in names)
    jobs = {r['name']: dict(r) for r in con.execute('SELECT * FROM jobs')}
    kc = col('job_contracts', ('job_name', 'name', 'job'))
    legacy = {r[0]: json.loads(r[1] or '{}') for r in con.execute(f'SELECT {kc}, legacy_json FROM job_contracts')}
    pc, cc = col('dag_edges', ('parent', 'parent_name', 'parent_job')), col('dag_edges', ('child', 'child_name', 'child_job'))
    parents = {}
    for p, c in con.execute(f'SELECT {pc}, {cc} FROM dag_edges'):
        parents.setdefault(c, []).append(p)
    con.close()
    todo = {n for n, j in jobs.items() if j['state'] in ('PENDING', 'BLOCKED_DAG')}
    skipped = {n: 'already imported' for n in todo if n in existing}
    changed = True
    while changed:
        changed = False
        for n in sorted(todo - set(skipped)):
            for p in parents.get(n, []):
                st = (jobs.get(p) or {}).get('state')
                why = (f'parent {p} not imported: {skipped[p]}' if p in skipped and skipped[p] != 'already imported' else
                       None if p in todo or st in ('DONE', 'RUNNING', 'DISPATCHING') else f'parent {p} is {st or "missing"} in v3')
                if why:
                    skipped[n], changed = why, True
                    break
    specs = []
    for n in sorted(todo - set(skipped)):
        j, lg = jobs[n], legacy.get(n, {})
        sub = lg.get('submission') or {}
        try:
            script = open(os.path.join(blobs, j['blob_sha256'] + '.sh')).read()
        except (OSError, TypeError) as e:
            skipped[n] = f'script blob unreadable: {e}'
            continue
        h = dict(line=j['line'], card=j.get('card_id') or lg.get('card') or '', priority=j['priority'], filler=int(j['filler'] or 0),
                 gpu_gib=float(j['gpu_gib_req'] or 0), cpu=int(j['cpu_cores'] or 1), est_s=float(j['est_s'] or 0) or None,
                 max_retries=int(j['max_retries'] if j['max_retries'] is not None else 2), needs=list(sub.get('needs') or []),
                 host_mem_gib=float(sub.get('host_mem_gib') or 0), checkpoint_files=list(sub.get('checkpoint_files') or []),
                 needs_files=sorted(set(sub.get('needs_files') or []) | set(str((lg.get('header') or {}).get('needs_files') or '').split(',')) - {''}),
                 output_key=j.get('output_key') or '', why=sub.get('why') or '',
                 after=[p for p in parents.get(n, []) if p in todo],
                 ext_after=[p for p in parents.get(n, []) if p not in todo and jobs[p]['state'] in ('RUNNING', 'DISPATCHING')],
                 v3_parents=[p for p in parents.get(n, []) if p not in todo and jobs.get(p, {}).get('state') == 'DONE'],
                 dep_local='1' if lg.get('dependency_locality', 'local') == 'local' else '0')
        if j['resumable']:
            h['resumable'] = '1'
        if j['exclusive_gpu']:
            h['exclusive_gpu'] = '1'
        allowed = json.loads(j.get('allowed_hosts_json') or '[]')
        if allowed:
            h['machines'] = allowed
            if (j.get('pin_mode') or 'none') != 'none':
                h['pin_reason'] = sub.get('pin_reason') or (lg.get('header') or {}).get('pin_reason') or f"v3 pin_mode={j['pin_mode']}"
        specs.append(dict(name=n, script=script, header={k: v for k, v in h.items() if v is not None}))
    return specs, skipped


def cmd_import_v3(a):
    existing = set() if a.dry_run else set(get('/v1/snapshot').get('tasks', {}))
    specs, skipped = v3_specs(a.db, a.blobs, existing)
    out = dict(imported={}, v3_cancel=[], skipped=skipped, rejected={}, dry_run=a.dry_run, planned=[s['name'] for s in specs])
    for i in range(0, 0 if a.dry_run else len(specs), 200):
        r = post('/v1/submit', dict(tasks=specs[i:i + 200]), actor='import-v3')
        out['rejected'].update(r['rejected'])
        out['imported'].update({n: n for n in r['accepted']})
    out['v3_cancel'] = sorted(out['imported']) + sorted(n for n, w in skipped.items() if w == 'already imported')
    print(json.dumps(out, ensure_ascii=False, indent=1))
    if out['rejected']:
        raise SystemExit(2)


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
        # 11-19：记账 = 求解器眼里的占用（申报值经同族实测校准、跑满 3 分钟后按自身实测 P95×1.15）
        acct = f" · 主机内存记账 {ram:.0f}/{hv['ram']:.0f}G" if hv.get('ram') else ''
        print(f"{h:12s} {hv['pool']:14s} heartbeat {fmt_age(hv['last'])}{flag}{acct}")
        for sid, s in sorted(v['slots'].items()):
            if s['host'] == h:
                on = [x for x in run if x['slot'] == sid]
                jobs = [x['task'] + ('(drain)' if x['draining'] else '') + (f"[内存×{x['ram_over']:.1f}]" if x.get('ram_over') else '') for x in on]
                bk = sum((x.get('booked') or {}).get('vram', 0) for x in on)
                bk = f" 记账 {bk:5.1f}G" if on and s['index'] is not None else ''
                print(f"  {sid:16s} {s['tier']:5s} {s['vram']:6.1f}G {s['state']:10s}{bk} {', '.join(jobs) or ('idle ' + fmt_age(s['idle_since']))}")
    c = {}
    for t in v['tasks'].values():
        c[t['state']] = c.get(t['state'], 0) + 1
    print('tasks: ' + ', '.join(f'{k}={n}' for k, n in sorted(c.items())))
    pin = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('pin_no_reason')]
    if pin:
        print(f"未写钉住理由的待放作业：{len(pin)} 个 / {len({t.get('family') for t in pin})} 个族（xctl why <作业> 看详情）")
    un = [t for t in v['tasks'].values() if t['state'] == 'pending' and t.get('auto_unpinned')]
    if un:
        print(f"已自动降为软偏好的待放作业：{len(un)} 个")
    print('注：down = 这张卡此刻不给本池用（共享机上被别人的进程占着显存/算力、gpu-access 关、或 agent 没上报）；'
          'paused = agent 的 PAUSE 文件/磁盘/内存/温度保护。旧 v3 节点（xpool.py nodes 以前读的）已全部停用，不代表新系统。')


def build_receipt_text(doc):
    """2026-11-23：把 hub /v1/task/<name> 的实测运行回执整理为 perf_gate 兼容的性能收据草稿（所有宿主机实测项自动填真值）。"""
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
    # 实测 GPU 忙碌度（优先单作业独卡 gpu_busy_ratio，其次整卡 card_util_avg）
    busy, bwin, bnote = r.get('gpu_busy_ratio'), float(r.get('window_s') or 0), ''
    if busy is None and r.get('card_util_avg') is not None:
        busy = r.get('card_util_avg')
        bwin = float(r.get('card_util_window_s') or 0)
        bnote = f', card_util_avg, card_jobs={r.get("card_jobs", "?")}'
    busy_s = (f"{float(busy):.3f} @ xkernel 运行回执 {aid} (slot={slot}, window={int(bwin)}s{bnote})"
              if busy is not None else f"<待测: {aid} 尚无 GPU 忙碌样本>")
    # 实测峰值显存与推荐 --gpu-gib
    v_samples = [float(x) for x in (samples.get('vram') or []) if isinstance(x, (int, float)) and x > 0]
    vpeak = max([float(r.get('vram_peak_gib') or 0), max(v_samples) if v_samples else 0.0])
    if vpeak <= 0:
        vpeak = float(req.get('vram') or 0)
        vsrc = 'req(尚无实测峰值)'
    else:
        vsrc = f'xkernel 实测峰值 {aid}'
    rec_vram = None
    if vpeak > 0:
        try:
            rec_vram = _gate_mod('perf_gate').recommend_vram_gib(vpeak)
        except Exception:                        # noqa: BLE001
            rec_vram = float(math.ceil(vpeak * 1.15))
    vram_s = f"{vpeak:.2f} GiB ({vsrc})" if vpeak > 0 else "<待测>"
    # 实测 CPU 利用率
    cores, granted = r.get('cpu_cores_avg'), r.get('cpu_granted') or req.get('cpu')
    if cores is not None and granted and float(granted) > 0:
        cpu_s = f"{float(cores):.2f}/{float(granted):g} ({min(1.0, float(cores) / float(granted)):.0%}, window={int(r.get('cpu_window_s') or bwin)}s)"
    else:
        cpu_s = f"<待测: {aid} 尚无 CPU 核数样本>"
    # 步速 / 单次耗时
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
        step_s, n1_s = "<待测>", "<待测>"
    lines = [
        f"# 自动生成自 xkernel 作业 {t.get('id', '?')}（尝试 {aid}，状态 {(pick or {}).get('state', '?')}，卡 {slot}）",
        f"# 建议提交显存：--gpu-gib {rec_vram:g}" if rec_vram else "# 建议提交显存：按实测峰值 × 1.15",
        f"gpu_busy: {busy_s}",
        f"vram_peak: {vram_s}",
        f"cpu_util: {cpu_s}",
        f"step_s: {step_s}",
        f"n1_step_s: {n1_s}",
        f"tf32: on — agent TORCH_STARTUP 自动启用",
        f"no_thread_pin: on — agent 自动注入 OMP/MKL/OPENBLAS 线程数与 PASSIVE",
        "# 以下脚本级优化项请按代码实际启用情况改为 on 或 off — <理由>（≥15 GPU·h 还需补 top_ops / fusion / equiv_test）：",
        "amp: <待确认: on 或 off — 理由>",
        "num_workers: <待确认: on 或 off — 理由>",
        "pin_memory: <待确认: on 或 off — 理由>",
        "prefetch: <待确认: on 或 off — 理由>",
        "batch_fill: <待确认: on 或 off — 理由>",
        "compile: <待确认: on 或 off — 理由>",
        "preprocess_parallel: <待确认: on 或 off — 理由>",
        "request_concurrency: <待确认: on 或 off — 理由>",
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
    """提交时支持 --watch-eta 一键按向用户承诺的 ETA 登记 xwatch（若本地装有 scripts/xwatch.py）。"""
    if not eta or not specs:
        return None
    xw = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'scripts', 'xwatch.py')
    if not os.path.isfile(xw):
        return None
    import subprocess
    import provenance as _prov
    line = next((sp.get('header', {}).get('line') for sp in specs if sp.get('header', {}).get('line')), '')
    sess = os.environ.get('MIRASIM_SESSION_KEY') or _prov.detect_provenance().get('issuer_session') or ''
    if not line and not sess:
        return None
    jobs = ','.join(sp['name'] for sp in specs[:12]) if len(specs) <= 8 else (os.path.commonprefix([sp['name'] for sp in specs]).rstrip('-_') + '*')
    if jobs == '*':
        jobs = ','.join(sp['name'] for sp in specs[:12])
    act = (on_timeout or '').strip() or '查 xctl status/why 向用户解释剩余进度与卡点，并续挂下一段 xwatch'
    what = f"追踪提交批次 {specs[0]['name']}" + (f" 等 {len(specs)} 个作业" if len(specs) > 1 else '')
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
    """SF-20261203-0703-b476：perf_exempt 的 eval 作业 est_h 疑似低估 → 非阻断复核提示列表（永不拒收）。"""
    try:
        pg = _gate_mod('perf_gate')
        from schema import header as _hdr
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
    """SF-20261203-0202-bd7b / SF-20261203-0624-b403 / SF-20261203-1420-af31:
    detect under-scaled est_h vs manifest clips / packed / epochs AND >2x discrepancy vs perf_receipt step_s."""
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
                hint=f'{name}: est_h={est_h:g}h 未按 {" × ".join(ratios)} 放大，建议调至 {rec_h}h（或先跑 compute_eta.py --family {name} 折算）',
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
    pl.add_argument('args', nargs='*', help='[validate|apply] FILE（v3 xpool.py plan 与 xpool_plan.py 的调用方式都认）')
    pl.add_argument('--line')
    pl.add_argument('--watch-eta', dest='watch_eta', help='提交成功后自动按承诺 ETA 登记 xwatch（如 45m / 1.5h）')
    pl.add_argument('--on-timeout', dest='on_timeout', help='配合 --watch-eta 的超时默认动作')
    pl.add_argument('--json', action='store_true', dest='plan_json')
    sub.add_parser('status').add_argument('-v', '--verbose', action='store_true')
    ls = sub.add_parser('list')
    ls.add_argument('--state')
    ls.add_argument('--line')
    for c in ('show', 'why', 'cancel'):
        sub.add_parser(c).add_argument('name')
    rc = sub.add_parser('receipt', help='从实测运行回执自动生成 perf_gate 收据草稿（2026-11-23）')
    rc.add_argument('name')
    rc.add_argument('--out', help='写入收据文件路径（不给则输出到 stdout）')
    rt = sub.add_parser('retry')
    rt.add_argument('name')
    rt.add_argument('--cascade', action='store_true')
    mg = sub.add_parser('migrate')                 # 作业名不变，给 pending 作业加/设可去的机器或池
    mg.add_argument('names', nargs='+')
    mg.add_argument('--to', required=True, help='逗号分隔的池名（pool:xxx）或机器名（如 host-a / host:host-a）')
    mg.add_argument('--replace', action='store_true', help='替换原池/机器白名单（默认在原配置上追加）')
    fm = sub.add_parser('family')
    fm.add_argument('action', choices=['list', 'hold', 'resume', 'colab-reset'])   # colab-reset：清掉该族“自动派 Colab 失败过”的记忆
    fm.add_argument('family', nargs='?', default='')
    for c in ('set-gpu', 'set-ram'):
        g = sub.add_parser(c)
        g.add_argument('name')
        g.add_argument('gib', type=float)
    sp = sub.add_parser('set-priority')
    sp.add_argument('name')
    sp.add_argument('priority', type=int)
    ga = sub.add_parser('gpu-access')
    for k in ('host', 'index', 'state'):
        ga.add_argument(k)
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
    sub.add_parser('eta').add_argument('family', nargs='?', default='', help='作业族前缀；省略 = 全部在排/在跑的族（11-20：面板同源）')
    iv = sub.add_parser('import-v3')
    iv.add_argument('--db', required=True)
    iv.add_argument('--blobs', required=True)
    iv.add_argument('--dry-run', action='store_true')
    st = sub.add_parser('stage').add_subparsers(dest='scmd', required=True)
    su = st.add_parser('unregister')
    su.add_argument('id')
    su.add_argument('--pool', help='只撤这个池的副本；不给则撤全部')
    sr = st.add_parser('register')
    sr.add_argument('id')
    sr.add_argument('path')
    sr.add_argument('--pool', default=None, help='所在数据池（省略或写 auto 时按路径/本机 agent.json/集群主机名自动推断）')
    sr.add_argument('--privacy', default='normal')
    sr.add_argument('--whitelist')
    sr.add_argument('--kind', default='dataset')
    sr.add_argument('--remote', help='路径在另一台机器上（ssh 别名）：在那台机器上算大小与 sha256，从这里登记（11-19：gpu-node-b /data 副本）')
    sr.add_argument('--force', action='store_true', help='sha 与已登记的不一致时仍替换（11-20：默认拒绝，防残缺副本改坏标签）')
    sr.add_argument('--allow-unknown-pool', action='store_true', help='允许登记当前尚未入池的新池名')
    sc = st.add_parser('copy')
    sc.add_argument('id')
    sc.add_argument('--to', required=True, help='目标池（逗号分隔多池，或 all 铺开到全部在线计算池）')
    sc.add_argument('--from', dest='from_pool')
    sc.add_argument('--delta', action='store_true', help='对 PackedShard 二进制分片启用无损时域差分 + zstd 流式镜像')
    sc.add_argument('--to-shm', action='store_true', help='直接落地到各目标机 /dev/shm/<目录名> 并按内存盘路径登记副本')
    sc.add_argument('--dst-base', dest='dst_base', help='自定义目标机落地父目录（如 /dev/shm）')
    spr = st.add_parser('pull-run', help='从 rclone 远端结果湖按作业名一键拉取历史实验产物到本地目录')
    spr.add_argument('task')
    spr.add_argument('--out', default='.', help='解压目标目录（默认当前目录）')
    spr.add_argument('--rclone-conf', dest='rclone_conf', help='可选 rclone 配置文件路径')
    po = sub.add_parser('portable').add_subparsers(dest='pcmd', required=True)     # 11-20 可移植作业
    po.add_parser('status')
    pr = po.add_parser('rollout')
    pr.add_argument('prefixes', nargs='+', help='作业名前缀；写 all = 全部；写 none = 停止')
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
    pa = po.add_parser('adopt')                       # 11-20：回溯登记 done 作业的产物并回 home（按作业名前缀）
    pa.add_argument('pattern', nargs='+', help='作业名前缀（一个或多个）')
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
        pin_check(specs)
        perf_check(specs, {g: getattr(a, g, None) for g in GATE_FLAGS})
        for hint in check_perf_exempt_eval_hints(specs, {g: getattr(a, g, None) for g in GATE_FLAGS}):
            sys.stderr.write('[xctl perf-hint] ' + hint['hint'] + '\n')
        for cw in check_code_imports(specs)[:8]:
            sys.stderr.write('[xctl code-lint] ' + cw['hint'] + '\n')
        res = post('/v1/submit', dict(tasks=ship_code(specs)), actor or prov_actor)
        if getattr(a, 'watch_eta', None) and res.get('accepted'):
            _auto_watch_eta(specs, a.watch_eta, getattr(a, 'on_timeout', None))
        return show_submit(res, a.json)
    if a.op == 'import-v3':
        return cmd_import_v3(a)
    if a.op == 'plan':
        act = a.args[0] if a.args and a.args[0] in ('validate', 'apply') else 'apply'
        files = [x for x in a.args if x not in ('validate', 'apply')]
        if not files:
            return cmd_list(argparse.Namespace(state='pending', line=None, json=a.json))
        want_json = bool(a.json or getattr(a, 'plan_json', False))
        try:
            specs = v3_plan_specs(files[0])
        except Exception as e:  # noqa: BLE001
            if want_json:
                print(json.dumps(dict(ok=False, error=str(e)), ensure_ascii=False))
                raise SystemExit(1)
            raise SystemExit(f'plan: {e}')
        if a.line and any((sp['header'].get('line') or a.line) != a.line for sp in specs):
            raise SystemExit('plan: --line does not match the plan line')
        raw = json.load(open(files[0]))
        prov_actor = stamp_provenance(specs, explicit_issuer=raw.get('issuer'))
        pin_check(specs)
        gate = perf_check(specs, {k: raw.get(k) for k in GATE_FLAGS}, dry=act == 'validate')
        eta_warn = check_plan_eta_scale(specs, raw)
        code_warn = check_code_imports(specs)
        exempt_hints = check_perf_exempt_eval_hints(specs, raw)
        for eh in exempt_hints[:8]:
            sys.stderr.write('[xctl perf-hint] ' + eh['hint'] + '\n')
        if act == 'validate':
            out_v = dict(ok=True, action='validate', jobs=[sp['name'] for sp in specs], perf_gate=gate)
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
            return j(meta | {'written': a.out}) if a.json else print(f"已写入 {a.out}（建议 --gpu-gib {meta.get('recommended_gpu_gib')}）")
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
            src = f"实测 {e['n_samples']} 个" if e['measured'] else '未实测（按 est_s）'
            print(f"{f:<48} {e['line'] or '-':<8} 待跑 {e['pending']:>3} 在跑 {e['running']:>3}  并行 {e['par']:>2} × {e['waves']} 波 × {e['run_h']:.2f} h（{src}）"
                  f" → {fmt(e['eta_lo'])} – {fmt(e['eta_hi'])}")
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
                hosts = (res.get('hdr') or {}).get('target_hosts')
                out[n] = dict(pools=res.get('pools'), hosts=hosts) if hosts else res.get('pools')
            except Exception as e:                 # noqa: BLE001  逐个报错，不中断整批
                out[n] = f'error: {e}'
        return j(out)
    if a.op == 'family':
        return j(post('/v1/family', dict(family=a.family, action=a.action)))
    if a.op in ('set-gpu', 'set-ram'):
        return j(post('/v1/update', dict(task=a.name, fields={'vram' if a.op == 'set-gpu' else 'ram': a.gib})))
    if a.op == 'set-priority':
        return j(post('/v1/update', dict(task=a.name, fields=dict(priority=a.priority))))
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
        # 2026-11-18：Drive 副本按 phd-data/... 原样登记；大小和 sha 由 colab.py 下载时按 Drive 记录逐文件核对
        if not a.path.startswith('phd-data/'):
            raise SystemExit('pool:drive 的路径须是 phd-data/...')
        return j(post('/v1/stage', dict(register=dict(id=a.id, sha256='', bytes=0, privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                                                      path=a.path.rstrip('/'), whitelist=a.whitelist.split(',') if a.whitelist else None,
                                                      allow_unknown_pool=getattr(a, 'allow_unknown_pool', False)))))
    if a.op == 'stage' and a.scmd == 'register' and a.remote:
        import inspect, shlex
        import agent as _agent
        import relay as _relay
        code = ('import hashlib, json, os, sys\n' + inspect.getsource(_agent.tree_sha256) +
                'p = sys.argv[1]\n'
                'size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) if os.path.isdir(p) else os.path.getsize(p)\n'
                'print(json.dumps(dict(sha=tree_sha256(p), size=size, path=os.path.abspath(p))))\n')
        runner = _relay.Runner()
        rc, out_s, err_s = runner.run(runner.argv(a.remote, f'python3 - {shlex.quote(a.path)}'), input=code, timeout=3600)
        if rc:
            raise SystemExit(f'{a.remote} 上计算失败：{err_s[-400:]}')
        m = json.loads(out_s.strip().splitlines()[-1])
        reg = dict(id=a.id, sha256=m['sha'], bytes=m['size'], privacy_tier=a.privacy, kind=a.kind, pool=a.pool,
                   path=m['path'], whitelist=a.whitelist.split(',') if a.whitelist else None, force=a.force,
                   allow_unknown_pool=getattr(a, 'allow_unknown_pool', False))
        return j(post('/v1/stage', dict(register=reg)))
    if a.op == 'stage' and a.scmd == 'register':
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
        arc = (((tdoc.get('hdr') or {}).get('drive_archive') or {}).get('path') or '').partition('@')[0]
        if not arc:
            snap = get('/v1/snapshot')
            arc = (((snap.get('artifacts') or {}).get('work:' + a.task) or {}).get('replicas', {}).get('pool:drive') or '').partition('@')[0]
        if not arc:
            raise SystemExit(f'{a.task} 尚未在远端结果湖登记归档副本（hdr.drive_archive 为空）')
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
            raise SystemExit(f'拉取 {arc} 失败：{r.stderr[-300:]}')
        return j(dict(task=a.task, archive=arc, out=os.path.abspath(a.out), ok=True))
    if a.op == 'portable':
        if a.pcmd == 'rollout':
            r = 'all' if a.prefixes == ['all'] else [] if a.prefixes == ['none'] else a.prefixes
            return j(post('/v1/portable', dict(rollout=r)))
        if a.pcmd == 'revert':
            return j(post('/v1/portable', dict(revert=a.prefix)))
        if a.pcmd == 'env-register':
            return j(post('/v1/portable', dict(env_register=dict(tag=a.tag, path=a.path, pool=a.pool, sha=a.sha))))
        if a.pcmd == 'env-build':
            return j(post('/v1/portable', dict(env_build=dict(tag=a.tag, pool=a.pool))))
        if a.pcmd == 'sync':
            return j(post('/v1/portable', dict(sync=a.name)))
        if a.pcmd == 'adopt':
            return j(post('/v1/portable', dict(backfill=list(a.pattern))))
        return j(post('/v1/portable', {}))


if __name__ == '__main__':
    main()
