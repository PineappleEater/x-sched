"""Sends the code of a job to the Hub, or says in which directory of a node the job runs."""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tarfile

from ..kernel import workdir
from ..kernel.agent import dir_id
from ..kernel.secret_names import SOURCE_EXT
from . import code_files, code_trace, hub_api


def run_location(h, directory='', script='', send=False):
    """Header fields that run a job in an existing directory, by default the current one, with the active environment.

    With `send`, only the environment: the job brings its code along (see `ship_code`) and runs in the workspace of a node."""
    fields = workdir.submission(directory or h.get('workdir') or '', hub_api.client_file().get('work') or '', h.get('venv') or '')
    if send:
        fields.pop('workdir')
    elif os.path.isdir(here := fields['workdir'][0]):
        fields.update(dir_id=dir_id(here), **code_trace.dir_files(script, here))
    workdir.task_fields({**h, **fields})             # ValueError if the Hub would reject the combination
    return fields


def sweep_input(fields, path):
    """`dir_files` and `dir_needs` of a job that also reads the settings file `path`. `fields`: from `run_location`."""
    root = (fields.get('workdir') or [''])[0]
    rel = code_trace._in_root_rel(os.path.join(root, path), root) if root else None
    if not rel or not os.path.isfile(os.path.join(root, rel)):
        return {}
    with open(os.path.join(root, rel), 'rb') as fh:
        files = {rel: hashlib.sha256(fh.read()).hexdigest()[:16], **(fields.get('dir_files') or {})}
    return dict(dir_files=dict(list(files.items())[:64]), dir_needs=[rel, *(fields.get('dir_needs') or [])])


def _ignored_but_named(root, script, files, cache):
    """What Git ignores in a project although the command or its code names it, such as `data/`. Other nodes do not have it."""
    if 'ignored' not in cache:
        cache['ignored'] = []
        with contextlib.suppress(code_files.GitFails):
            cache['ignored'] = [f for f in code_files._git(root, 'ls-files', '-oi', '--exclude-standard', '--directory') or () if not f.endswith('.pyc')]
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
    ignored = code_files._ignored_by_git(root, {p for ps in way.values() for p in ps})
    return {next(p for p in ps if p in ignored) for f, ps in way.items() if f in ignored}


def _extras(root, names, cache):
    """What Git ignores in a project, also of the `names` that go along. `--code .` does not send it, so nodes keep what they have of it when a
    job does not bring it."""
    if 'listed' not in cache:
        cache['listed'] = cache['left'] = frozenset()
        with contextlib.suppress(code_files.GitFails):
            cache['listed'] = frozenset(code_files._git(root, 'ls-files', '-co', '--exclude-standard') or ())
        if cache['listed']:                                                    # else `--code .` sends everything, see `_project_files`
            there = sorted((f for f in cache['ignored'] if not code_files._CODE_CACHE.search(f)), key=lambda f: (not f.endswith('/'), f.count('/')))
            cache['left'] = _top_ignored(root, [f.rstrip('/') for f in there[:100]])        # every job carries this list
    return sorted(cache['left'] | _top_ignored(root, names - cache['listed'])) if cache['listed'] else []


def _is_small(path):
    """Whether an input exists here and can travel with the code of a job. The Hub moves larger ones between nodes."""
    size, files = 0, [path] if os.path.isfile(path) else [os.path.join(path, f) for f in code_files._files_below(path)]
    for f in files:
        size += os.path.getsize(f) if os.path.isfile(f) else 0
        if size > code_files.CODE_MAX_FILE:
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
    from ..kernel.agent import link_dir
    from ..kernel.schema import header
    root, work = workdir.absolute(root or os.environ.get('XK_CODE_ROOT') or ''), hub_api.client_file().get('work') or ''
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
    has_perf_kit, place = os.path.isdir(os.path.join(root, 'tools', 'perf_kit')), workdir.place(root, work, os.path.join(hub_api._state_dir(), 'places.json'))
    results = {sp.get('name'): workdir.placed(dict(place=place), h.get('outputs') or ()) for sp, h in jobs}
    results.update(parent_outputs({p for _, h in jobs for p in h.get('after') or () if p not in results}))
    plan, left_out, prefix, cache = [], {}, place and place + '/', {}
    for sp, h in jobs:                               # Look for mistakes before anything is uploaded
        name, script, inputs = sp.get('name'), sp.get('script') or '', h.get('needs_files') or []
        code = [os.path.relpath(os.path.join(root, os.path.expanduser(p)), root) for p in h.get('code') or ()]
        if gone := [p for p in code if p.startswith('..') or not os.path.exists(os.path.join(root, p))]:
            raise SystemExit(f"{name}: --code names {', '.join(gone)}, which is not in {root}. Paths are relative to the directory you submit from.")
        if '.' in code and code_trace._holds_home(root):
            raise SystemExit(f'{name}: this would send your whole home directory. Submit from the directory of the project, or name the files to send in --code.')
        used = code_trace._trace_code(script, root, cache=cache)
        if code and (above := [f for f in used['outside'] if not f.endswith('.json')]):
            top = os.path.commonpath([root, *(os.path.normpath(os.path.join(root, f)) for f in above)])
            raise SystemExit(f"{name}: the command uses {', '.join(above[:3])}, but only files below {workdir.tilde(root)} can be sent. "
                             f'Submit from {workdir.tilde(top)} instead, or name it with -C, and write the paths in the command relative to it.')
        small = [p for p in inputs if _is_small(os.path.join(root, p))]
        mine, others = ([o.removeprefix(prefix) for job in jobs_ for o in results.get(job) or () if o.startswith(prefix)] for jobs_ in ([name], h.get('after') or ()))
        # The job, or one before it, writes these. An old copy from here could pass for the result.
        old = {f for f in used['paths'] if f in mine + others or not f.lower().endswith(SOURCE_EXT) and any(
            code_files._below(f, out) for out in (others if f in used['settings'] else mine + others))}
        paths = list(dict.fromkeys(code + small + [f for f in sorted(used['paths'], key=lambda f: f not in used['scripts']) if f not in old]))
        if has_perf_kit and 'tools/perf_kit' not in paths and code_trace._uses_perf_kit(script, paths, root):
            paths.append('tools/perf_kit')
        dirs = sorted({os.path.dirname(f) for f in used['paths'] if '/' in f and f.lower().endswith(SOURCE_EXT)})
        plan.append((sp, h, paths, used, dict(chosen=code, inputs=small, skip=mine + others, used=dirs)))
        left_out.update({f: 'below # outputs=' for f in old - used['maybe'] if f not in paths})
        left_out.update({f: 'outside of this directory' for f in used['outside']})
        left_out.update({f: 'not found here' for f in used['absent']})
        left_out.update({f: code_files.LIKE_RESULT for f in used['results'] if f not in paths and not code_trace._path_covered_by(f, mine + others)})
        left_out.update({f: 'data' for f in used['data'] if f not in paths and not code_trace._path_covered_by(f, inputs + mine + others)})
        left_out.update({f: why for f, why in used['refused'].items() if f not in paths and why not in ('cache', 'excluded')})
        left_out.update({f: f'over {code_files.CODE_MAX_FILE >> 20} MiB' if os.path.exists(os.path.join(root, f)) else 'not found here' for f in inputs
                         if f not in small and not any(code_files._below(f, out) for out in others)})
        left_out.update({f: code_files.IGNORED for f in _ignored_but_named(root, script, used['paths'], cache)
                         if not any(code_files._below(f, p) or code_files._below(p, f) for p in [*code, *small, *mine, *others, *left_out])})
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
            sha, data = code_files.pack_code(paths, root, left, **how)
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
        brought = [p for p in paths if (p in names or any(f.startswith(p.rstrip('/') + '/') for f in names)) and not (code and code_trace._path_covered_by(p, code))]
        if brought or not code:
            sure = [p for p in brought if p not in used['maybe']]
            others = f"{len(brought) - len(sure)} other file{'s' * (len(brought) - len(sure) > 1)} that it may use" if len(sure) < len(brought) else ''
            found[bool(code), ', and '.join(filter(None, [', '.join(sure[:3]) + (f' and {len(sure) - 3} more' if len(sure) > 3 else ''), others]))] = None
        if sha not in sent:
            hub_api.post('/v1/code', dict(sha=sha, data=base64.b64encode(data).decode()))
            sent.add(sha)
        hdr_out['code_sha'] = sha
        hdr_out['code'] = paths + [f for f in used['data'] if f in names and f not in paths]       # the command names these itself
    if left_out:
        reasons = set(left_out.values())
        say(f'Not sent with the code: {_listed(left_out)}.'
            + (' To send such a file anyway, name the file itself in --code.' if any(why.startswith(('data', 'below # outputs=', code_files.LIKE_SECRET, code_files.LIKE_RESULT, code_files.WRITTEN, code_files.IGNORED, code_files.UNSURE)) for why in reasons) else
               ' x-sched does not send secrets.' if 'secret' in reasons else '')
            + (f' Put {lots} into the directory of the project on the node yourself, by default ~/workspace/{place}.' if (
                lots := f'files over {code_files.CODE_MAX_FILE >> 20} MiB' if any(why.endswith('MiB') for why in reasons) else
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
            hdr = (hub_api.get(f'/v1/task/{name}').get('task') or {}).get('hdr') or {}
        except (OSError, ValueError, SystemExit):    # the Hub rejects unknown names when the job is submitted
            continue
        if hdr.get('outputs'):
            out[name] = workdir.placed(hdr, hdr['outputs'])
    return out
