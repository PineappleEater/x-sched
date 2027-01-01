"""Bring the code of a job to its directory on this node, without touching files that x-sched did not write."""
from __future__ import annotations

import contextlib
import hashlib
import os
import re
import shutil
import subprocess
import threading
import time
import unicodedata

from .files import _read_json, dir_id, link_dir, own_link, same_dir

# A job that has just started may still be reading its code. For so many seconds, no other version replaces it.
LOAD_S = 60
LOADING = 'waits for a job that is loading another version'
# Jobs often write to files like these, and Git often tracks them. An old copy must neither replace the results on a node nor stop
# the next job. Any other file could change what a job computes.
RESULT_LIKE = re.compile(r'\.(csv|tsv|txt|log|out|jsonl|md|html|png|jpe?g|svg|pdf)$|'
                         r'(^|[/_.-])(results?|metrics?|scores?|summary|history|logs?|predictions?)([_.-][^/]*)?\.json$', re.I)
# Below `# outputs=`, all files count as results except for source code. Notebooks and JavaScript are often part of a report.
SOURCE = re.compile(r'\.(py[ix]?|sh|c|cc|cpp|cu|h|hpp|go|rs|java|jl|r)$', re.I)
# `--code .` leaves these behind, and so does a directory in `--code`. They only come along if a job names the file itself.
DATA = re.compile(r'\.(pt|pth|ckpt|safetensors|bin|gguf|onnx|npy|npz|h5|hdf5|parquet|arrow|feather|tfrecord|lmdb|mdb|mat|nii|dcm|edf|tiff?|'
                  r'tar|tgz|zst|zip|gz|7z|mp4|mov|avi|mkv|mp3|wav|flac|db|sqlite|sqlite3|pkl|pickle|joblib)$', re.I)


def _some(names, n=3):
    names = sorted(set(names))
    return ', '.join(names[:n]) + (f' and {len(names) - n} more' if len(names) > n else '')


def _parents(name):
    """`a/b/c.py` -> ['a/b', 'a']"""
    parts = name.split('/')[:-1]
    return ['/'.join(parts[:i]) for i in range(len(parts), 0, -1)]


def _below(name, tops):
    """Whether `name` is one of the files or directories in `tops`, or below one."""
    return not tops.isdisjoint([name, *_parents(name)])


def _fold(name):
    """The same for all names that a filesystem may take for one: macOS and Windows ignore case and how accents are encoded."""
    return unicodedata.normalize('NFC', name).casefold()


class CodeSyncMixin:
    """Code snapshots from the Hub or a local Git mirror: where they go, what they replace, and checks of paths and symlinks."""

    def _code_sig(self, c):
        gc = str(c.get('git_commit') or '').strip()
        gd = str(c.get('git_diff_sha') or '').strip()
        cs = str(c.get('code_sha') or '').strip()
        if gc:
            return 'git-' + gc[:16] + ('-' + gd[:12] if gd else '') + ('-' + cs[:12] if cs and not gd else '')
        return cs

    # ------------------------------------------------------------ Where a job runs
    def _project_dir(self, c):
        """Where the workspace keeps the project of a job. Each project has its own directory, or they would overwrite each other's files."""
        return os.path.normpath(os.path.join(self.work, str(c.get('place') or '')))

    def _settle_dir(self, c):
        """Decide in which directory a job runs and bring its code there. Return (directory, error).

        Call this without holding the agent lock: the paths come from the submission and may be on a slow or dead mount."""
        local = not self.cfg.get('exec_wrapper')
        if c.get('workdir') and local:
            return self._find_workdir(c)
        src, home, packed = str(c.get('code_dir') or ''), self._project_dir(c), str(c.get('code_sha') or '')
        came = bool(packed or c.get('git_commit') and self._find_git_mirror())
        if src and local and os.path.isdir(src) and os.access(src, os.R_OK | os.X_OK):
            # Do not unpack where the code already is: that could overwrite newer work. This is the very directory of the
            # submission, or one with the same content (a shared filesystem), or no code came along. If the Hub looks up files of
            # the job in the workspace, a link leads there.
            here, tied, sync, linked = dir_id(src) == c.get('dir_id'), c.get('in_workspace'), self.cfg.get('code_sync'), same_dir(src, home)
            if here and (linked or not sync and (not tied or link_dir(src, home))):
                return src, None
            if (linked or not tied and not sync) and (not came or self._holds_snapshot(src, packed)):
                if not came:
                    self._note(c, f'No code came with this job. It uses the files in {src} on {self.host}, which were not compared with yours.')
                return src, None
            if here and not sync:                        # the user would look for the results in `src`
                inside = os.path.realpath(home).startswith(os.path.join(os.path.realpath(src), ''))
                self._note(c, f'This job runs in {home} and not in {src}, because ' + (
                    'the workspace is inside the project.' if inside else f'{home} is another directory. To have jobs run in {src}, move it away.'))
        if not came:
            os.makedirs(home, exist_ok=True)
            if src:
                self._note(c, f'No code came with this job. It uses the files that are in {home}. To send code, submit with --code PATHS.')
            return home, None
        if err := self.sync_job_code(c):
            return home, f'code snapshot {err}'
        place, files = str(c.get('place') or ''), self._snapshot_files(packed)[0] if packed else {}
        self._put_on_record('outputs', place, self._on_record('outputs', place).union(c.get('outputs') or ()))
        self._put_on_record('extras', place, self._ignored(place, files, c))
        return home, None

    def _find_workdir(self, c):
        """The first directory in `workdir` that holds the project. Return (directory, error).

        The scripts that the command names have to be there. Files may differ from those of the submission: many projects keep
        settings for each machine. The job uses what is there and its log says so."""
        needs, files, unlike = c.get('dir_needs') or [], c.get('dir_files') or {}, ''
        for place in c['workdir']:                       # absolute, ~/..., or relative to this node's workspace
            p = os.path.normpath(os.path.join(self.work, os.path.expanduser(place)))
            if not (os.path.isdir(p) and os.access(p, os.R_OK | os.X_OK)):
                continue
            if c.get('dir_id') and dir_id(p) == c['dir_id']:
                return p, None                           # the very directory: edits made since are meant to be used
            if self._is_sent_copy(p):                    # as old as the last job that brought its code
                unlike = unlike or f'{p} is only a copy that an earlier job with --code brought'
                continue
            found = {f: self._content_sha(os.path.join(p, f)) for f in files}
            absent, other = [f for f in files if found[f] == ''], [f for f, sha in files.items() if found[f] != '' and (found[f] or '')[:len(sha)] != sha]
            if gone := [f for f in needs if f in absent]:
                unlike = unlike or f'{p} has no {gone[0]}'
                continue
            if place == '.' and len(absent + other) == len(files):               # every node has a workspace, often with another project
                name = (needs or [*files, ''])[0]
                unlike = unlike or (f'{p} has a different {name}, which is an old copy or belongs to another project' if name in other else
                                    f'{p} has no {name}' if name else '')
                continue
            if absent:
                self._note(c, f'{self.host} has no {_some(absent)} in {p}. Your copy had {"it" if len(absent) == 1 else "them"} at submission.')
            if other:
                self._note(c, f"{_some(other)} in {p} {'differs' if len(other) == 1 else 'differ'} from your copy at submission. "
                              f'The job uses the version on {self.host}.')
            return p, None
        return None, f"workdir missing on host: {unlike or c['workdir'][0]}"

    @staticmethod
    def _note(c, text):
        """Tell the user something about this start: in the job's log and in `x-sched why`."""
        c.setdefault('_notes', []).append(text)

    def _code_lock(self):
        with self.lock:
            return self.__dict__.setdefault('_code_apply_lock', threading.RLock())

    def _with_code(self, c, start, wanted=lambda: True):
        """Settle where a job runs and call `start(directory, error)` while its directory holds its version of the code.

        Return what `start` returns, or None if the job is no longer `wanted` when its turn comes."""
        patience = time.time() + 2 * LOAD_S
        while wanted():
            with contextlib.nullcontext() if c.get('workdir') else self._code_lock():
                c.update(_notes=[], _patient=time.time() < patience)
                try:
                    cwd, err = self._settle_dir(c)
                except Exception as e:  # noqa: BLE001 - report it, or the job would wait forever
                    cwd, err = None, f'code snapshot {type(e).__name__}: {str(e)[:300]}'
                if not (err or '').endswith(LOADING):
                    return start(cwd, err) if wanted() else None
            time.sleep(1)
        return None

    def _prep_code(self, c):
        def start(cwd, err):
            with self.lock:
                if self.waiting.pop(c['attempt'], None) is None:
                    return                               # killed or drained while waiting
                if err:      # return to hub as lost without consuming retries
                    self.acks.add(c['id']) if c.get('id') else None
                    self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: ' + err)
                    return
                self.handle(dict(c, _dir=cwd))
        self._with_code(c, start, lambda: c['attempt'] in self.waiting)

    def _users_of(self, place, names):
        """The running jobs that may be using files in `names`, which another version of the code in `place` replaces or removes."""
        home, snapshots = self._project_dir(dict(place=place)), self.__dict__.get('_snapshots', {})

        def uses(j):
            cwd = j.get('cwd') or ''
            if cwd == home:
                sent = snapshots.get(j.get('code'))      # not known if the agent has restarted since
                return sent is None or any(n.removeprefix(place + '/') in sent for n in names)
            return cwd not in ('', self.work) and any(os.path.join(self.work, n).startswith(cwd + os.sep) for n in names)
        with self.lock:
            return [j for j in self.jobs.values() if not j.get('ended') and uses(j)]

    # ------------------------------------------------------------ What x-sched wrote into the workspace
    def _workspace_notes(self, name):
        """Path of a small record inside the workspace, so that agents sharing it over a network filesystem agree."""
        d = os.path.join(self.work, '.x-sched')
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, '.gitignore'), 'w') as f:
                f.write('*\n')
        return os.path.join(d, name)

    def _code_is_ready(self, csig):
        """True if the last thing unpacked into the workspace was this commit with these changes."""
        try:
            with open(os.path.join(self.work, '.x-sched', 'HEAD')) as f:
                return f.read().strip() == csig
        except OSError:
            return False

    def _own_record(self):
        """{place: {path: [sha256, ...]}} of the files that this agent wrote for the project in each place. Paths are relative to the
        workspace. A path has two versions while it is replaced."""
        path, own, since = os.path.join(self.work, '.x-sched', f'code-{self.host}.json'), {}, 0.0
        if os.path.exists(path):
            own, since = dict(_read_json(path, {}) or {}), os.stat(path).st_mtime
        if old := self._written_by_old_versions(since):  # also after a rollback
            own[''] = dict(own.get('') or {}, **old)
        return own

    def _shipped_files(self, own):
        """The same as `own`, with the files written by other agents that share the workspace."""
        out, d = {place: {rel: set(shas) for rel, shas in files.items()} for place, files in own.items()}, os.path.join(self.work, '.x-sched')
        for name in os.listdir(d) if os.path.isdir(d) else ():
            if name.startswith('code-') and name.endswith('.json') and name != f'code-{self.host}.json':
                for place, files in (_read_json(os.path.join(d, name), {}) or {}).items():
                    for rel, shas in files.items():
                        out.setdefault(place, {}).setdefault(rel, set()).update(shas)
        return out

    def _on_record(self, kind, place):
        """What is known from the jobs that brought the project in `place`, relative to it: `outputs` are their `# outputs=`, `extras` what Git
        ignored then. Agents may share the workspace."""
        d = os.path.join(self.work, '.x-sched')
        return {p for name in (os.listdir(d) if os.path.isdir(d) else ()) if name.startswith(kind + '-') and name.endswith('.json')
                for p in (_read_json(os.path.join(d, name), {}) or {}).get(place) or ()}

    def _put_on_record(self, kind, place, paths):
        name = f'{kind}-{self.host}.json'
        known = _read_json(os.path.join(self.work, '.x-sched', name), {}) or {}
        if sorted(paths) != (known.get(place) or []):
            self._persist_json(self._workspace_notes(name), {**known, place: sorted(paths)}, label=f'{kind}_record')

    def _ignored(self, place, files, c):
        """What Git ignores in the project in `place`, as far as this job and earlier ones know. Not what came with this one in another way:
        then Git does not ignore it any more."""
        now = {os.path.normpath(p) for p in c.get('extras') or ()}
        return now | self._on_record('extras', place) - {d for rel in files if not _below(rel, now) for d in (rel, *_parents(rel))}

    def _is_sent_copy(self, path):
        """True if x-sched put the project at `path` for jobs that brought their code."""
        below, own = os.path.relpath(path, self.work) + '/', _read_json(os.path.join(self.work, '.x-sched', f'code-{self.host}.json'), {}) or {}
        return below != './' and any(rel.startswith(below) for files in self._shipped_files(own).values() for rel in files)

    def _first_write(self):
        """When x-sched began to use this workspace. Its jobs probably wrote the files that changed since then."""
        d = self.path('code')
        old = [os.path.join(d, n) for n in os.listdir(d) if n.endswith('.applied')] if os.path.isdir(d) else []      # up to 3.4.1
        return min(os.stat(p).st_mtime for p in [*old, self._workspace_notes('.gitignore')])

    def _next_stamp(self):
        """The modification time for the files of the next version: a whole second that no other version here has.

        Python reuses compiled code if the size and the whole second of the source are the same. Two versions that were unpacked
        within one second would be taken for one."""
        d = os.path.dirname(self._workspace_notes(''))
        return max([int(time.time())] + [int(os.stat(os.path.join(d, n)).st_mtime) + 1 for n in os.listdir(d) if n.startswith('code-')])

    def _written_by_old_versions(self, since=0.0):
        """Versions up to 3.4.1 kept no record, only the snapshots they unpacked, marked by an `.applied` file. They skipped files
        that were already there, so a file is theirs if it has the content of a snapshot and is newer than the snapshot."""
        import tarfile
        found, d = {}, self.path('code')
        for name in sorted(os.listdir(d)) if os.path.isdir(d) else ():
            tgz = os.path.join(d, name)
            if not name.endswith('.tgz') or not os.path.exists(tgz[:-4] + '.applied') or os.stat(tgz[:-4] + '.applied').st_mtime <= since:
                continue
            try:
                with tarfile.open(tgz, mode='r:gz') as tf:
                    for m in tf:
                        path = os.path.join(self.work, m.name)
                        if m.isfile() and m.name not in found and os.path.isfile(path) and os.stat(path).st_mtime >= os.stat(tgz).st_mtime:
                            sha = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                            if sha == self._content_sha(path):
                                found[m.name] = [sha]
            except (OSError, EOFError, tarfile.TarError):
                continue
        return found

    def _find_git_mirror(self):
        exp = self.cfg.get('git_mirror') or os.environ.get('XK_GIT_MIRROR')
        if exp:
            p = os.path.expanduser(exp)
            return p if os.path.isdir(p) else ''
        mdir = os.path.expanduser('~/.xkernel/git-mirror')
        try:
            for name in sorted(os.listdir(mdir)):
                p = os.path.join(mdir, name)
                if name.endswith('.git') and os.path.isdir(p):
                    return p
        except OSError:
            pass
        return ''

    _UNSAFE_SYMLINK_PREFIXES = (
        '/etc', '/usr', '/bin', '/sbin', '/lib', '/lib64', '/var', '/tmp',
        '/private/etc', '/private/var', '/private/tmp', '/proc', '/sys', '/dev', '/boot', '/root',
    )
    _UNSAFE_HOME_SUBDIRS = ('.ssh', '.gnupg', '.aws', '.config', '.xkernel')

    def _is_safe_symlink_target(self, target_real: str, work_real: str) -> bool:
        if target_real == work_real or target_real.startswith(work_real + os.sep):
            return True
        for extra in [self.cfg.get('data'), (self.cfg.get('env') or {}).get('XP_DATA'), *(self.cfg.get('allowed_symlink_roots') or [])]:
            if extra:
                er = os.path.realpath(os.path.expanduser(str(extra)))
                if target_real == er or target_real.startswith(er + os.sep):
                    return True
        for bad in self._UNSAFE_SYMLINK_PREFIXES:
            if target_real == bad or target_real.startswith(bad + os.sep):
                return False
        home_real = os.path.realpath(os.path.expanduser('~'))
        for sub in self._UNSAFE_HOME_SUBDIRS:
            hb = os.path.join(home_real, sub)
            if target_real == hb or target_real.startswith(hb + os.sep):
                return False
        return target_real != '/'

    def _prepare_safe_code_dst(self, work: str, raw_name: str):
        """Validate code snapshot member path and create parent dirs (allow safe workspace/data symlinks, replace dangling dir symlinks, reject escapes)."""
        s = str(raw_name or '').replace('\\', '/')
        while s.startswith('./'):
            s = s[2:]
        if not s or s.startswith('/') or (len(s) >= 2 and s[1] == ':'):
            return None, 'unsafe path ' + str(raw_name)
        parts = [p for p in s.split('/') if p and p != '.']
        if not parts or any(p == '..' for p in parts):
            return None, 'unsafe path ' + str(raw_name)
        cur = work
        for seg in parts[:-1]:
            cur = os.path.join(cur, seg)
            if os.path.islink(cur):
                if os.path.exists(cur):
                    real_t = os.path.realpath(cur)
                    if not os.path.isdir(real_t) or not self._is_safe_symlink_target(real_t, work):
                        return None, 'unsafe path ' + str(raw_name)
                else:
                    # Replace dangling directory symlinks (e.g. from another host's mount layout) with a local directory.
                    try:
                        os.unlink(cur)
                    except OSError:
                        pass
                    os.makedirs(cur, exist_ok=True)
            else:
                os.makedirs(cur, exist_ok=True)
        return os.path.join(cur, parts[-1]), None

    def _content_sha(self, path):
        """sha256 of a file, '' if there is none, None if something else is in the way or it cannot be read."""
        known = self.__dict__.setdefault('_shas', {})
        try:
            with open(path, 'rb') as f:                  # on NFS, only opening a file shows changes made on other machines
                st = os.fstat(f.fileno())
                key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                if known.get(path, ('',))[0] == key:
                    return known[path][1]
                sha = hashlib.sha256(f.read()).hexdigest()
        except FileNotFoundError:
            return None if os.path.islink(path) else ''
        except OSError:
            return None
        if time.time() - st.st_ctime > 2:                # a file may change again within one tick of the clock
            known[path] = (key, sha)
        return sha

    def _apply_tar_stream(self, tf, c=None):
        """Unpack a seekable archive into the workspace. Return the same as `_apply`."""
        return self._apply(self._tar_files(tf), lambda: contextlib.nullcontext(tf), c)

    @staticmethod
    def _tar_files(tf):
        """{path: (sha256, mode)} of the files in an archive."""
        return {m.name: (hashlib.sha256(tf.extractfile(m).read()).hexdigest(), m.mode) for m in tf.getmembers() if m.isfile()}

    def _apply(self, files, archive, c=None, place='', sent=()):
        """Bring `files` to the directory `place` of the workspace. Return (number of files written, error).

        Files that an older version brought and this one does not have are removed, if they are below the paths in `sent`. Only files
        that x-sched wrote are replaced or removed. If a file on this node differs from both that and the new version, nothing is
        changed. Two kinds of files stay as they are instead: results, such as a table that jobs append to or what an earlier job
        declared in `# outputs=`, and in a `rerun` all that has changed since the job first started here, because it may have written
        that itself in an earlier item or attempt. A file that `sent` names itself is not taken for a result of an earlier job.
        `code_sync: true` in the node config gives the whole workspace to x-sched."""
        work, sync, home, prefix = os.path.realpath(self.work), bool(self.cfg.get('code_sync')), self._project_dir(dict(place=place)), place and place + '/'
        files, own = {prefix + name: about for name, about in files.items()}, self._own_record()
        shipped, written, todo, blocked, kept = self._shipped_files(own), {}, [], [], []
        for names in shipped.values():
            for name, shas in names.items():
                written.setdefault(name, set()).update(shas)
        for d in {d for name in files for d in _parents(name)} if sync else ():
            if own_link(os.path.join(work, d)):          # the workspace belongs to x-sched, but not the project that its link leads to
                os.unlink(os.path.join(work, d))
        gone, changed = self._left_over(place, files, sent, shipped.get(place) or {}, c or {})
        respelled, named = {_fold(name): name for name in gone}, {prefix + os.path.normpath(p) for p in sent}
        outputs = self._on_record('outputs', place)
        for name, (new, mode) in files.items():
            path = os.path.join(work, name)
            old = self._content_sha(path)
            if old and (was := respelled.get(_fold(name))) and same_dir(path, os.path.join(work, was)):
                old = ''                                 # what is there is the file under its old name, which goes
            ours = sync or old in written.get(name, ())
            if old is None and not sync:
                if way := self._in_the_way(work, name, gone):
                    blocked.append(way)
                    continue
                old = ''
            if old == new:
                if ours and mode & 0o100 and not os.access(path, os.X_OK):
                    os.chmod(path, mode & 0o777)
            elif not sync and (link := self._link_in_the_way(work, name)):
                blocked.append(link)
            elif old == '' or ours:
                todo.append((name, new, old))
            else:
                stays = (c and c.get('rerun') or RESULT_LIKE.search(name) and os.stat(path).st_mtime >= self._first_write()
                         or name not in named and not SOURCE.search(name) and _below(name.removeprefix(prefix), outputs))
                (kept if stays else blocked).append(name)

        def some(names):
            return _some(name.removeprefix(prefix) for name in names)
        if blocked:
            return None, f'would replace {some(blocked)} in {home}, which x-sched did not write'
        users = self._users_of(place, replaced) if (replaced := [name for name, _, old in todo if old] + sorted(gone)) else []
        if c and c.get('_patient') and any(j.get('code', '') != self._code_sig(c) and time.time() - (j.get('item_t0') or j['t0']) < LOAD_S for j in users):
            return None, LOADING
        for name, _, _ in todo:
            if gone.isdisjoint(_parents(name)) and (perr := self._prepare_safe_code_dst(work, name)[1]):
                return None, perr
        if c is not None:
            for names, note in ((kept, 'Kept the version of {} that is in {} on {}. It differs from the one you submitted.'),
                                (changed, 'Kept {} in {} on {}. The version you submitted does not have it, but it has changed since x-sched wrote it.'),
                                (gone, 'Removed {} from {} on {}: left over from an older version of the code.')):
                if names:
                    self._note(c, note.format(some(names), home, self.host))
        if todo or gone or not os.path.exists(os.path.join(self.work, '.x-sched', f'code-{self.host}.json')):
            self._write(place, own, todo, gone, files, archive)
        if replaced and not sync:
            self._tell(users, some(replaced), home)
        return len(todo), None

    def _write(self, place, own, todo, gone, files, archive):
        """Remove the files in `gone` and write those in `todo`: (path, sha256, sha256 of the file that is there or '')."""
        work, before = os.path.realpath(self.work), own.get(place) or {}
        record, stamp = self._workspace_notes(f'code-{self.host}.json'), self._next_stamp()

        def save(ours):
            if not self._persist_json(record, {**own, place: ours}, label='code_record'):
                raise OSError(f'cannot write {record}')
            os.utime(record, (stamp, stamp))
        # Both versions count as ours while files are replaced, so that a retry can finish an interrupted update.
        save({**before, **{name: [new] + ([old] if old else []) for name, new, old in todo}})
        for name in gone:
            with contextlib.suppress(FileNotFoundError):             # two names of one file: a Mac sends Net/a.py also as net/a.py if the code imports that
                os.unlink(os.path.join(work, name))
            for d in _parents(name.removeprefix(place + '/') if place else name):
                if not self._remove_empty(os.path.join(work, place, d)):
                    break
        spelled = {_fold(d): d for name in gone for d in _parents(name)}
        for d in sorted({d for name, _, _ in todo for d in _parents(name)}):
            if spelled.get(_fold(d), d) != d and same_dir(os.path.join(work, spelled[_fold(d)]), os.path.join(work, d)):
                os.rename(os.path.join(work, os.path.dirname(d), os.path.basename(spelled[_fold(d)])), os.path.join(work, d))
        with archive() if todo else contextlib.nullcontext() as tf:
            members = {(place + '/' if place else '') + m.name: m for m in tf.getmembers()} if todo else {}
            for name, _, old in todo:
                dst, perr = self._prepare_safe_code_dst(work, name)
                if perr:
                    raise OSError(perr)
                for d, _, _ in os.walk(dst, topdown=False) if os.path.isdir(dst) and not os.path.islink(dst) else ():
                    self._remove_empty(d)
                tmp, mtime = f'{dst}.{os.getpid()}.xk-tmp', max(stamp, int(os.stat(dst).st_mtime) + 1) if old else stamp
                try:
                    with open(tmp, 'wb') as f:
                        f.write(tf.extractfile(members[name]).read())
                    os.chmod(tmp, files[name][1] & 0o777 or 0o644)
                    os.utime(tmp, (mtime, mtime))
                    os.replace(tmp, dst)                 # also replaces a symlink, without touching its target
                except OSError:
                    if os.path.exists(tmp):
                        os.unlink(tmp)
                    raise
        save({**{name: shas for name, shas in before.items() if name not in gone}, **{name: [new] for name, new, _ in todo}})

    @staticmethod
    def _remove_empty(d):
        """Remove a directory if it holds nothing but compiled code. Return whether it is gone."""
        if os.path.islink(d) or not os.path.isdir(d) or not set(os.listdir(d)) <= {'__pycache__'}:
            return False
        shutil.rmtree(os.path.join(d, '__pycache__'), ignore_errors=True)
        with contextlib.suppress(OSError):               # a job may have written something there just now
            os.rmdir(d)
        return not os.path.isdir(d)

    def _left_over(self, place, files, sent, before, c):
        """What earlier versions brought and this one does not have: ({files to remove}, [files that stay because they have changed]).

        That is, below the paths that were sent, and elsewhere modules that Python might import instead of one in `files`. A file that
        is only spelled in another way now, such as `Data.py` for `data.py`, goes as well if the filesystem has one file for both.

        Source code always follows the version, or a job could import what its project no longer has. Of the other files, a version says
        nothing about those that it would not bring anyway. The only copy may be here, or another job may be using it. So these stay: data,
        what Git ignores, unless this job names it, and results below `# outputs=`. Inputs stay too if the node already had the only copy
        when the job was submitted (`keep_files`)."""
        prefix, work, folded = place and place + '/', os.path.realpath(self.work), {_fold(name): name for name in files}
        keep, named = ({os.path.normpath(p) for p in paths} for paths in (c.get('keep_files') or (), sent))
        outputs, ignored = {*self._on_record('outputs', place), *(c.get('outputs') or ())}, self._ignored(place, [name.removeprefix(prefix) for name in files], c)
        home = os.path.join(os.path.realpath(os.path.join(self.work, prefix)), '')
        modules = {name[:-3] for name in files if name.endswith('.py')}
        packages = {d for name in files if name.endswith('.py') for d in _parents(name)}
        gone, changed = set(), []
        for name, shas in before.items():
            rel, path = name.removeprefix(prefix), os.path.join(work, name)
            if name in files or _below(rel, keep):
                continue
            respelled = same_dir(path, os.path.join(work, folded[_fold(name)])) if _fold(name) in folded else False
            hides = name.endswith('.py') and (name[:-3] in packages or not modules.isdisjoint(_parents(name)))
            stays = DATA.search(rel) or not SOURCE.search(rel) and (_below(rel, outputs) or _below(rel, ignored) and not _below(rel, named))
            if not (respelled or hides or not stays and ('.' in named or _below(rel, named))):
                continue
            if self._link_in_the_way(work, name):        # behind it is the user's own copy
                continue
            sha = self._content_sha(path)
            if sha in shas and os.path.join(os.path.realpath(os.path.dirname(path)), '').startswith(home):
                gone.add(name)
            elif sha and not respelled and not RESULT_LIKE.search(name):
                changed.append(name)
        return gone, changed

    @staticmethod
    def _in_the_way(work, name, gone):
        """What keeps a file from being written at `name`: a file where it needs a directory, or a directory. '' if all of that is in `gone`."""
        if up := next((d for d in _parents(name) if os.path.isfile(os.path.join(work, d))), ''):
            return '' if up in gone else up
        path = os.path.join(work, name)
        if os.path.islink(path) or not os.path.isdir(path):
            return name
        rest = {os.path.relpath(os.path.join(d, f), work) for d, ds, fs in os.walk(path) if os.path.basename(d) != '__pycache__'
                for f in fs + [x for x in ds if os.path.islink(os.path.join(d, x))]}
        return '' if rest <= gone else name

    def _tell(self, jobs, names, home):
        """Say in the logs of the jobs that run there which files have changed. An array gets its version back before the next item (see `_start_item`)."""
        for j in jobs:
            if j.get('array') and j.get('proto') != 'stdin':
                continue
            try:
                with open(self.path('logs', j['name'] + '.log'), 'a') as f:
                    f.write(f'[x-sched] Another job with a newer or older version of the code has replaced or removed {names} in {home}.\n')
            except OSError:
                pass

    @staticmethod
    def _link_in_the_way(work, name):
        """A symlink above `name` that leads nowhere, for example to a disk that is not mounted. `name` itself if x-sched made a link
        there (see `_settle_dir`): behind it is the user's own copy of a project."""
        for d in reversed(_parents(name)):
            path = os.path.join(work, d)
            if own_link(path):
                return name
            if os.path.islink(path) and not os.path.exists(path):
                return d
        return ''

    def _sync_git_commit(self, commit, c=None):
        """Unpack a commit from the local bare mirror (~/.xkernel/git-mirror/*.git) into self.work; return (found_in_mirror, err)."""
        import tarfile
        import tempfile
        if not re.fullmatch(r'[0-9a-f]{7,40}', commit or ''):
            return False, 'invalid commit'
        mirror = self._find_git_mirror()
        if not mirror:
            return False, 'no local git mirror'
        chk = subprocess.run(['git', '--git-dir', mirror, 'cat-file', '-e', commit + '^{commit}'],
                             capture_output=True, timeout=10)
        if chk.returncode != 0:
            return False, f'commit {commit[:12]} not in mirror'
        try:
            os.makedirs(self.path('code'), exist_ok=True)
            with tempfile.TemporaryFile(dir=self.path('code')) as f:
                p = subprocess.run(['git', '--git-dir', mirror, 'archive', '--format=tar', commit], stdout=f, stderr=subprocess.PIPE, timeout=300)
                if p.returncode != 0:
                    return True, f"git archive rc={p.returncode}: {p.stderr.decode(errors='replace')[-160:]}"
                f.seek(0)
                with tarfile.open(fileobj=f) as tf:
                    return True, self._apply_tar_stream(tf, c)[1]
        except Exception as e:  # noqa: BLE001
            return True, f'{type(e).__name__}: {e}'[:200]

    def sync_job_code(self, c):
        """Bring the code of a job into the workspace. Return an error or None.

        With a local Git mirror, that is the commit and then the uncommitted changes. The files packed for the job come last."""
        csig = self._code_sig(c)
        if not csig:
            return None
        gc, gd, cs = (str(c.get(k) or '').strip() for k in ('git_commit', 'git_diff_sha', 'code_sha'))
        with self._code_lock():
            mirror, head = bool(gc and self._find_git_mirror()), self._workspace_notes('HEAD')
            if mirror and self._code_is_ready(csig):         # unpacking a whole commit for every job would take too long
                found, err = True, None
            else:
                if os.path.exists(head):
                    os.unlink(head)
                found, err = self._sync_git_commit(gc, c) if gc else (False, None)
            if found and err:
                return err
            if not found and not cs:
                return f'cannot be restored: {err}, and the submission packed no files. Add --code PATHS'
            if mirror and gd and (err := self._sync_code(gd, c)):
                return 'git diff ' + err
            if cs and (err := self._sync_code(cs, c, str(c.get('place') or ''), c.get('code') or ())):
                return err
            if found:
                with open(head, 'w') as f:
                    f.write(csig)
            return None

    def _fetch_code(self, sha):
        """Return (bytes, error) of a snapshot, from the local cache or the Hub."""
        cache = self.path('code', sha + '.tgz')
        if os.path.exists(cache):
            with open(cache, 'rb') as f:
                data = f.read()
        else:
            # Retry transient transfer errors (up to 4 attempts with backoff) before reporting failure.
            data, last = None, None
            for wait in (0, 5, 15, 45):
                time.sleep(wait)
                try:
                    data = self.client.call('GET', '/v1/code/' + sha, timeout=300, raw=True)
                    break                                    # full payload received (sha mismatch is not retried)
                except Exception as e:  # noqa: BLE001     # retry transient network drops
                    last = f'{type(e).__name__}: {str(e)[:120]}'
            if data is None:
                return None, f'{last} after 4 tries'
        if hashlib.sha256(data).hexdigest() != sha:
            return None, 'sha256 mismatch'
        if os.path.exists(cache):
            os.utime(cache)
        else:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(cache + '.tmp', cache)
            self._drop_old_snapshots()
        return data, None

    def _drop_old_snapshots(self):
        """Delete the snapshots that nothing here has used for three days. The Hub has those of its jobs. One with an `.applied` file
        is the record of a version up to 3.4.1."""
        for name in os.listdir(d := self.path('code')):
            path = os.path.join(d, name)
            with contextlib.suppress(OSError):
                if name.endswith('.tgz') and time.time() - os.stat(path).st_mtime > 3 * 86400 and not os.path.exists(path[:-4] + '.applied'):
                    os.unlink(path)

    def _snapshot_files(self, sha):
        """({path: (sha256, mode)}, error) of a packed snapshot. It stays in memory, because every start of a job compares it with the disk."""
        import io
        import tarfile
        known = self.__dict__.setdefault('_snapshots', {})
        if sha not in known:
            data, err = self._fetch_code(sha)
            if err:
                return {}, err
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
                files = self._tar_files(tf)
            while len(known) > 15 or known and sum(map(len, known.values())) > 50_000:
                known.pop(next(iter(known)))
            known[sha] = files
        return known[sha], None

    def _sync_code(self, sha, c=None, place='', sent=()):
        """Fetch a packed snapshot and bring its files to `place`. Return an error or None."""
        import io
        import tarfile
        try:
            files, err = self._snapshot_files(sha)
            return err or self._apply(files, lambda: tarfile.open(fileobj=io.BytesIO(self._fetch_code(sha)[0]), mode='r:gz'), c, place, sent)[1]
        except Exception as e:  # noqa: BLE001
            return f'{type(e).__name__}: {e}'[:200]

    def _holds_snapshot(self, root, sha):
        """True if `root` has every file of the snapshot with the same content."""
        files, err = self._snapshot_files(sha) if sha else ({}, 'no snapshot')
        return not err and all(self._content_sha(os.path.join(root, name)) == want for name, (want, _) in files.items())
