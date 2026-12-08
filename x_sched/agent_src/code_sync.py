"""Workspace code snapshot and git-mirror synchronization with safe symlink and tar extraction."""
from __future__ import annotations

import hashlib, os, re, subprocess, threading, time


class CodeSyncMixin:
    """Git bare-mirror sync, hub tarball code snapshots, and path-traversal/symlink safety checks."""

    def _code_sig(self, c):
        gc = str(c.get('git_commit') or '').strip()
        gd = str(c.get('git_diff_sha') or '').strip()
        cs = str(c.get('code_sha') or '').strip()
        if gc:
            return 'git-' + gc[:16] + ('-' + gd[:12] if gd else '') + ('-' + cs[:12] if cs and not gd else '')
        return cs

    def _read_head_sig(self):
        try:
            return open(self.path('code', 'HEAD.sig')).read().strip()
        except OSError:
            return ''

    def _code_is_ready(self, c, csig):
        if not csig:
            return True
        if c.get('git_commit'):
            return os.path.exists(self.path('code', csig + '.applied')) and self._read_head_sig() == csig
        return os.path.exists(self.path('code', csig + '.applied'))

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

    def _apply_tar_stream(self, tf):
        """Atomically extract tarfile stream into self.work (skip unchanged files so open files and untracked outputs stay untouched)."""
        work = os.path.realpath(self.work)
        n = 0
        for m in tf:
            if not m.isfile():
                continue
            dst, perr = self._prepare_safe_code_dst(work, m.name)
            if perr:
                return None, perr
            if os.path.islink(dst):
                os.unlink(dst)
            fobj = tf.extractfile(m)
            if fobj is None:
                continue
            body = fobj.read()
            try:
                if open(dst, 'rb').read() == body:
                    continue
            except OSError:
                pass
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + '.xk-tmp', 'wb') as f:
                f.write(body)
            os.chmod(dst + '.xk-tmp', m.mode & 0o777 or 0o644)
            os.replace(dst + '.xk-tmp', dst)
            n += 1
        return n, None

    def _sync_git_commit(self, commit):
        """Extract commit from local bare mirror (~/.xkernel/git-mirror/*.git) into self.work; return (found_in_mirror, err)."""
        import tarfile
        if not re.fullmatch(r'[0-9a-f]{7,40}', commit or ''):
            return False, 'invalid commit'
        mirror = self._find_git_mirror()
        if not mirror:
            return False, 'no local git mirror'
        chk = subprocess.run(['git', '--git-dir', mirror, 'cat-file', '-e', commit + '^{commit}'],
                             capture_output=True, timeout=10)
        if chk.returncode != 0:
            return False, f'commit {commit[:12]} not in mirror'
        p = subprocess.Popen(['git', '--git-dir', mirror, 'archive', '--format=tar', commit],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = None
        try:
            with tarfile.open(fileobj=p.stdout, mode='r|') as tf:
                _n, err = self._apply_tar_stream(tf)
        except Exception as e:  # noqa: BLE001
            err = f'{type(e).__name__}: {e}'[:200]
        finally:
            try:
                p.stdout.close()
            except OSError:
                pass
            rc = p.wait(timeout=120)
            stderr = p.stderr.read().decode(errors='replace')[-160:]
            p.stderr.close()
        if err:
            return True, err
        if rc != 0:
            return True, f'git archive rc={rc}: {stderr}'
        return True, None

    def sync_job_code(self, c):
        """Prefer local bare git mirror (git_commit + git_diff_sha) for fast workspace sync; fall back to code_sha if commit is absent."""
        csig = self._code_sig(c)
        if not csig:
            return None
        with self.lock:
            apply_lk = self.__dict__.setdefault('_code_apply_lock', threading.Lock())
        with apply_lk:
            if self._code_is_ready(c, csig):
                return None
            gc = str(c.get('git_commit') or '').strip()
            gd = str(c.get('git_diff_sha') or '').strip()
            cs = str(c.get('code_sha') or '').strip()
            if gc:
                found, gerr = self._sync_git_commit(gc)
                if found and gerr:
                    return gerr
                if found:
                    if gd:
                        derr = self._sync_code(gd, force=True)
                        if derr:
                            return 'git diff ' + derr
                    os.makedirs(self.path('code'), exist_ok=True)
                    open(self.path('code', 'HEAD.sig'), 'w').write(csig)
                    open(self.path('code', csig + '.applied'), 'w').write('git')
                    return None
                if not cs:
                    return gerr or f'commit {gc[:12]} unavailable and no code_sha fallback'
            err = self.sync_code(cs) if cs else None
            if err:
                return err
            if gd and gd != cs:
                derr = self._sync_code(gd, force=True)
                if derr:
                    return 'git diff ' + derr
            if gc:
                os.makedirs(self.path('code'), exist_ok=True)
                open(self.path('code', 'HEAD.sig'), 'w').write(csig)
                open(self.path('code', csig + '.applied'), 'w').write('fallback')
            return None

    def _prep_code(self, c):
        err = self.sync_job_code(c)
        with self.lock:
            if self.waiting.pop(c['attempt'], None) is None:
                return                                   # killed or drained while waiting
            if err:      # download/verify failed: return to hub as lost without consuming retries
                self.acks.add(c['id']) if c.get('id') else None
                self.emit('exit', attempt=c['attempt'], rc=None, reason='lost: code snapshot ' + err)
                return
            self.handle(dict(c, _code_ready=True))

    def sync_code(self, sha):
        with self.lock:
            lk = self.__dict__.setdefault('_code_locks', {}).setdefault(sha, threading.Lock())
        with lk:                                         # deduplicate concurrent downloads of the same snapshot
            return self._sync_code(sha)

    def _sync_code(self, sha, force=False):
        """Fetch <sha>.tgz snapshot from hub (cached locally), verify sha256, and atomically extract changed files into self.work."""
        import io, tarfile
        cache = self.path('code', sha + '.tgz')
        done = self.path('code', sha + '.applied')
        if os.path.exists(done) and not force:
            return None
        try:
            if os.path.exists(cache):
                data = open(cache, 'rb').read()
            else:
                # Retry transient transfer errors (up to 4 attempts with backoff) before reporting failure.
                data, last = None, None
                for i, wait in enumerate((0, 5, 15, 45)):
                    time.sleep(wait)
                    try:
                        data = self.client.call('GET', '/v1/code/' + sha, timeout=300, raw=True)
                        break                                    # full payload received (sha mismatch is not retried)
                    except Exception as e:  # noqa: BLE001     # retry transient network drops
                        last = f'{type(e).__name__}: {str(e)[:120]}'
                if data is None:
                    return f'{last} after 4 tries'
            if hashlib.sha256(data).hexdigest() != sha:
                return 'sha256 mismatch'
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            if not os.path.exists(cache):
                with open(cache + '.tmp', 'wb') as f:
                    f.write(data)
                os.replace(cache + '.tmp', cache)
            with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
                n, err = self._apply_tar_stream(tf)
            if err:
                return err
            open(done, 'w').write(str(n))
            return None
        except Exception as e:  # noqa: BLE001
            return f'{type(e).__name__}: {e}'[:200]
