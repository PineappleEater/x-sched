"""The code that jobs bring along: checked, kept as `<sha>.tgz`, and deleted when no job needs it any more."""
from __future__ import annotations

import base64
import collections
import hashlib
import io
import os
import tarfile

CODE_GC_KEEP_S = 3 * 86400.0


class HubCodeMixin:
    def code_path(self, sha):
        return os.path.join(os.path.expanduser(self.cfg.get('code_dir', '~/.xkernel/code')), sha + '.tgz')

    def gc_code_snapshots(self, now):
        keep_s = float(self.cfg.get('code_gc_keep_s', CODE_GC_KEEP_S))
        if keep_s <= 0:
            return 0
        cdir = os.path.expanduser(self.cfg.get('code_dir', '~/.xkernel/code'))
        if not os.path.isdir(cdir):
            return 0
        active = set()
        for t in self.tasks.values():
            th = t.hdr or {}
            if th.get('code_sha'):
                active.add(th['code_sha'])
            if th.get('git_diff_sha'):
                active.add(th['git_diff_sha'])
        removed, freed = 0, 0
        for name in os.listdir(cdir):
            if not name.endswith('.tgz'):
                continue
            sha = name[:-4]
            if sha in active:
                continue
            fp = os.path.join(cdir, name)
            try:
                st = os.stat(fp)
                if now - st.st_mtime > keep_s:
                    os.unlink(fp)
                    removed += 1
                    freed += st.st_size
                    c = self.__dict__.get('_code_bytes')
                    if isinstance(c, dict):
                        c.pop(sha, None)
                    cm = self.__dict__.get('_code_members')
                    if isinstance(cm, dict):
                        cm.pop(sha, None)
            except OSError:
                continue
        if removed:
            self.log('code_gc', removed=removed, freed_mb=round(freed / 1e6, 2))
        return removed

    @staticmethod
    def validate_code_archive(data: bytes) -> frozenset[str]:
        members = set()
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tf:
            for m in tf:
                raw = str(m.name or '')
                s = raw.replace('\\', '/')
                while s.startswith('./'):
                    s = s[2:]
                s_clean = s.rstrip('/')
                if not s_clean or s_clean == '.':
                    if m.isdir():
                        continue
                    raise ValueError('code snapshot unsafe path ' + raw)
                if s.startswith('/') or (len(s) >= 2 and s[1] == ':'):
                    raise ValueError('code snapshot unsafe path ' + raw)
                parts = [p for p in s_clean.split('/') if p and p != '.']
                if not parts or any(p == '..' for p in parts):
                    raise ValueError('code snapshot unsafe path ' + raw)
                if not (m.isfile() or m.isdir()):
                    raise ValueError('code snapshot unsafe path ' + raw)
                for i in range(1, len(parts) + 1):
                    members.add('/'.join(parts[:i]))
        return frozenset(members)

    def put_code(self, sha, b64):
        data = base64.b64decode(b64)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('code snapshot sha256 mismatch')
        members = self.validate_code_archive(data)
        p = self.code_path(sha)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(p):
            with open(p + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(p + '.tmp', p)
        self.__dict__.setdefault('_code_bytes', {})[sha] = len(data)
        self.__dict__.setdefault('_code_members', {})[sha] = members
        return dict(sha=sha, bytes=len(data))

    def code_bytes(self, sha):
        """Return cached size in bytes of code snapshot <sha>.tgz, or 0 if absent."""
        c = self.__dict__.setdefault('_code_bytes', {})
        if sha not in c:
            try:
                c[sha] = os.path.getsize(self.code_path(sha))
            except OSError:
                return 0
        return c[sha]

    def code_members(self, sha) -> frozenset[str]:
        cm = self.__dict__.setdefault('_code_members', {})
        if sha not in cm:
            try:
                with open(self.code_path(sha), 'rb') as f:
                    cm[sha] = self.validate_code_archive(f.read())
            except (OSError, ValueError):
                return frozenset()
        return cm[sha]

    def code_pools(self):
        """Map code_sha -> pools that have already cached and started a task with that snapshot."""
        out = collections.defaultdict(set)
        for a in self.attempts.values():
            t = self.tasks.get(a.task)
            sha = t.hdr.get('code_sha') if t else None
            if sha and a.started_ts and not (a.reason or '').startswith('lost: code snapshot'):
                p = self.pool_of.get(a.host)                 # Count host-local pool only (agents cache in local home)
                if p:
                    out[sha].add(p)
        return out
