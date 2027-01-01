"""TaskArray leasing, code snapshot lifecycle/GC, host exclusion, and completion mixin extracted from `hub.py`."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import tarfile
import traceback

from . import workdir
from .lifecycle import transition_task
from .schema import TERMINAL

ALIVE = ('starting', 'running')
CODE_GC_KEEP_S = 3 * 86400.0


class HubArrayMixin:
    def op_lease(self, task, worker, now):
        a, t = self.attempts.get(worker), self.tasks.get(task)
        if not a or not t or a.task != task or a.state not in ALIVE or a.draining or a.stopping or t.state in TERMINAL:
            return dict(item=None, drain=True)
        rows = self.items.get(task, [])
        for i, it in enumerate(rows):
            if it['state'] == 'todo':
                it.update(state='leased', worker=worker)
                self.db.put_item(task, i, it)
                if a.state == 'starting':
                    a.state, a.started_ts = 'running', a.started_ts or now
                    self.db.put_attempt(a)
                self.dirty = True
                return dict(item=i)
        return dict(item=None, drain=False)

    def op_item(self, task, i, worker, rc, now, elapsed=None):
        rows, t = self.items.get(task), self.tasks.get(task)
        if rows is None or not 0 <= i < len(rows):
            raise KeyError(f'no item {task}/{i}')
        it = rows[i]
        if it['state'] not in ('leased', 'todo') or (it['state'] == 'leased' and it['worker'] != worker):
            return dict(item=i, state=it['state'], ignored=True)
        if rc == 0:
            it.update(state='done', rc=0, worker=worker)
        else:
            it['tries'] += 1
            it.update(rc=rc, worker=None, state='failed' if it['tries'] > t.max_retries else 'todo')
        self.db.put_item(task, i, it)
        a = self.attempts.get(worker)
        if a:
            a.items_done += 1
            if elapsed:
                a.samples.setdefault('item_s', []).append(float(elapsed))
                a.samples['item_s'] = a.samples['item_s'][-50:]
            self.db.put_attempt(a)
        self.check_array(t, now)
        self.dirty = True
        return dict(item=i, state=it['state'])

    def check_array(self, t, now):
        rows = self.items.get(t.id) or []
        if t.state in (*TERMINAL, 'verifying_outputs') or not rows or any(r['state'] in ('todo', 'leased') for r in rows):
            return
        if any(r['state'] == 'failed' for r in rows):
            self.finish_task(t, 'failed', now)
        elif t.hdr.get('_verify_outputs'):
            attempts = [a for a in self.attempts.values() if a.task == t.id]
            if any(a.state in ALIVE for a in attempts):
                return
            self.finish_successful_task(t, self.array_output_host(t), now)
        else:
            self.finish_task(t, 'done', now)

    def could_hold(self, t, host):
        """Whether a node has enough GPUs for a job, each with enough memory. A node that the Hub has not heard of yet may."""
        mine = [s for s in self.slots.values() if s.host == host]
        if t.req.vram <= 0 or not mine and host not in self.hosts:
            return True
        return sum(s.index is not None and max(s.vram, s.cap) >= t.req.vram for s in mine) >= t.req.gpus

    def pool_viable(self, t, pool):
        for h, p in self.pool_of.items():
            if p != pool or (h == 'colab' and 'colab' not in (t.requires_cap or []) and t.id not in self.colab_auto) or not self.could_hold(t, h):
                continue
            near = set(self.pools_of.get(h, [p]))
            if all(a not in self.artifacts or near & set(self.replicas.get(a, {})) for a in t.artifacts_in):
                return True
        return False

    def look_for_inputs_again(self, t):
        """Forget which nodes lack a file in `# needs_files=`: whoever submits or retries the job may have put it there."""
        for f in workdir.placed(t.hdr, t.hdr.get('needs_files') or []):
            self.host_missing_files = {k: v for k, v in self.host_missing_files.items() if k[1] != f}
            for seen in (self.port_cool, self.port_measure_err):
                seen.pop(f'work-static:{t.line}:{f}', None)

    def node_left(self, t):
        """Whether a node that has not been ruled out could hold the job, now or later."""
        return any(self.could_hold(t, h) for h, p in self.pool_of.items() if t.pools is None or p in t.pools)

    def exclude_host(self, t, host, reason, now, fail_if_none=True):
        bad = self.pool_of.get(host, 'pool:' + host)
        left = sorted(set(t.pools if t.pools is not None else self.pool_of.values()) - {bad})
        if not fail_if_none and not any(self.pool_viable(t, p) for p in left):
            return False
        if not t.status.has('pools0'):
            t.status.set_field('pools0', t.pools)
        if t.status.excluded is None:
            t.status.excluded = {}
        t.status.excluded[host] = reason[:600]           # cut short, a reason can say the opposite
        t.pools = left
        self.db.put_task(t)
        self.log('exclude_host', task=t.id, host=host, pool=bad, reason=reason[:600], left=left)
        if not any(self.pool_viable(t, p) for p in left):
            self.log('no_viable_pool', task=t.id, excluded=t.status.excluded)
            self.finish_task(t, 'failed', now, reason='no_viable_pool')
            return False
        self.dirty = True
        return True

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

    def finish_successful_task(self, t, host, now, started_ts=None):
        self.done_host[t.id] = host
        if not t.items:
            rc0_n = int(t.status.rc0_attempts or 0) + 1
            t.status.rc0_attempts = rc0_n
            if rc0_n >= 2:
                t.status.repeat_rc0_stopped = dict(count=rc0_n, host=host, ts=round(now))
                self.log('REPEAT_RC0_GUARD', task=t.id, rc0_attempts=rc0_n, host=host, state=t.state)
                msg = (f'[REPEAT_RC0_GUARD: {t.id}] task has already exited rc=0 {rc0_n} times; '
                       f'stopped further dispatches to prevent duplicate runs/overwrites (state={t.state}); '
                       f'check output verification and archival status.')
                if hasattr(self, 'alert'):
                    self.alert(msg, host)
                if hasattr(self, 'alert_line') and t.line and t.line != 'scheduler':
                    self.alert_line(t.line, msg, where=host, dedup=f'repeat-rc0:{t.id}')
        if t.hdr.get('_verify_outputs'):
            transition_task(t, 'verifying_outputs', now=now, reason='verify_outputs', allow_same=True)
            self.db.put_task(t)
            self.dirty = True
        else:
            self.finish_task(t, 'done', now, reason='attempt_done')
        try:
            self.on_task_done(t, host, now, started_ts=started_ts)
        except Exception as exc:
            if t.state == 'verifying_outputs':
                self.fail_output_verification(t, now, self.out_pool(host), str(exc))
            else:
                traceback.print_exc()

    def finish_task(self, t, state, now, reason=''):
        transition_task(t, state, now=now, reason=reason or f'finish:{state}')
        for i, it in enumerate(self.items.get(t.id, [])):
            if state == 'cancelled' and it['state'] in ('todo', 'leased'):
                it['state'] = 'cancelled'
                self.db.put_item(t.id, i, it)
        self.db.put_task(t)
        self.log('task_' + state, task=t.id)
        self.dirty = True
