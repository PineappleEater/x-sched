"""Jobs with `# items=`: their workers take the items one by one until none is left."""
from __future__ import annotations

from .schema import ALIVE, TERMINAL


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
