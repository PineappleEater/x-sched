"""What happens to a job whose attempt has failed, was lost or was stopped: it starts again, or it ends as failed."""
from __future__ import annotations

import re

from .lifecycle import transition_task

_CRED_FAIL_RE = re.compile(
    r'\.secrets|secret|credential|api[_ -]?key|deepseek\.env|openai\.env|missing.*key|no such file.*\.env|key not found',
    re.I,
)
# The agent found that the node lacks memory, a module, or a file of the project. For a missing command, the exit code says so.
_NODE_LACKS = ('GPU_OOM', 'CO_LOCATION_OOM', 'HOST_OOM', 'IMPORT_ERR', 'CODE_MISSING_FILE')
_NO_COMMAND = (126, 127)
EARLY_S = 600.0                     # A job that stops this early has hardly written anything worth keeping
_KILLED = (-1, 137, 143)            # vanished, for example because the node restarted; SIGKILL; SIGTERM
SENT_CODE = 'On other nodes than the one it was submitted from, it runs the code as it was sent. To run a changed version, submit the job again.'


class HubRerunMixin:
    """A job runs once, unless whoever submitted it allows more runs with `# max_retries=`.

    By the time it fails, a job may have written checkpoints and results, and another run from the start would replace them. There are
    two exceptions: a job that did not get far because its node lacks something, and one that continues where it was."""

    def oom_free(self, a):
        """Do not consume retries on HOST_OOM protection kills up to 3 times per task (cap avoids infinite loops)."""
        if 'HOST_OOM' not in (a.reason or ''):
            return False
        return sum(1 for x in self.attempts.values() if x.task == a.task and 'HOST_OOM' in (x.reason or '')) <= 3

    @staticmethod
    def _continues(t, a):
        """Whether a job that runs once goes on after this attempt: it is made to be stopped and started again, and did not fail by itself."""
        return t.max_retries <= 0 and (t.resumable or t.filler) and (a.state == 'lost' or a.rc in _KILLED or 'OOM' in (a.reason or '')[:40])

    def _had_its_run(self, t, a, now):
        if t.max_retries > 0 or not a.started_ts or a.state == 'preempted' or self._continues(t, a):
            return False
        lacks = (a.reason or '').startswith(_NODE_LACKS) or a.rc in _NO_COMMAND
        return not (lacks and (a.finished_ts or now) - a.started_ts < EARLY_S)

    def item_used_a_try(self, t, a):
        """Whether the item that a worker had in hand counts as tried when the worker ends."""
        if a.state == 'preempted' or self._continues(t, a):
            return False
        return t.max_retries <= 0 or a.state != 'lost' and not self.oom_free(a)

    def _queue_again(self, t, now, reason):
        transition_task(t, 'pending', now=now, reason=reason, allow_same=True)
        self.db.put_task(t)
        self.dirty = True

    def run_again_or_give_up(self, t, a, now, is_api, stage_fail):
        """Decide how a job goes on whose attempt did not succeed."""
        if is_api and a.state != 'preempted':        # Each run may cost money, so each one counts
            if a.started_ts:
                t.tries += 1
            else:
                t.status.api_dispatches = max(0, int(t.status.api_dispatches or 0) - 1)
            if t.tries > t.max_retries:
                self.log('API_RETRY_CAP_EXCEEDED', task=t.id, tries=t.tries, max_retries=t.max_retries,
                         state=a.state, reason=(a.reason or '')[:160])
                return self._give_up(t, a.host, now, 'api_retry_cap_exceeded')
        # An early non-zero exit (excluding HOST_OOM) indicates host/env incompatibility: exclude host and re-queue.
        quick = a.state == 'failed' and 'HOST_OOM' not in a.reason and not self._continues(t, a) and a.started_ts and (a.finished_ts or now) - a.started_ts < (
            self.cfg.get('quick_fail_s', 120) if t.max_retries > 0 else EARLY_S)
        if stage_fail and a.state == 'failed':
            # Transient Colab stage/env errors (rc 76/79): re-queue without consuming retries; family backoff diverts to local hosts.
            return self._queue_again(t, now, 'colab_stage_fail')
        if self._had_its_run(t, a, now):
            return self._give_up(t, a.host, now, 'ran_once')
        if a.state == 'failed' and a.reason.startswith(('GPU_OOM', 'CO_LOCATION_OOM')) and self.gpu_oom_escalate(t, a, now):
            return None
        # Global hard cap on failed/lost attempts (excludes preemptions; reset by op_retry) to stop infinite retry storms.
        if a.state in ('failed', 'lost') and not self.oom_free(a):
            bad_n = int(t.status.bad_attempts or 0) + 1
            t.status.bad_attempts = bad_n
            cap = int(self.cfg.get('max_total_attempts', max(12, (t.max_retries + 1) * 4)))
            if bad_n >= cap:
                self.log('ATTEMPT_CAP_EXCEEDED', task=t.id, bad_attempts=bad_n, cap=cap, reason=(a.reason or '')[:160])
                return self._give_up(t, a.host, now, 'attempt_cap_exceeded')
        ps_info = t.status.pin_softened
        if (a.state == 'failed' and t.pools is None and isinstance(ps_info, dict)
                and ps_info.get('orig') and self.pool_of.get(a.host) not in ps_info['orig']
                and (_CRED_FAIL_RE.search(a.reason or '')
                     or (quick and (is_api or 'sealed_data' in (ps_info.get('tokens') or []))))):
            orig_pools = list(ps_info['orig'])
            t.pools = orig_pools
            t.status.pin_restored = dict(orig=orig_pools, failed_host=a.host, reason=(a.reason or '')[:160], ts=round(now))
            t.status.clear_field('pin_softened')
            self.log('PIN_SOFTEN_RESTORED', task=t.id, orig=orig_pools, failed_host=a.host, reason=(a.reason or '')[:160])
            return self._queue_again(t, now, 'pin_soften_restored')
        if quick:
            if self.exclude_host(t, a.host, 'quick fail ' + a.reason, now, fail_if_none=False):
                return self._queue_again(t, now, 'quick_fail_requeue')
            if a.rc in _NO_COMMAND:                  # This host will not find it next time either
                t.tries = t.max_retries
        if a.state == 'failed' and not self.oom_free(a) and not is_api and not self._continues(t, a):
            t.tries += 1
        if t.tries > t.max_retries:
            return self._give_up(t, a.host, now, 'retries_exhausted')
        return self._queue_again(t, now, f'requeue:{a.state}')
