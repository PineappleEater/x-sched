"""Family circuit breaker component composed onto Hub as `hub.breaker`.

Holds a task family when repeated identical failures hit threshold within a window,
auto-resumes on post-hold success (with debounce and exclusions for import/code/perf/manual
holds), and prunes stale holds once no active tasks remain.
"""
from __future__ import annotations

import collections
import json
import os
import re
import time
from typing import Callable

from .schema import TERMINAL


def _family_hold_submit_warning(family, fam_hold):
    """Return a clear submit warning when a newly submitted task inherits an active family_hold."""
    if not family or not isinstance(fam_hold, dict):
        return ''
    h = fam_hold.get(family)
    if not isinstance(h, dict):
        return ''
    reason = str(h.get('reason') or 'previous failure').strip()[:160]
    return (
        f"FAMILY_HOLD_ACTIVE: family={family} is currently held ({reason}); "
        f"this job is queued but will not dispatch until you run: xctl family resume {family}"
    )


class FamilyBreaker:
    """Self-contained per-family circuit breaker with JSON hold persistence."""

    def __init__(
        self,
        cfg: dict,
        hold_path: str,
        *,
        log_fn: Callable[..., None] | None = None,
        alert_fn: Callable[..., None] | None = None,
        mark_dirty: Callable[[], None] | None = None,
    ):
        self.cfg = cfg
        self.hold_path = hold_path
        self._log = log_fn or (lambda *a, **kw: None)
        self._alert = alert_fn or (lambda *a, **kw: None)
        self._mark_dirty = mark_dirty or (lambda: None)
        self.fam_fail: dict[tuple[str, str], list[float]] = {}
        self.fam_auto: dict[str, list[float]] = {}
        try:
            with open(self.hold_path) as f:
                self.fam_hold: dict[str, dict] = json.load(f)
        except (OSError, ValueError):
            self.fam_hold = {}

    def save_hold(self) -> None:
        if not self.hold_path:
            return
        tmp = self.hold_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(self.fam_hold, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.hold_path)

    def _clear_fail_history(self, family: str) -> None:
        for k in [k for k in self.fam_fail if k[0] == family]:
            self.fam_fail.pop(k)

    @staticmethod
    def _cause(reason: str) -> str:
        """The same text for failures that count as the same. Paths of the agent differ from node to node, and numbers from try to try."""
        if reason.startswith(('IMPORT_ERR', 'CODE_MISSING_FILE')):
            return reason[:160]
        text = re.sub(r""" \[log: .*|\S+/scripts/\S+: line \d+: |[^\s'"]*/agent-[^/\s'"]+/""", '', reason)
        return re.sub(r'(?<!\d)(?<!^rc=)\d+', '#', text)[:80]

    def record_failure(self, t, a, now: float) -> None:
        """Trip the family circuit breaker if repeated identical failures exceed threshold."""
        if not t or not t.family or t.family in self.fam_hold:
            return
        raw_reason = a.reason or ''
        imp = raw_reason.startswith('IMPORT_ERR')
        cmf = raw_reason.startswith('CODE_MISSING_FILE')
        dur = (a.finished_ts or now) - a.started_ts if a.started_ts else 1e9
        quick = (not imp and not cmf and 'HOST_OOM' not in raw_reason
                 and 0 <= dur < float(self.cfg.get('quick_fail_s', 120)))
        reason = self._cause(raw_reason)
        k = (t.family, reason)
        if imp or cmf:
            win, need = 86400, int(self.cfg.get('import_breaker_n', 2))
        elif quick:
            win, need = 3600, min(int(self.cfg.get('breaker_n', 20)), int(self.cfg.get('quick_breaker_n', 3)))
        else:
            win, need = 3600, int(self.cfg.get('breaker_n', 20))
        ts = [x for x in self.fam_fail.get(k, []) if now - x < win] + [now]
        self.fam_fail[k] = ts
        if len(ts) < need:
            return
        kind_kw = {'kind': 'import'} if imp else ({'kind': 'code_missing'} if cmf else ({'kind': 'quick'} if quick else {}))
        self.fam_hold[t.family] = dict(
            since=now, reason=reason, detail=raw_reason[:160], n=len(ts), line=t.line, card=t.hdr.get('card', ''), example=a.id,
            **kind_kw,
        )
        self.save_hold()
        self._log(
            'FAMILY_BREAKER', family=t.family, reason=reason, n=len(ts), line=t.line,
            card=t.hdr.get('card', ''), kind=kind_kw.get('kind', 'repeat'),
        )
        if cmf:
            detail = reason.split(': ', 1)[-1]
            missing_rel = detail.split(' | ', 1)[0].strip()
            self._alert(
                f"Family {t.family} ({t.line}, card {t.hdr.get('card', '') or '?'}) failed {len(ts)} times (e.g. {a.id}): "
                f"code snapshot missing {missing_rel}; add # code={missing_rel} (not a storage I/O issue). "
                f"Family held; resume after fixing: xctl family resume {t.family}",
                'all',
            )
        elif imp:
            detail = reason.split(': ', 1)[-1]
            m_mod = re.search(r"No module named ['\"]([^'\"]+)['\"]", detail)
            mod_hint = f"module {m_mod.group(1)}" if m_mod else detail
            self._alert(
                f"Family {t.family} ({t.line}, card {t.hdr.get('card', '') or '?'}) failed {len(ts)} times with import error: {detail} (e.g. {a.id}). "
                f"Check # code= or # env= ({mod_hint}; not a storage I/O issue). "
                f"Family held; resume after fixing: xctl family resume {t.family}",
                'all',
            )
        elif quick:
            self._alert(
                f"Family {t.family} ({t.line}, card {t.hdr.get('card', '') or '?'}) failed quickly {len(ts)} times (<120s, reason: {reason}, e.g. {a.id}); "
                f"family auto-held. Check CLI args/paths/env, then run: xctl family resume {t.family}",
                'all',
            )

    def autoresume(self, t, a, now: float) -> None:
        """Auto-resume a held family if a member succeeds (rc=0) after the hold timestamp.

        Never auto-resumes import/code_missing/perf holds or manual holds, and debounces after
        2 auto-resumes within 24h so persistent issues require explicit `xctl family resume`.
        """
        h = self.fam_hold.get(t.family) if t and t.family else None
        if not h or h.get('kind') in ('import', 'code_missing', 'perf') or h.get('reason') == 'manual' or now <= h.get('since', now):
            return
        hist = [x for x in self.fam_auto.get(t.family, []) if now - x < 86400]
        if len(hist) >= 2:
            return
        self.fam_auto[t.family] = hist + [now]
        self.fam_hold.pop(t.family, None)
        self._clear_fail_history(t.family)
        self.save_hold()
        self._mark_dirty()
        self._log(
            'FAMILY_AUTO_RESUME', family=t.family, line=t.line, task=t.id, attempt=a.id,
            held_reason=h.get('reason', ''), held_n=h.get('n', 0),
        )
        self._alert(
            f"Family {t.family} ({t.line}) auto-resumed after {t.id} ({a.id}) succeeded "
            f"(previous hold: {h.get('reason', '')[:60]}, n={h.get('n', 0)}). Auto-resume caps at 2 per 24h; otherwise run: xctl family resume",
            'all',
        )

    def prune_stale_holds(self, tasks: dict, attempts: dict, now: float) -> int:
        """Prune non-manual family holds once no active tasks remain (immediately if all cancelled, else after hold_orphan_ttl_s)."""
        if not self.fam_hold:
            return 0
        ttl_s = float(self.cfg.get('hold_orphan_ttl_s', 1800.0))
        by_fam = collections.defaultdict(list)
        for t in tasks.values():
            if t.family:
                by_fam[t.family].append(t)
        newer_success = {}
        for a in (attempts or {}).values():
            t = tasks.get(a.task)
            h = self.fam_hold.get(t.family) if t else None
            if (h and a.state == 'done' and a.rc == 0
                    and float(a.finished_ts or 0) > float(h.get('since') or now)):
                prior = newer_success.get(t.family)
                if prior is None or a.finished_ts > prior[1].finished_ts:
                    newer_success[t.family] = t, a
        for t, a in newer_success.values():
            self.autoresume(t, a, now)
        pruned = []
        for fam, h in list(self.fam_hold.items()):
            if (h or {}).get('reason') == 'manual':
                continue
            ts = by_fam.get(fam, ())
            if any(t.state not in TERMINAL for t in ts):
                continue
            if ts and all(t.state == 'cancelled' for t in ts):
                pruned.append((fam, 'all_cancelled'))
                continue
            last_ts = max([float((h or {}).get('since') or 0.0)] + [
                float(getattr(t, 'finished_ts', 0) or getattr(t, 'submit_ts', 0) or 0.0) for t in ts
            ])
            if now - last_ts >= ttl_s:
                pruned.append((fam, 'orphan_ttl'))
        if pruned:
            for fam, why in pruned:
                self.fam_hold.pop(fam, None)
                self._clear_fail_history(fam)
                self._log('FAMILY_HOLD_PRUNED', family=fam, reason=why)
            self.save_hold()
        return len(pruned)

    def tripped(self, family: str) -> bool:
        """True if repeated failures, and not a person or the GPU guard, put this family on hold."""
        return bool((self.fam_hold.get(family) or {}).get('n'))

    def hopeless(self, t, a) -> bool:
        """True if this attempt failed for the reason that put its family on hold: another try would only start, and fail, after a fix."""
        return self.tripped(t.family) and self.fam_hold[t.family].get('reason') == self._cause(a.reason or '')

    def explain(self, family: str) -> str:
        """Why jobs of this family do not start, and how to go on. '' if they are not on hold."""
        h = self.fam_hold.get(family)
        if not h:
            return ''
        last = re.sub(r'^rc=| \[log: .*', lambda m: 'exit code ' if m[0] == 'rc=' else '', str(h.get('detail') or h.get('reason')))
        why = f"{h['n']} attempts failed the same way, the last one with {last}" if h.get('n') else h.get('reason')
        return f'jobs of the family {family} are on hold: {why}. When the cause is fixed, run: x-sched ctl family resume {family}'

    def clear_orphan_on_cancel(self, fam: str, tasks: dict, why: str = 'cancelled_no_active_tasks') -> bool:
        """Clear a hold that no waiting task needs: when the last one is cancelled, or before a new one is submitted. Manual holds stay."""
        h = self.fam_hold.get(fam) if fam else None
        if not h or h.get('reason') == 'manual':
            return False
        if not any(x.state not in TERMINAL for x in tasks.values() if x.family == fam):
            self.fam_hold.pop(fam, None)
            self._clear_fail_history(fam)
            self.save_hold()
            self._log('FAMILY_HOLD_PRUNED', family=fam, reason=why)
            return True
        return False

    def resume(self, family: str) -> dict:
        gone = self.fam_hold.pop(family, None)
        self._clear_fail_history(family)
        self.save_hold()
        self._mark_dirty()
        self._log('FAMILY_RESUME', family=family)
        return dict(family=family, resumed=bool(gone))

    def hold(self, family: str, reason: str | None = None, kind: str | None = None, now: float | None = None) -> dict:
        rec = dict(since=time.time() if now is None else float(now), reason=str(reason or 'manual')[:200], n=0)
        if kind:
            rec['kind'] = str(kind)[:32]
        self.fam_hold[family] = rec
        self.save_hold()
        self._log('FAMILY_HOLD', family=family, reason=rec['reason'], **({'kind': rec['kind']} if kind else {}))
        return dict(family=family, held=True, **({'kind': rec['kind']} if kind else {}))
