"""Global cloud-storage (Drive) write-lease & rate-limit backoff coordinator.

Composed onto `Hub` as `hub.drive` (explicit state + callbacks, no mixin coupling).
"""
from __future__ import annotations

import time
from typing import Callable


class DriveLeaseCoordinator:
    """Coordinate bounded concurrent cloud-storage writes and global/per-host backoff."""

    def __init__(
        self,
        cfg: dict,
        *,
        log_fn: Callable[..., None] | None = None,
        mark_dirty: Callable[[], None] | None = None,
    ):
        self.cfg = cfg
        self._log = log_fn or (lambda *a, **kw: None)
        self._mark_dirty = mark_dirty or (lambda: None)
        self.leases: dict[str, dict] = {}
        self.backoff: dict = {'until': 0.0, 'level': 0, 'last_hit': 0.0, 'hits': 0, 'reason': '', 'by': ''}
        self.host_backoff: dict[str, dict] = {}

    def drive_write_max(self) -> int:
        rc = self.cfg.get('relay') or {}
        return max(1, int(self.cfg.get('drive_write_max', rc.get('drive_write_max', 2))))

    def prune(self, now: float) -> None:
        dead = [lid for lid, row in self.leases.items() if float(row.get('expires_ts') or 0) <= now]
        for lid in dead:
            self.leases.pop(lid, None)
        bo = self.backoff
        if bo['last_hit'] and (now - bo['last_hit']) > 3600:
            bo['level'] = 0
        for hk in list(self.host_backoff):
            row = self.host_backoff[hk]
            if float(row.get('until') or 0) <= now and row.get('last_hit') and (now - float(row['last_hit'])) > 3600:
                self.host_backoff.pop(hk, None)

    def snapshot(self, now: float | None = None) -> dict:
        now = time.time() if now is None else float(now)
        self.prune(now)
        bo = self.backoff
        rem = max(0.0, float(bo['until']) - now)
        holders = [
            dict(
                id=lid,
                holder=row['holder'],
                line=row['line'],
                host=row['host'],
                what=row['what'],
                since=round(row['since'], 1),
                age_s=round(max(0.0, now - row['since']), 1),
                ttl_s=round(max(0.0, row['expires_ts'] - now), 1),
            )
            for lid, row in sorted(self.leases.items(), key=lambda kv: kv[1]['since'])
        ]
        hbo_view = {}
        for hk, row in sorted(self.host_backoff.items()):
            hrem = max(0.0, float(row.get('until') or 0) - now)
            if hrem > 0:
                hbo_view[hk] = dict(
                    until=round(float(row['until']), 1),
                    remaining_s=round(hrem, 1),
                    reason=row.get('reason') or '',
                    by=row.get('by') or '',
                    hits=int(row.get('hits') or 0),
                )
        return dict(
            ok=True,
            max_slots=self.drive_write_max(),
            used=len(holders),
            holders=holders,
            backoff_until=round(float(bo['until']), 1) if rem > 0 else 0.0,
            backoff_remaining_s=round(rem, 1),
            backoff_reason=bo['reason'] if rem > 0 else '',
            backoff_by=bo['by'] if rem > 0 else '',
            backoff_hits=int(bo['hits']),
            host_backoffs=hbo_view,
        )

    def relay_gate(self, now: float | None = None) -> tuple[bool, int, int]:
        now = time.time() if now is None else float(now)
        self.prune(now)
        bo_until = float(self.backoff['until'])
        return (now >= bo_until, self.drive_write_max(), len(self.leases))

    def relay_rate_limit(self, src: str, err: str, now: float | None = None, scope: str = 'global') -> dict:
        now = time.time() if now is None else float(now)
        payload = {'action': 'backoff', 'by': f'relay:{src}', 'reason': str(err or '')[:180], 'scope': scope}
        if scope == 'host':
            host_alias = ((self.cfg.get('pools') or {}).get(src) or {}).get('ssh') or str(src).removeprefix('pool:')
            payload['host'] = host_alias
        return self.op_lease(payload, now)

    def op_lease(self, data: dict, now: float) -> dict:
        self.prune(now)
        act = str((data or {}).get('action') or 'status').strip().lower()
        bo = self.backoff
        if act == 'status':
            return self.snapshot(now)
        if act == 'backoff':
            scope = str(data.get('scope') or 'global').strip().lower()
            if scope == 'host':
                host = str(data.get('host') or data.get('by') or 'unknown').strip()[:64]
                row = self.host_backoff.setdefault(
                    host, {'until': 0.0, 'level': 0, 'last_hit': 0.0, 'hits': 0, 'reason': '', 'by': ''},
                )
                if row['last_hit'] and (now - row['last_hit']) > 3600:
                    row['level'] = 0
                row['hits'] = int(row['hits']) + 1
                row['last_hit'] = now
                base_s = float(data.get('wait_s') or min(3600.0, 600.0 * (2 ** min(row['level'], 4))))
                row['level'] = min(int(row['level']) + 1, 4)
                explicit_until = float(data.get('until_ts') or 0.0)
                target_until = max(now + max(10.0, base_s), explicit_until)
                row['until'] = max(float(row['until']), target_until)
                row['reason'] = str(data.get('reason') or '429 automated queries (proxy egress)')[:200]
                row['by'] = str(data.get('by') or data.get('holder') or host)[:80]
                self._log('DRIVE_EGRESS_BACKOFF', host=host, by=row['by'], wait_s=round(row['until'] - now, 1), hits=row['hits'], reason=row['reason'])
                self._mark_dirty()
                return self.snapshot(now)
            if bo['last_hit'] and (now - bo['last_hit']) > 3600:
                bo['level'] = 0
            bo['hits'] = int(bo['hits']) + 1
            bo['last_hit'] = now
            base_s = float(data.get('wait_s') or min(1800.0, 180.0 * (2 ** min(bo['level'], 6))))
            bo['level'] = min(int(bo['level']) + 1, 6)
            explicit_until = float(data.get('until_ts') or 0.0)
            target_until = max(now + max(10.0, base_s), explicit_until)
            bo['until'] = max(float(bo['until']), target_until)
            bo['reason'] = str(data.get('reason') or '403 userRateLimitExceeded')[:200]
            bo['by'] = str(data.get('by') or data.get('holder') or '-')[:80]
            self._log('DRIVE_RATE_BACKOFF', by=bo['by'], wait_s=round(bo['until'] - now, 1), hits=bo['hits'], reason=bo['reason'])
            self._mark_dirty()
            return self.snapshot(now)
        if act == 'release':
            lid = str(data.get('lease_id') or data.get('id') or '').strip()
            existed = self.leases.pop(lid, None) is not None
            if existed:
                self._log('DRIVE_LEASE_RELEASED', lease_id=lid)
                self._mark_dirty()
            snap = self.snapshot(now)
            snap['released'] = existed
            return snap
        if act == 'renew':
            lid = str(data.get('lease_id') or data.get('id') or '').strip()
            ttl_s = max(30.0, min(1800.0, float(data.get('ttl_s') or 300.0)))
            row = self.leases.get(lid)
            if row is None:
                snap = self.snapshot(now)
                snap.update(ok=False, granted=False, reason='unknown_or_expired')
                return snap
            row['expires_ts'] = now + ttl_s
            snap = self.snapshot(now)
            snap.update(granted=True, lease_id=lid, expires_ts=round(row['expires_ts'], 1))
            return snap
        if act == 'acquire':
            ttl_s = max(30.0, min(1800.0, float(data.get('ttl_s') or 300.0)))
            lid = str(data.get('lease_id') or data.get('id') or '').strip() or f"dl-{int(now * 1000)}-{len(self.leases)}"
            if now < float(bo['until']) and not data.get('force'):
                snap = self.snapshot(now)
                snap.update(ok=False, granted=False, reason='rate_limit_backoff', wait_s=round(float(bo['until']) - now, 1))
                return snap
            req_host = str(data.get('host') or '').strip()[:64]
            hrow = self.host_backoff.get(req_host) if req_host else None
            if hrow and now < float(hrow.get('until') or 0) and not data.get('force'):
                snap = self.snapshot(now)
                snap.update(
                    ok=False, granted=False, reason='host_egress_backoff', host=req_host,
                    wait_s=round(float(hrow['until']) - now, 1),
                    egress_reason=hrow.get('reason') or '',
                    hint='egress IP hit Google 429 automated-queries; switch proxy egress or relay via another host',
                )
                return snap
            if lid in self.leases:
                self.leases[lid]['expires_ts'] = now + ttl_s
                snap = self.snapshot(now)
                snap.update(granted=True, lease_id=lid, expires_ts=round(self.leases[lid]['expires_ts'], 1))
                return snap
            max_slots = self.drive_write_max()
            if len(self.leases) >= max_slots:
                snap = self.snapshot(now)
                snap.update(ok=False, granted=False, reason='slots_full', wait_s=15.0)
                return snap
            row = dict(
                holder=str(data.get('holder') or 'unknown')[:80],
                line=str(data.get('line') or 'other')[:40],
                host=str(data.get('host') or 'unknown')[:64],
                what=str(data.get('what') or '')[:160],
                since=now,
                expires_ts=now + ttl_s,
            )
            self.leases[lid] = row
            self._log('DRIVE_LEASE_ACQUIRED', lease_id=lid, holder=row['holder'], line=row['line'], host=row['host'], what=row['what'])
            self._mark_dirty()
            snap = self.snapshot(now)
            snap.update(granted=True, lease_id=lid, expires_ts=round(row['expires_ts'], 1))
            return snap
        raise ValueError(f'unknown drive lease action: {act}')
