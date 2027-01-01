"""Google Cloud: the settings of a rented machine, the backends that start and delete it, and the care for it until it is gone."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Protocol

from .budget import AccountConfig, GcpBudgetLedger, Reservation, as_label
from .choice import CandidateDecision
from .prices import DEFAULT_POLICY, GpuOffering, TaskSpec

MANAGED_LABEL_KEY = 'managed-by'
MANAGED_LABEL_VAL = 'x-sched'


def build_safe_vm_spec(res: Reservation, *, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a pure-data GCP Compute Engine instance spec enforcing every cost & security redline."""
    pol = {**DEFAULT_POLICY, **(policy or {})}
    if not pol.get('require_no_service_account', True):
        raise ValueError('require_no_service_account cannot be disabled')
    if not pol.get('require_auto_delete_disks', True):
        raise ValueError('require_auto_delete_disks cannot be disabled')
    inst_name = f"xk-{as_label(res.account_id)[:8]}-{as_label(res.task_id)[:24]}-{int(res.created_ts) % 100000}"[:62].rstrip('-')
    ttl_s = int(math.ceil(res.max_runtime_s))
    guard_s = max(30, ttl_s - 120)
    startup_script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "cleanup() { sync || true; sudo poweroff || poweroff || true; }\n"
        "trap cleanup EXIT ERR INT TERM\n"
        f"timeout --signal=TERM --kill-after=30 {guard_s} /opt/xsched/run_payload.sh\n"
    )
    return {
        'project': res.project_id,
        'zone': res.zone,
        'name': inst_name,
        'machineType': f'zones/{res.zone}/machineTypes/{res.machine_type}',
        'guestAccelerators': [
            {'acceleratorType': f'zones/{res.zone}/acceleratorTypes/{res.gpu_model}', 'acceleratorCount': res.gpu_count}
        ],
        'scheduling': {
            'provisioningModel': 'STANDARD',
            'onHostMaintenance': 'TERMINATE',
            'automaticRestart': False,
            'maxRunDuration': {'seconds': str(ttl_s)},
            'instanceTerminationAction': 'DELETE',
        },
        'serviceAccounts': [],
        'networkInterfaces': [
            {'accessConfigs': [{'name': 'External NAT', 'type': 'ONE_TO_ONE_NAT'}]}
        ],
        'disks': [
            {
                'boot': True,
                'autoDelete': True,
                'initializeParams': {
                    'diskSizeGb': str(int(math.ceil(res.disk_gb))),
                    'diskType': f'zones/{res.zone}/diskTypes/{res.disk_type}',
                    'labels': {
                        MANAGED_LABEL_KEY: MANAGED_LABEL_VAL,
                        'account': as_label(res.account_id),
                        'reservation-id': as_label(res.reservation_id),
                        'expires-epoch': str(int(res.expires_ts)),
                    },
                },
            }
        ],
        'labels': {
            MANAGED_LABEL_KEY: MANAGED_LABEL_VAL,
            'account': as_label(res.account_id),
            'task-id': as_label(res.task_id),
            'reservation-id': as_label(res.reservation_id),
            'expires-epoch': str(int(res.expires_ts)),
            'pilot': 'true' if res.pilot_mode else 'false',
        },
        'metadata': {
            'items': [
                {'key': 'startup-script', 'value': startup_script},
                {'key': 'enable-oslogin', 'value': 'FALSE'},
            ]
        },
    }


class GcpBackend(Protocol):
    """Google Cloud, as the manager sees it. The first part of an answer says whether it is done. A call that raises leaves it open.

    `create_instance` may only answer False if there is no machine. `delete_instance` and `delete_disk` answer True also if
    there was nothing to delete.
    """

    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]: ...
    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]: ...
    def list_managed_instances(self, project: str) -> list[dict[str, Any]]: ...
    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]: ...
    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]: ...


class DryRunGcpBackend:
    """Strict non-billing dry-run backend: refuses live cloud creation and never incurs cost."""

    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'

    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'

    def list_managed_instances(self, project: str) -> list[dict[str, Any]]:
        return []

    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]:
        return []

    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        return False, 'DRY_RUN_NO_CLOUD_CALL'


class FakeGcpBackend:
    """In-memory deterministic GCP simulator for offline tests (zero network, zero cost)."""

    def __init__(self):
        self.instances: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.unattached_disks: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.fail_create_zones: dict[tuple[str, str], str] = {}
        self.fail_delete_once: set[str] = set()
        self.events: list[tuple[Any, ...]] = []

    def create_instance(self, spec: dict[str, Any]) -> tuple[bool, str]:
        zone = spec['zone']
        gpu_model = spec['guestAccelerators'][0]['acceleratorType'].rsplit('/', 1)[-1]
        if (zone, gpu_model) in self.fail_create_zones:
            err = self.fail_create_zones[(zone, gpu_model)]
            self.events.append(('create_failed', zone, gpu_model, err))
            return False, err
        key = (spec['project'], zone, spec['name'])
        self.instances[key] = dict(
            project=spec['project'],
            zone=zone,
            name=spec['name'],
            status='RUNNING',
            labels=dict(spec['labels']),
            auto_delete=all(d.get('autoDelete') for d in spec['disks']),
            max_run_s=int(spec['scheduling']['maxRunDuration']['seconds']),
            service_accounts=list(spec['serviceAccounts']),
        )
        self.events.append(('created', key))
        return True, 'OK'

    def delete_instance(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        if name in self.fail_delete_once:
            self.fail_delete_once.remove(name)
            self.events.append(('delete_failed_transient', name))
            return False, 'TRANSIENT_API_ERROR'
        key = (project, zone, name)
        inst = self.instances.pop(key, None)
        if inst and not inst.get('auto_delete', True):
            self.unattached_disks[(project, zone, f'{name}-boot')] = dict(
                project=project, zone=zone, name=f'{name}-boot', labels=dict(inst['labels']),
            )
        self.events.append(('deleted', key))
        return True, 'OK'

    def list_managed_instances(self, project: str) -> list[dict[str, Any]]:
        return [
            dict(v) for (proj, _, _), v in self.instances.items()
            if proj == project and v.get('labels', {}).get(MANAGED_LABEL_KEY) == MANAGED_LABEL_VAL
        ]

    def list_unattached_managed_disks(self, project: str) -> list[dict[str, Any]]:
        return [
            dict(v) for (proj, _, _), v in self.unattached_disks.items()
            if proj == project and v.get('labels', {}).get(MANAGED_LABEL_KEY) == MANAGED_LABEL_VAL
        ]

    def delete_disk(self, project: str, zone: str, name: str) -> tuple[bool, str]:
        self.unattached_disks.pop((project, zone, name), None)
        self.events.append(('disk_deleted', (project, zone, name)))
        return True, 'OK'


def _delete(call: Callable[..., tuple[bool, str]], *what: str) -> tuple[bool, str]:
    """Delete a machine or a disk. Without an answer it may still be there, and the next watchdog round asks again."""
    try:
        return call(*what)
    except Exception as e:
        return False, f'{type(e).__name__}: {e}'


class GcpLifecycleManager:
    """Manages launch, TTL watchdogs, failure teardown, settlement, and idempotent orphan reaping."""

    def __init__(self, backend: GcpBackend, ledger: GcpBudgetLedger, catalog: list[GpuOffering], *, dry_run: bool = True):
        self.backend = backend
        self.ledger = ledger
        self.catalog_by_key = {(o.machine_type, o.gpu_model): o for o in catalog if o.provisioning_model.upper() == 'STANDARD'}
        self.dry_run = bool(dry_run)

    def _offering_for(self, res: Reservation) -> GpuOffering:
        return self.catalog_by_key[(res.machine_type, res.gpu_model)]

    def launch(self, decision: CandidateDecision, task: TaskSpec, *, now: float) -> tuple[bool, Reservation, str]:
        if self.dry_run or decision.account.dry_run or not decision.account.enabled:
            res = Reservation.for_task(
                task, decision.account, decision.offering,
                reservation_id=f'dryrun-{decision.account.account_id}-{as_label(task.task_id)[:24]}-{int(now)}',
                region=decision.region, zone=decision.zone, max_runtime_s=decision.max_runtime_s,
                reserved_total_usd=decision.reserved_cost.total_usd, egress_usd_per_gb=decision.egress_usd_per_gb, now=now, pilot_mode=decision.pilot_mode,
            )
            res.state = 'DRY_RUN'
            res.reason = 'dry_run_or_disabled'
            return False, res, 'DRY_RUN_NO_CLOUD_CALL'

        res = self.ledger.reserve(
            account=decision.account,
            task=task,
            region=decision.region,
            zone=decision.zone,
            offering=decision.offering,
            max_runtime_s=decision.max_runtime_s,
            cost=decision.reserved_cost,
            egress_usd_per_gb=decision.egress_usd_per_gb,
            now=now,
            pilot_mode=decision.pilot_mode,
        )
        res.state = 'PROVISIONING'
        spec = build_safe_vm_spec(res, policy=self.ledger.policy)
        res.instance_name = spec['name']
        try:
            ok, msg = self.backend.create_instance(spec)
        except Exception as e:            # There may be a machine. Its money stays reserved until the watchdog has deleted it
            res.state, res.reason = 'CLEANUP_PENDING', f'create_unknown:{type(e).__name__}: {e}'
            return False, res, res.reason
        if not ok:
            if 'ZONE_RESOURCE_POOL_EXHAUSTED' in msg or 'STOCKOUT' in msg:
                self.ledger.record_zone_stockout(res.zone, res.gpu_model, now)
            self.ledger.settle_confirmed_delete(
                res.reservation_id,
                offering=decision.offering,
                now=now,
                never_created=True,
                reason=f'create_failed:{msg}',
            )
            return False, res, msg
        res.state = 'RUNNING'
        res.started_ts = now
        res.last_hb_ts = now
        return True, res, 'RUNNING'

    def teardown(
        self,
        reservation_id: str,
        *,
        now: float,
        reason: str,
        actual_egress_gb: float | None = None,
    ) -> tuple[bool, float]:
        """Delete the machine and its disks. Return whether they are gone, and what the run has cost or still reserves."""
        res = self.ledger.reservations[reservation_id]
        if res.settled_usd is not None:
            return True, res.settled_usd
        res.state = 'STOPPING'
        if res.vm_deleted_ts is None:
            ok, msg = _delete(self.backend.delete_instance, res.project_id, res.zone, res.instance_name)
            if not ok:
                settled = self.ledger.settle_confirmed_delete(
                    reservation_id,
                    offering=self._offering_for(res),
                    now=now,
                    reason=f'delete_failed:{msg}',
                )
                self.ledger.alerts.append(dict(
                    ts=now,
                    kind='gcp_teardown_failed_escrow_locked',
                    reservation_id=reservation_id,
                    instance=res.instance_name,
                    error=msg,
                ))
                return False, settled
            res.vm_deleted_ts = now

        res.disks_deleted = self._delete_disks_of(res)
        settled = self.ledger.settle_confirmed_delete(
            reservation_id,
            offering=self._offering_for(res),
            now=now,
            actual_egress_gb=actual_egress_gb,
            reason=reason,
        )
        return res.disks_deleted, settled

    def _delete_disks_of(self, res: Reservation) -> bool:
        try:
            disks = self.backend.list_unattached_managed_disks(res.project_id)
        except Exception:
            return False
        return all([_delete(self.backend.delete_disk, res.project_id, d['zone'], d['name'])[0] for d in disks
                    if d.get('labels', {}).get('reservation-id') == as_label(res.reservation_id)])

    def enforce_watchdogs(self, *, now: float) -> list[str]:
        """Delete the machines whose time is up, that do not answer, or that could not be deleted before. Return the reservations that are done."""
        def why_it_has_to_go(res: Reservation) -> str:
            if res.state == 'CLEANUP_PENDING':
                return 'retry_cleanup_pending'
            if res.state == 'RUNNING' and now >= res.expires_ts:
                return 'ttl_max_runtime_exceeded'
            silent = res.state == 'RUNNING' and res.last_hb_ts is not None and now - res.last_hb_ts > float(self.ledger.policy['hb_timeout_s'])
            return 'heartbeat_timeout_cleanup' if silent else ''

        return [res.reservation_id for res in list(self.ledger.reservations.values())
                if (why := why_it_has_to_go(res)) and self.teardown(res.reservation_id, now=now, reason=why)[0]]

    def reap_orphans(self, accounts: list[AccountConfig], *, now: float) -> dict[str, list[str]]:
        reaped_vms: list[str] = []
        reaped_disks: list[str] = []
        if self.dry_run:
            return dict(vms=reaped_vms, disks=reaped_disks)
        unsettled = {as_label(r.reservation_id): r for r in self.ledger.reservations.values() if r.settled_usd is None}
        for acc in accounts:
            if not acc.auth_ready:
                continue
            for inst in self.backend.list_managed_instances(acc.project_id):
                labels = inst.get('labels') or {}
                res = unsettled.get(labels.get('reservation-id', ''))
                exp = int(labels.get('expires-epoch') or 0)
                status = str(inst.get('status') or '').upper()
                should_reap = (
                    status in ('TERMINATED', 'STOPPED', 'SUSPENDED')
                    or (exp > 0 and now >= exp)
                    or res is None
                    or res.state not in ('PROVISIONING', 'RUNNING', 'STOPPING')
                )
                if should_reap:
                    if res is not None:
                        res.vm_deleted_ts = None                  # it is in the list, so it is still there
                        self.teardown(res.reservation_id, now=now, reason='reaped')
                        ok = res.vm_deleted_ts is not None
                    else:
                        ok, _ = _delete(self.backend.delete_instance, acc.project_id, inst['zone'], inst['name'])
                    if ok:
                        reaped_vms.append(f"{acc.project_id}/{inst['zone']}/{inst['name']}")
            for disk in self.backend.list_unattached_managed_disks(acc.project_id):
                ok, _ = _delete(self.backend.delete_disk, acc.project_id, disk['zone'], disk['name'])
                if ok:
                    reaped_disks.append(f"{acc.project_id}/{disk['zone']}/{disk['name']}")
        return dict(vms=reaped_vms, disks=reaped_disks)
