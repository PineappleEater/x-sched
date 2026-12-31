import unittest
from types import SimpleNamespace

from x_sched.kernel import solver
from x_sched.kernel.schema import HostV, Req, SlotV, Snapshot, TaskV


class IndependentQuotaGroupsTest(unittest.TestCase):
    def test_independent_quota_groups_allow_h200_when_l40s_has_5_up(self):
        """With separate quota_group=l40s (cap 6) and quota_group=h200 (cap 2), 5 up on l40s + 1 up on h200
        must allow acquiring the 2nd h200 slot."""
        hosts = {
            'node-l40s': HostV(name='node-l40s', pool='pool:l40s', cpu=64.0, ram=256.0, paused=False, caps=frozenset()),
            'node-h200': HostV(name='node-h200', pool='pool:h200', cpu=64.0, ram=256.0, paused=False, caps=frozenset()),
        }
        slots = [
            SlotV(id=f'node-l40s/{i}', host='node-l40s', index=str(i), tier='40g', vram=40.0, state='up',
                  acquire_cost=0.1, boot_s=30.0, quota_group='l40s', idle_since=None, release_idle_s=600.0)
            for i in range(5)
        ] + [
            SlotV(id='node-h200/0', host='node-h200', index='0', tier='141g', vram=40.0, state='up',
                  acquire_cost=0.1, boot_s=30.0, quota_group='h200', idle_since=None, release_idle_s=600.0),
            SlotV(id='node-h200/1', host='node-h200', index='1', tier='141g', vram=130.0, state='acquirable',
                  acquire_cost=0.1, boot_s=30.0, quota_group='h200', idle_since=None, release_idle_s=600.0),
        ]
        t = TaskV(
            id='big-h200-job',
            line='demo',
            priority=90,
            req=Req(vram=80.0, sm=0.5, cpu=4.0, ram=16.0),
            submit_ts=100.0,
            filler=False,
            exclusive=False,
            resumable=True,
            fairness_group='',
            pools=frozenset({'pool:h200'}),
            prefer=None,
            requires_cap=frozenset(),
            artifacts_in=frozenset(),
            est_s=1800.0,
            privacy_tier='normal',
            array=False,
            todo=1,
            leased=0,
            workers=0,
            max_workers=0,
            family='big-h200-job',
            kind='llm-serve',
            hosts=None,
        )
        snap = Snapshot(
            slots=tuple(slots),
            hosts=hosts,
            tasks=(t,),
            running=(),
            quotas={'l40s': 6, 'h200': 2},
            line_weights={'demo': 1.0},
            artifacts={},
            replicas={},
            staging=frozenset(),
            bw={},
            tier_speed={'141g': 1.0, '40g': 0.5},
            params={},
            thru={},
        )
        decs = solver.solve(snap, 200.0)
        acq = [d for d in decs if d.kind == 'acquire' and d.slot == 'node-h200/1']
        self.assertEqual(len(acq), 1, f'Expected acquire on node-h200/1, got {decs}')


if __name__ == '__main__':
    unittest.main()
