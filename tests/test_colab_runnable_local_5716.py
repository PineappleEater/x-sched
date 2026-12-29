"""A local slot preempts cold Colab only after its data dependencies are ready."""
import dataclasses
import unittest

from x_sched.kernel import solver
from x_sched.kernel.schema import HostV, Req, RunV, SlotV, Snapshot, TaskV


class RunnableLocalTests(unittest.TestCase):
    def snapshot(self, *, local_ready=True, inflight=False, colab_state='acquirable',
                 local_paused=False, running=(), local_vram=80):
        hosts = {
            'local': HostV('local', 'pool:local', 128, 1024, paused=local_paused),
            'colab': HostV('colab', 'pool:drive', 128, 1024, caps=frozenset({'colab'})),
        }
        task = TaskV('portable', 'review', 5, Req(18, .2, 4, 16), 1000,
                     requires_cap=frozenset({'colab'}), artifacts_in=('bundle',),
                     est_s=600, resumable=True, kind='eval')
        replicas = {'pool:drive', 'pool:local'} if local_ready else {'pool:drive'}
        return Snapshot(
            slots=(SlotV('local/0', 'local', '0', 'h200', local_vram, 'up'),
                   SlotV('colab/0', 'colab', '0', 'a100', 80, colab_state, 1, 150)),
            hosts=hosts, tasks=(task,), running=running,
            artifacts={'bundle': (2_000_000_000, 'normal', None, True)},
            replicas={'bundle': frozenset(replicas)},
            staging=frozenset({('bundle', 'pool:local')}) if inflight else frozenset(),
            params=dict(colab_burn=True, colab_open_a100=True, allow_stage=True, bw=1_000_000),
        )

    def decisions(self, snapshot, scoring):
        return [(d.kind, d.slot) for d in solver.solve(snapshot, 1000, scoring=scoring)]

    def test_local_pending_transfer_does_not_suppress_colab_acquisition(self):
        for scoring in ('legacy', 'cost'):
            for inflight in (False, True):
                with self.subTest(scoring=scoring, inflight=inflight):
                    s = self.snapshot(local_ready=False, inflight=inflight)
                    self.assertEqual(self.decisions(s, scoring), [('acquire', 'colab/0')])

    def test_ready_local_preempts_booting_and_acquirable_colab(self):
        for scoring in ('legacy', 'cost'):
            for state in ('booting', 'acquirable'):
                with self.subTest(scoring=scoring, state=state):
                    self.assertEqual(self.decisions(self.snapshot(colab_state=state), scoring),
                                     [('run', 'local/0')])

    def test_packable_ready_local_preempts_booting_colab(self):
        run = RunV('other~1', 'other', 'local/0', 'local', 'other', 5,
                   Req(5, .1, 4, 16), 100, est_s=3600, kind='eval')
        for scoring in ('legacy', 'cost'):
            with self.subTest(scoring=scoring):
                self.assertEqual(self.decisions(self.snapshot(colab_state='booting', running=(run,)), scoring),
                                 [('run', 'local/0')])

    def test_local_pause_and_physical_vram_limits_are_preserved(self):
        for scoring in ('legacy', 'cost'):
            for kw in (dict(local_paused=True), dict(local_vram=10)):
                with self.subTest(scoring=scoring, kw=kw):
                    self.assertEqual(self.decisions(self.snapshot(**kw), scoring), [('acquire', 'colab/0')])

    def test_ready_colab_retains_burn_priority(self):
        for scoring in ('legacy', 'cost'):
            with self.subTest(scoring=scoring):
                self.assertEqual(self.decisions(self.snapshot(colab_state='up'), scoring), [('run', 'colab/0')])

    def test_host_iteration_order_does_not_change_ready_local_preference(self):
        s = self.snapshot(colab_state='booting')
        for scoring in ('legacy', 'cost'):
            for hosts in (s.hosts, dict(reversed(list(s.hosts.items())))):
                with self.subTest(scoring=scoring, order=tuple(hosts)):
                    self.assertEqual(self.decisions(dataclasses.replace(s, hosts=hosts), scoring),
                                     [('run', 'local/0')])


if __name__ == '__main__':
    unittest.main()
