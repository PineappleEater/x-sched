"""Family calibration (VRAM/host RAM for pending and running booking), host-RAM over-declaration flags, pin warnings, and auto-unpin.
Constructs an in-process Hub (temp dir and key), injects hosts/slots/attempts, and calls build_snapshot/publish/why without HTTP or production dirs."""
import os
import secrets
import sys
import tempfile
import time
import unittest

from x_sched.kernel import hub as H, hub_http  # noqa: E402
from x_sched.kernel.schema import Attempt, Slot, family  # noqa: E402


def mk_hub(td):
    key = os.path.join(td, 'admin.key')
    with open(key, 'w') as f:
        f.write(secrets.token_hex(16))
    cfg = dict(keys=dict(admin=key), db=os.path.join(td, 'hub.db'), stale_s=60,
               pools_of_host={'a': 'pool:a', 'b': 'pool:b'})
    return H.Hub(cfg, td)


def add_host(hub, name, pool, now, cards=None, ram=64.0, cpu=32.0):
    hub.hosts[name] = dict(pool=pool, last=now, hb={}, cpu=cpu, ram=ram, paused=False, caps=frozenset(), shared=[], cpu_phys=0.0)
    for idx, v in (cards or {'0': 24.0}).items():
        hub.slots[f'{name}/{idx}'] = Slot(f'{name}/{idx}', name, idx, '24g', v, pool)
    hub.slots[f'{name}/cpu'] = Slot(f'{name}/cpu', name, None, 'cpu', 0.0, pool)


def submit(hub, name, now, **hdr):
    r = hub.op_submit([dict(name=name, script='#!/bin/bash\nsleep 1\n', header=hdr)], now)
    assert r['accepted'] == [name], r
    return hub.tasks[name]


def run_att(hub, t, slot, started, samples=None, receipt=None):
    a = Attempt(f'{t.id}~1', t.id, slot.split('/')[0], slot, slot.split('/')[1], t.req, 'running', started, started,
                receipt=dict(receipt or {}), samples=dict(samples or {}))
    hub.attempts[a.id] = a
    t.state = 'running'
    return a


def round_(hub, now):
    hub.snap = hub.build_snapshot(now)
    hub.publish(now, 0.0, 0)
    return hub.snap


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.now = time.time()
        self.hub = mk_hub(self._td.name)
        add_host(self.hub, 'a', 'pool:a', self.now)
        add_host(self.hub, 'b', 'pool:b', self.now)

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def seed_fam(self, name, vram=None, ram=None):
        st = self.hub.fam.setdefault((family(name), '24g'), {})
        if vram:
            st['vram'] = list(vram)
        if ram:
            st['ram'] = list(ram)


class Calibration(Base):
    def test_running_vram_booked_with_family_estimate(self):
        t = submit(self.hub, 'abl-export-s1', self.now, gpu_gib=16)
        self.seed_fam('abl-export-s1', vram=[4, 5, 6])
        run_att(self.hub, t, 'a/0', self.now - 60)              # Just started (60s): no self samples yet, book via family calibration
        s = round_(self.hub, self.now)
        self.assertAlmostEqual(s.running[0].D.vram, 6 * 1.15, places=2)
        self.assertAlmostEqual(self.hub.view['attempts']['abl-export-s1~1']['booked']['vram'], 6.9, places=1)

    def test_running_vram_strict_and_exclusive_untouched(self):
        t1 = submit(self.hub, 'abl-strict-s1', self.now, gpu_gib=16, vram_strict='1')
        t2 = submit(self.hub, 'abl-excl-s1', self.now, gpu_gib=16, exclusive_gpu='1')
        self.seed_fam('abl-strict-s1', vram=[4, 5, 6])
        self.seed_fam('abl-excl-s1', vram=[4, 5, 6])
        run_att(self.hub, t1, 'a/0', self.now - 60)
        run_att(self.hub, t2, 'b/0', self.now - 60)
        s = round_(self.hub, self.now)
        self.assertEqual({r.task: r.D.vram for r in s.running}, {'abl-strict-s1': 16.0, 'abl-excl-s1': 16.0})

    def test_vram_never_raised_above_declared(self):
        t = submit(self.hub, 'big-s1', self.now, gpu_gib=8)
        self.seed_fam('big-s1', vram=[10, 11, 12])
        round_(self.hub, self.now)
        self.assertNotIn('calib', self.hub.view['tasks']['big-s1'])
        self.assertEqual(next(x for x in self.hub.snap.tasks if x.id == t.id).req.vram, 8.0)

    def test_ram_raised_for_pending_and_running(self):
        t = submit(self.hub, 'robust-cpu-s1', self.now, gpu_gib=0, host_mem_gib=2)
        submit(self.hub, 'robust-cpu-s2', self.now, gpu_gib=0, host_mem_gib=2, ram_strict='1')
        self.seed_fam('robust-cpu-s1', ram=[3.0, 2.8, 3.0])
        run_att(self.hub, t, 'a/cpu', self.now - 60)
        s = round_(self.hub, self.now)
        self.assertAlmostEqual(s.running[0].D.ram, 3.6, places=2)                      # Raised upward: booked with calibrated value
        pend = next(x for x in s.tasks if x.id == 'robust-cpu-s2')
        self.assertAlmostEqual(pend.req.ram, 3.6, places=2)                            # ram_strict still allows upward calibration
        self.assertAlmostEqual(self.hub.view['tasks']['robust-cpu-s2']['calib']['ram'], 3.6, places=2)

    def test_ram_lowered_unless_strict(self):
        submit(self.hub, 'fat-s1', self.now, gpu_gib=0, host_mem_gib=20)
        submit(self.hub, 'fatx-s1', self.now, gpu_gib=0, host_mem_gib=20, ram_strict='1')
        self.seed_fam('fat-s1', ram=[3, 4, 5])
        self.seed_fam('fatx-s1', ram=[3, 4, 5])
        s = round_(self.hub, self.now)
        req = {x.id: x.req.ram for x in s.tasks}
        self.assertAlmostEqual(req['fat-s1'], 6.0, places=2)
        self.assertEqual(req['fatx-s1'], 20.0)

    def test_needs_three_samples_and_ten_minutes(self):
        submit(self.hub, 'few-s1', self.now, gpu_gib=16, host_mem_gib=2)
        self.seed_fam('few-s1', vram=[4, 5], ram=[9, 9])
        t2 = submit(self.hub, 'few-s2', self.now, gpu_gib=16, host_mem_gib=2)
        run_att(self.hub, t2, 'a/0', self.now - 300, samples=dict(vram=[5.0], ram=[9.0]))   # Only 5 min elapsed: not counted as sample
        s = round_(self.hub, self.now)
        pend = next(x for x in s.tasks if x.id == 'few-s1')
        self.assertEqual((pend.req.vram, pend.req.ram), (16.0, 2.0))
        self.hub.attempts['few-s2~1'].started_ts = self.now - 700                          # Reached 10 min: now 3 samples total
        s = round_(self.hub, self.now)
        pend = next(x for x in s.tasks if x.id == 'few-s1')
        self.assertAlmostEqual(pend.req.vram, 5 * 1.15, places=2)
        self.assertAlmostEqual(pend.req.ram, 9 * 1.2, places=2)

    def test_fam_add_collects_ram_and_skips_short_attempts(self):
        t = submit(self.hub, 'col-s1', self.now, gpu_gib=4)
        a = run_att(self.hub, t, 'a/0', self.now - 900, samples=dict(ram=[1.0, 2.5]), receipt=dict(vram_peak_gib=3.0, host_pss_peak_gib=2.0))
        a.finished_ts, a.state = self.now, 'done'
        self.hub.fam_add(a, self.now)
        self.assertEqual(self.hub.fam[(family('col-s1'), '24g')], dict(vram=[3.0], ram=[2.5]))
        a.started_ts = self.now - 30
        self.hub.fam_add(a, self.now)
        self.assertEqual(self.hub.fam[(family('col-s1'), '24g')]['ram'], [2.5])

    def test_ram_over_flag(self):
        t = submit(self.hub, 'leak-s1', self.now, gpu_gib=0, host_mem_gib=2)
        run_att(self.hub, t, 'a/cpu', self.now - 400, samples=dict(ram=[3.5] * 10))
        t2 = submit(self.hub, 'ok-s1', self.now, gpu_gib=0, host_mem_gib=4)
        run_att(self.hub, t2, 'b/cpu', self.now - 400, samples=dict(ram=[4.5] * 10))
        round_(self.hub, self.now)
        self.assertEqual(self.hub.view['attempts']['leak-s1~1']['ram_over'], 1.75)
        self.assertNotIn('ram_over', self.hub.view['attempts']['ok-s1~1'])


class Pins(Base):
    def setUp(self):
        super().setUp()
        self.hub.cfg['pin_gate_mode'] = 'warn'

    def test_pin_without_reason_marked_and_unpinned_fit_found(self):
        from x_sched.kernel.schema import Artifact
        self.hub.artifacts['ds'] = Artifact('ds', bytes=10**9)
        self.hub.replicas['ds'] = {'pool:a': '/data/ds'}                          # Data only on a
        submit(self.hub, 'pinned-s1', self.now, gpu_gib=4, machines=['a'], needs=['ds'])
        self.hub.slots['a/0'].state = 'down'                                     # Pinned host cannot fit
        round_(self.hub, self.now)
        v = self.hub.view['tasks']['pinned-s1']
        self.assertEqual((v['pins'], v['pin_no_reason']), (['pool:a'], True))
        w = hub_http.why(self.hub, 'pinned-s1', unpin=True)
        self.assertIn('missing pin_reason', w['pin_warning'])
        self.assertEqual(w['unpinned_fits'], [])                                   # b lacks data replica: not an unpinned fit
        submit(self.hub, 'pinned2-s1', self.now, gpu_gib=4, machines=['a'])
        round_(self.hub, self.now)
        self.assertEqual(hub_http.why(self.hub, 'pinned2-s1', unpin=True)['unpinned_fits'], ['b'])
        self.assertNotIn('unpinned_fits', hub_http.why(self.hub, 'pinned2-s1'))

    def test_pin_with_reason_not_marked(self):
        submit(self.hub, 'why-s1', self.now, gpu_gib=4, machines=['a'], pin_reason='debug_single_host: repro only on a')  # Reason must be a pin_policy enum
        round_(self.hub, self.now)
        self.assertFalse(self.hub.view['tasks']['why-s1']['pin_no_reason'])
        self.assertNotIn('pin_warning', hub_http.why(self.hub, 'why-s1'))


class AutoUnpin(Base):
    def setUp(self):
        super().setUp()
        self.hub.cfg['pin_gate_mode'] = 'warn'

    def test_pins_hold_where_they_need_no_reason(self):
        del self.hub.cfg['pin_gate_mode']                                         # the default
        t = self.old('stay-s1', machines=['a'])
        round_(self.hub, self.now)
        self.assertEqual(t.pools, ['pool:a'])
        self.assertFalse(self.hub.view['tasks']['stay-s1']['pin_no_reason'])
        self.assertNotIn('pin_warning', hub_http.why(self.hub, 'stay-s1'))

    def old(self, name, **hdr):
        t = submit(self.hub, name, self.now, gpu_gib=4, **hdr)
        t.submit_ts = self.now - 2000
        return t

    def test_unpins_after_30_min_when_labels_registered(self):
        from x_sched.kernel.schema import Artifact
        self.hub.artifacts['ds'] = Artifact('ds')
        t = self.old('free-s1', machines=['a'], needs=['ds'])
        young = submit(self.hub, 'young-s1', self.now, gpu_gib=4, machines=['a'])
        round_(self.hub, self.now)
        self.assertIsNone(t.pools)
        self.assertEqual((t.prefer, t.hdr['pools0_pin']), (['pool:a'], ['pool:a']))
        self.assertTrue(any(r['event'] == 'auto_unpin' and r['task'] == 'free-s1' for r in self.hub.log_rows))
        self.assertEqual(young.pools, ['pool:a'])                                 # Under 30 min: kept pinned
        self.assertEqual(self.hub.view['tasks']['free-s1']['auto_unpinned'], ['pool:a'])

    def test_no_unpin_with_reason(self):
        t = self.old('keep-s1', machines=['a'], pin_reason='hw_timing_fairness: timing comparison on a')
        round_(self.hub, self.now)
        self.assertEqual(t.pools, ['pool:a'])

    def test_no_unpin_with_unregistered_label(self):
        t = self.old('unreg-s1', machines=['a'], needs=['nobody-knows'])
        round_(self.hub, self.now)
        self.assertEqual(t.pools, ['pool:a'])

    def test_no_unpin_explicit_pools_or_excluded(self):
        t = self.old('expl-s1', pools=['pool:a'], pin_reason='vram_physical_min: fits only on a')  # Explicit pools= requires enum reason
        t2 = self.old('excl-s1', machines=['a'])
        t2.hdr['excluded'] = {'b': 'quick fail'}
        round_(self.hub, self.now)
        self.assertEqual((t.pools, t2.pools), (['pool:a'], ['pool:a']))

    def test_no_unpin_while_after_parent_unfinished_or_sync_wait(self):
        p = submit(self.hub, 'train-p1', self.now - 7200, gpu_gib=8, machines=['a'])
        run_att(self.hub, p, 'a/0', self.now - 7000)
        child = submit(self.hub, 'eval-c1', self.now - 7200, gpu_gib=8, machines=['a'], after=['train-p1'])
        sw = self.old('sync-s1', machines=['a'])
        sw.hdr['sync_wait'] = True
        round_(self.hub, self.now)
        self.assertEqual(child.pools, ['pool:a'])
        self.assertEqual(sw.pools, ['pool:a'])

    def test_unpin_timer_starts_after_parent_finished(self):
        p = submit(self.hub, 'train-p2', self.now - 7200, gpu_gib=8, machines=['a'])
        p.state = 'done'
        p.finished_ts = self.now - 600
        child = submit(self.hub, 'eval-c2', self.now - 7200, gpu_gib=8, machines=['a'], after=['train-p2'])
        round_(self.hub, self.now)
        self.assertEqual(child.pools, ['pool:a'])
        p.finished_ts = self.now - 1900
        round_(self.hub, self.now)
        self.assertIsNone(child.pools)
        self.assertEqual(child.hdr['pools0_pin'], ['pool:a'])


class GpuOomPoolBound(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.now = time.time()
        self.hub = mk_hub(self._td.name)
        add_host(self.hub, 'a', 'pool:a', self.now, cards={'0': 24.0})
        add_host(self.hub, 'b', 'pool:b', self.now, cards={'0': 80.0})

    def tearDown(self):
        self.hub.db.con.close()
        self._td.cleanup()

    def _fail(self, t, slot, reason, peak=None):
        a = run_att(self.hub, t, slot, self.now - 300, receipt=dict(vram_peak_gib=peak) if peak else None)
        self.hub.end_attempt(a, 1, self.now, reason)
        return a

    def test_pinned_pool_oom_exceeds_pool_max_fails_immediately(self):
        t = submit(self.hub, 'pin-oom-1', self.now, gpu_gib=21.0, kind='eval',
                   pools=['pool:a'], pin_reason='vram_physical_min: data only on pool:a')
        a = self._fail(t, 'a/0', 'GPU_OOM: OOM_PHYSICAL(23.5G/24G) CUDA out of memory', peak=23.5)
        self.assertEqual(t.state, 'failed')
        self.assertIn('OOM_EXCEEDS_POOL_MAX', a.reason)

    def test_pinned_pool_quota_oom_escalates_within_pool_then_fails_at_cap(self):
        t = submit(self.hub, 'pin-oom-2', self.now, gpu_gib=14.0, kind='eval',
                   pools=['pool:a'], pin_reason='debug_single_host: pin a')
        self._fail(t, 'a/0', 'GPU_OOM: OOM_QUOTA(13.8G/14G) CUDA out of memory. 14.00 GiB allowed', peak=13.8)
        self.assertEqual((t.state, t.req.vram), ('pending', 21.0))
        a2 = self._fail(t, 'a/0', 'GPU_OOM: OOM_QUOTA(20.9G/21G) CUDA out of memory. 21.00 GiB allowed', peak=20.9)
        self.assertEqual(t.state, 'failed')
        self.assertIn('OOM_EXCEEDS_POOL_MAX', a2.reason)

    def test_agent_classifies_quota_vs_physical_oom(self):
        from x_sched.kernel import agent as A
        ag = A.Agent.__new__(A.Agent)
        ag.gpus = {'0': {'total_gib': 24.0}}
        q = ag.classify_gpu_oom(dict(gpu='0', gpu_gib=14.0),
                                'CUDA out of memory. 10.00 GiB is free. 14.00 GiB allowed', peak_gib=13.8)
        p = ag.classify_gpu_oom(dict(gpu='0', gpu_gib=24.0),
                                'CUDA out of memory. 100.00 MiB is free.', peak_gib=23.5)
        self.assertEqual(q, 'OOM_QUOTA(13.8G/14G)')
        self.assertEqual(p, 'OOM_PHYSICAL(23.5G/24G)')


if __name__ == '__main__':
    unittest.main()
