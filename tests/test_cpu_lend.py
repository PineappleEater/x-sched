"""CPU lending for under-utilized GPU jobs: when measured CPU is far below grant, hub lends booked CPU
(leaving nominal quota intact) and restores when usage rises; VRAM untouched; released on finish. In-process Hub."""
import os
import sys
import unittest

from test_calib_pin import Base, submit, run_att, round_  # noqa: E402


class CpuLend(Base):
    def lowcpu(self, name='stdoff-f1-v14', slot='a/0', age=1800, avg=1.16, granted=16.0, window=1200, samples=None, cpu=16):
        t = submit(self.hub, name, self.now, gpu_gib=8, cpu=cpu)
        return t, run_att(self.hub, t, slot, self.now - age, samples=samples,
                          receipt=dict(cpu_cores_avg=avg, cpu_granted=granted, window_s=window, gpu_busy_ratio=0.04))

    def booked(self, s, task):
        return {r.task: r.D for r in s.running}[task]

    def test_lend_lowers_cpu_keeps_vram(self):
        t, a = self.lowcpu()
        s = round_(self.hub, self.now)
        D = self.booked(s, t.id)
        self.assertEqual(D.cpu, 3.0, 'max(2, ceil(2×1.16)) = 3')
        self.assertEqual(D.vram, 8.0, 'VRAM booking unaffected')
        v = self.hub.view['attempts'][a.id]
        self.assertEqual(v['booked']['cpu'], 3.0)
        self.assertEqual(v['cpu_lent']['orig'], 16.0)

    def test_min_two_cores(self):
        t, _ = self.lowcpu(avg=0.3)
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 2.0)

    def test_no_lend_when_short_window_or_busy_cpu_or_cpu_job(self):
        t1, _ = self.lowcpu('x-short-v1', age=600, window=300)
        t2, _ = self.lowcpu('x-busy-v1', slot='b/0', avg=6.0)
        t3 = submit(self.hub, 'x-cpuonly', self.now, cpu=16)
        run_att(self.hub, t3, 'a/cpu', self.now - 3600, receipt=dict(cpu_cores_avg=1.0, cpu_granted=16, window_s=3000))
        s = round_(self.hub, self.now)
        self.assertEqual(self.booked(s, t1.id).cpu, 16.0)
        self.assertEqual(self.booked(s, t2.id).cpu, 16.0)
        self.assertEqual(self.booked(s, t3.id).cpu, 16.0, 'only lend CPU from GPU jobs')

    def test_restore_when_usage_rises_then_cooldown(self):
        t, a = self.lowcpu()
        round_(self.hub, self.now)
        a.samples['cpu_now'] = [9.0] * 20                       # Usage rose: >= 0.8 * 3
        s = round_(self.hub, self.now + 60)
        self.assertEqual(self.booked(s, t.id).cpu, 16.0)
        self.assertNotIn('cpu_lent', self.hub.view['attempts'][a.id])
        a.samples['cpu_now'] = [1.0] * 20                       # Dropped again: do not re-lend during cooldown
        s = round_(self.hub, self.now + 120)
        self.assertEqual(self.booked(s, t.id).cpu, 16.0)
        s = round_(self.hub, self.now + 120 + 1900)
        self.assertEqual(self.booked(s, t.id).cpu, 3.0)

    def test_recent_samples_block_lend(self):
        t, _ = self.lowcpu(samples={'cpu_now': [12.0] * 20})   # Low average but currently using 12 cores: do not lend
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 16.0)

    def test_release_on_finish(self):
        t, a = self.lowcpu()
        round_(self.hub, self.now)
        self.assertIn(a.id, self.hub.cpu_lend)
        a.state = 'done'
        round_(self.hub, self.now + 60)
        self.assertNotIn(a.id, self.hub.cpu_lend)

    def test_lent_cores_let_new_job_fit(self):
        # 32-core host: two 16-core GPU jobs fill it; after lending, a third 8-core GPU job fits (drop host b)
        self.hub.hosts.pop('b'); [self.hub.slots.pop(k) for k in list(self.hub.slots) if k.startswith('b/')]
        self.hub.slots['a/1'] = type(self.hub.slots['a/0'])('a/1', 'a', '1', '24g', 24.0, 'pool:a')
        self.hub.slots['a/2'] = type(self.hub.slots['a/0'])('a/2', 'a', '2', '24g', 24.0, 'pool:a')
        self.lowcpu('x-a-v1', slot='a/0')
        self.lowcpu('x-b-v1', slot='a/1', avg=12.0)
        submit(self.hub, 'x-new', self.now, gpu_gib=8, cpu=8)
        s = round_(self.hub, self.now)
        used = sum(r.D.cpu for r in s.running)
        self.assertEqual(used, 3.0 + 16.0)
        self.assertLessEqual(used + 8, 32, 'lent cores leave room for new 8-core job on host')

    def test_disabled_by_cfg(self):
        self.hub.cfg['cpu_lend'] = dict(enabled=False)
        t, _ = self.lowcpu()
        self.assertEqual(self.booked(round_(self.hub, self.now), t.id).cpu, 16.0)

    def test_cpu_upward_adjust_books_burst_and_overuse(self):
        # 1. Warmup (<180s): declared 8 cores, burst granted 16 -> immediately book 16 cores
        t1 = submit(self.hub, 'rawpng-warm', self.now, gpu_gib=12, cpu=8)
        run_att(self.hub, t1, 'a/0', self.now - 60, receipt=dict(cpu_granted=16.0))
        # 2. Past warmup: declared 8 cores, measured 12.7 -> calibrate up to 12.7 * 1.15 = 14.61
        t2 = submit(self.hub, 'rawpng-steady', self.now, gpu_gib=12, cpu=8)
        run_att(self.hub, t2, 'b/0', self.now - 600, samples={'cpu_now': [12.7] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=12.7, cpu_window_s=480))
        # 3. Light job granted 16 burst cores but uses 0.8 -> after 3m warmup revert to declared 8 cores
        t3 = submit(self.hub, 'light-burst', self.now, gpu_gib=8, cpu=8)
        run_att(self.hub, t3, 'a/0', self.now - 400, samples={'cpu_now': [0.8] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=0.8, cpu_window_s=280))
        # 4. Over-core job (declared 16, measured 20) -> book up to 23.0 cores
        t4 = submit(self.hub, 'exp-over', self.now, gpu_gib=16, cpu=16)
        run_att(self.hub, t4, 'b/0', self.now - 1200, samples={'cpu_now': [20.0] * 10},
                receipt=dict(cpu_granted=16.0, cpu_cores_avg=20.0, cpu_window_s=900))
        s = round_(self.hub, self.now)
        self.assertEqual(self.booked(s, t1.id).cpu, 16.0)
        self.assertAlmostEqual(self.booked(s, t2.id).cpu, round(12.7 * 1.15, 2), places=2)
        self.assertEqual(self.booked(s, t3.id).cpu, 8.0)
        self.assertEqual(self.booked(s, t4.id).cpu, 23.0)


class ProbeHeader(Base):
    def test_perf_probe_kept_in_task_header_and_snapshot(self):
        submit(self.hub, 'x-smoke', self.now, gpu_gib=8, perf_probe=1, card='c1')
        submit(self.hub, 'x-real', self.now, gpu_gib=8, card='c1')
        round_(self.hub, self.now)
        self.assertEqual(self.hub.view['tasks']['x-smoke'].get('perf_probe'), 1)
        self.assertNotIn('perf_probe', self.hub.view['tasks']['x-real'])


if __name__ == '__main__':
    unittest.main()
