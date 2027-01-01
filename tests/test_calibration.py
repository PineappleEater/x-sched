"""Estimates from what earlier jobs of the same kind have used."""
from pathlib import Path
from unittest import mock

from support.hubs import HubCase, round_, run_att, submit
from support.relay import RelayCase

from x_sched.kernel import hub_calibration, schema
from x_sched.kernel.schema import Req, Task, family


class CalibrationTests(HubCase):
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


class ShortJobTests(HubCase):
    def test_short_done_job_samples_and_cpu_down_calibration(self):
        # 3 short done jobs (60s each, req cpu=16, actual cpu_cores_avg=1.0) -> enter fam & calibrate new job cpu 16 -> 4
        for i in range(3):
            ti = submit(self.hub, f'eval-fast-f{i}', self.now - 500, gpu_gib=12, cpu=16)
            ai = run_att(self.hub, ti, 'a/0', self.now - 400 + i * 70,
                         receipt=dict(vram_peak_gib=6.0, cpu_cores_avg=1.0, cpu_granted=16.0, gpu_busy_ratio=0.25))
            self.hub.end_attempt(ai, 0, self.now - 340 + i * 70, '')
        # Also verify a short FAILED job (60s) is NOT added with 0 peaks
        tf = submit(self.hub, 'eval-shortfail-f0', self.now - 500, gpu_gib=12, cpu=16)
        af = run_att(self.hub, tf, 'a/0', self.now - 100, receipt=dict(vram_peak_gib=0.05, cpu_cores_avg=0.1))
        self.hub.end_attempt(af, 1, self.now - 40, 'rc=1')
        self.assertNotIn(('eval-shortfail', '24g'), self.hub.fam)

        t_new = submit(self.hub, 'eval-fast-f9', self.now, gpu_gib=12, cpu=16)
        t_strict = submit(self.hub, 'eval-fast-f10', self.now, gpu_gib=12, cpu=16, cpu_strict='1')
        snap = round_(self.hub, self.now)
        by_id = {x.id: x for x in snap.tasks}
        self.assertEqual(by_id[t_new.id].req.cpu, 4.0, 'family measured 1.0 core should calibrate declared 16 down to GPU_CPU_MIN=4')
        self.assertLess(by_id[t_new.id].req.vram, 12.0, 'short done job measuring 6G VRAM should trigger VRAM calibration')
        self.assertEqual(by_id[t_strict.id].req.cpu, 16.0, '# cpu_strict=1 should opt out of CPU calibration')


class ReceiptTests(HubCase):
    """Nothing of this kind has run yet, but its performance receipt says how busy it keeps a GPU."""

    def receipt(self, busy):
        Path(self.td, 'r.md').write_text(f'gpu_busy: {busy}\n')

    def test_it_counts_until_there_is_a_measurement(self):
        self.receipt('83% @ gpu-node-a')
        job = submit(self.hub, 'eval-s1', self.now, '# perf_receipt=r.md (of the whole family)\nrun', gpu_gib=12)
        self.assertEqual((job.hdr['receipt_gpu_busy'], round_(self.hub, self.now).fam_sm, self.hub.view['tasks']['eval-s1']['receipt_gpu_busy']), (0.83, {'eval': 0.83}, 0.83))
        for measured, busy in (([0.15, 0.18], 0.165), ([0.9], 0.9), ([0.1], 0.83)):
            self.hub.fam[('eval', '24g')] = {'sm': measured}
            self.assertEqual(self.hub.family_sm([]), {'eval': busy}, 'a single low value is not enough to say that the job is light')

    def test_a_low_one_proves_nothing(self):
        self.receipt(0.12)
        submit(self.hub, 'eval-s1', self.now, '# perf_receipt=r.md\nrun', gpu_gib=12)
        self.assertEqual(self.hub.family_sm([]), {})

    def test_the_hub_looks_again_after_a_while(self):
        jobs = [dict(name=f'eval-s{i}', script='# perf_receipt=r.md\nrun', header={}) for i in range(3)]
        for job, clock, busy in zip(jobs, (0, 299, 301), (None, None, 0.9)):
            with mock.patch.object(hub_calibration.time, 'time', return_value=self.now + clock):
                self.hub.op_submit([job], self.now)
            self.assertEqual(self.hub.tasks[job['name']].hdr.get('receipt_gpu_busy'), busy)
            self.receipt(0.9)


class CoarseTests(RelayCase):
    def test_hub_coarse_fallback_and_cpu_soft_calibration(self):
        ck = schema.calib_key("vision-ds-subject99-gpu")
        self.hub._runstats_cache = (
            self.now,
            {
                "families": {},
                "coarse": {ck: {"n_done": 5, "dur_s": {"p50": 600.0}, "vram_gib": {"p95": 4.0, "n": 5}, "cpu_avg_p95": 1.1, "cpu_n": 5}},
                "paired_slowdown": {},
            },
        )
        t = Task(id="t-ds-99", line="rl", family="vision-ds-subject99-gpu", req=Req(8.0, 0.0, 16.0, 16.0), est_s=3600.0, script="#!/bin/bash\necho ok\n", hdr=dict(kind="eval"), state="pending")
        self.hub.tasks[t.id] = t
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == "t-ds-99")
        self.assertEqual(tv.est_s, 600.0)
        self.assertEqual(tv.req.cpu, 2.0)
