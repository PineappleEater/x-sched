"""Regression tests for high-SM empty-card spread and perf_receipt gpu_busy propagation.

Verifies:
1. Same-round unmeasured eval + train-small past host baseline spread to distinct empty cards
   instead of stacking onto the same card while idle empty cards exist.
2. High-SM eval (via fam_sm, perf_receipt gpu_busy, or explicit --sm) spreads to empty cards
   rather than stacking on top of running train-small, and counts as heavy (hk/stack_gate).
3. Surplus empty cards (more empty cards than pending heavy jobs) are not locked by fill_empty.
4. perf_receipt gpu_busy propagates end-to-end (perf_gate -> xctl -> schema -> hub.family_sm
   -> solver) while runtime telemetry (>=2 samples) overrides receipt priors and low receipts
   never prematurely prove a job light.
5. No regression on proven-light small eval packing, scarce empty-card reservation for pending
   heavy jobs, and VRAM packing once all cards in the pool are occupied.
"""
import os
import secrets
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XK = os.path.join(ROOT, 'x_sched', 'kernel')
GATES = os.path.join(ROOT, 'x_sched', 'gates')
for _p in (ROOT, XK, GATES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hub as H  # noqa: E402
import perf_gate as PG  # noqa: E402
import solver  # noqa: E402
import xctl  # noqa: E402
from schema import Attempt, HostV, Req, RunV, Slot, SlotV, Snapshot, TaskV, header  # noqa: E402

NOW = 10000.0
BASE_PARAMS = {'host_baseline': {'gpu-shared': 2}, 'tier_over': 3.0}


def _slots_of(ds):
    return {d.task: d.slot for d in ds if d.kind == 'run'}


def _shared_cluster(card3_run=True, card1_run=False, card1_util=0.88, card3_util=0.85):
    hs = {
        'gpu-shared': HostV('gpu-shared', 'pool:shared', 218.0, 1880.0, cpu_phys=128.0),
    }
    sl = (
        SlotV('gpu-shared/0', 'gpu-shared', '0', '80g', 78.0),
        SlotV('gpu-shared/1', 'gpu-shared', '1', '80g', 78.0),
        SlotV('gpu-shared/2', 'gpu-shared', '2', '80g', 46.0),
        SlotV('gpu-shared/3', 'gpu-shared', '3', '80g', 78.0),
    )
    runs = []
    sutil = {}
    if card3_run:
        runs.append(RunV(
            'r3~1', 'existing-tr3', 'gpu-shared/3', 'gpu-shared', 'line-a', 5,
            Req(22.0, 0.85, 8.0, 16.0), NOW - 900, est_s=7200.0,
            family='existing-tr', kind='train-small',
        ))
        sutil['gpu-shared/3'] = card3_util
    if card1_run:
        runs.append(RunV(
            'r1~1', 'fill-train-s1', 'gpu-shared/1', 'gpu-shared', 'line-b', 9,
            Req(26.0, 0.88, 8.0, 16.0), NOW - 900, est_s=7200.0, filler=True,
            family='fill-train', kind='train-small',
        ))
        sutil['gpu-shared/1'] = card1_util
    return sl, hs, tuple(runs), sutil


def _make_hub(td):
    kp = os.path.join(td, 'admin.key')
    with open(kp, 'wb') as f:
        f.write(secrets.token_bytes(32))
    cfg = dict(
        db=os.path.join(td, 'hub.db'),
        events=os.path.join(td, 'events.jsonl'),
        keys={'admin': kp},
        workspace=td,
        relay=dict(enabled=False),
        pools_of_host={'gpu-shared': 'pool:shared'},
        solver=dict(host_baseline={'gpu-shared': 2}, tier_over=3.0),
    )
    hub = H.Hub(cfg, td)
    now = time.time()
    hub.hosts['gpu-shared'] = dict(
        pool='pool:shared', last=now, hb={}, cpu=128.0, ram=1024.0,
        paused=False, caps=frozenset(), shared=[], cpu_phys=128.0,
    )
    for i in range(4):
        hub.slots[f'gpu-shared/{i}'] = Slot(f'gpu-shared/{i}', 'gpu-shared', str(i), '80g', 78.0, 'pool:shared')
    hub.slots['gpu-shared/cpu'] = Slot('gpu-shared/cpu', 'gpu-shared', None, 'cpu', 0.0, 'pool:shared')
    return hub, now


def _write_receipt(root, rel, gpu_busy_line='0.92 (K=5 chunk=240)'):
    full = os.path.join(root, rel)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    with open(full, 'w', encoding='utf-8') as f:
        f.write('\n'.join([
            f'gpu_busy: {gpu_busy_line}',
            'vram_peak: 10.2/78 GiB',
            'step_s: 1.8 s/clip',
            'cpu_util: 0.78',
            'n1_step_s: 0.55 clip/s @ gpu-shared/A800-80G',
            'top_ops: aten::mm 52%, cudnn_conv 31%; cpu_gap 6%',
            'fusion: no — cuBLAS/cuDNN 83%, cpu_gap 6%',
            'equiv_test: 不适用 — 未改算子',
            'amp: on',
            'tf32: on',
            'num_workers: on',
            'pin_memory: on',
            'prefetch: on',
            'batch_fill: on',
            'compile: off — 动态变长视频段',
            'no_thread_pin: on',
            'preprocess_parallel: on',
            'request_concurrency: n/a — 本地推理非 API',
        ]) + '\n')
    return full


class TestHighSmEmptyCardSpread(unittest.TestCase):
    def test_same_round_unmeasured_eval_and_train_spread_past_baseline(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=False)
        ev = TaskV(
            'eval-p2', 'line-b', 5, Req(12.0, 0.0, 8.0, 16.0), NOW - 10,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        tr = TaskV(
            'fill-train-s1', 'line-b', 9, Req(26.0, 0.0, 8.0, 16.0), NOW - 5,
            filler=True, pools=frozenset({'pool:shared'}), family='fill-train', kind='train-small',
        )
        ds = solver.solve(Snapshot(sl, hs, (ev, tr), runs, params=BASE_PARAMS, slot_util=sutil), NOW)
        placed = _slots_of(ds)
        self.assertEqual(set(placed), {ev.id, tr.id})
        self.assertNotEqual(placed[ev.id], placed[tr.id], f'high-SM eval and train stacked on same card: {placed}')
        self.assertNotEqual(placed[ev.id], 'gpu-shared/3')
        self.assertNotEqual(placed[tr.id], 'gpu-shared/3')

    def test_high_sm_eval_spreads_to_empty_card_over_running_train(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=True, card1_util=0.50, card3_util=0.50)
        ev_rec = TaskV(
            'eval-p2', 'line-b', 5, Req(12.0, 0.0, 8.0, 16.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        d1 = _slots_of(solver.solve(
            Snapshot(sl, hs, (ev_rec,), runs, params=BASE_PARAMS, slot_util=sutil, fam_sm={'eval-fam': 0.92}),
            NOW,
        ))
        self.assertIn(d1[ev_rec.id], ('gpu-shared/0', 'gpu-shared/2'))

        ev_sm = TaskV(
            'eval-p3', 'line-b', 5, Req(12.0, 0.83, 8.0, 16.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-sm', kind='eval',
        )
        d2 = _slots_of(solver.solve(Snapshot(sl, hs, (ev_sm,), runs, params=BASE_PARAMS, slot_util=sutil), NOW))
        self.assertIn(d2[ev_sm.id], ('gpu-shared/0', 'gpu-shared/2'))

        tr_pend = TaskV(
            'fill-next-s2', 'line-b', 9, Req(26.0, 0.0, 8.0, 16.0), NOW + 1,
            filler=True, pools=frozenset({'pool:shared'}), family='fill-next', kind='train-small',
        )
        d3 = _slots_of(solver.solve(Snapshot(sl, hs, (ev_rec, tr_pend), runs, params=BASE_PARAMS, slot_util=sutil), NOW))
        self.assertEqual(set(d3.values()), {'gpu-shared/0', 'gpu-shared/2'})

    def test_running_high_sm_eval_counts_as_heavy_via_live_d_sm(self):
        hs = {'a': HostV('a', 'pool:a', 32.0, 128.0, cpu_phys=32.0)}
        sl = (SlotV('a/0', 'a', '0', '80g', 78.0),)
        tr = TaskV('tr1', 'line-b', 5, Req(20.0, 0.0, 4.0, 8.0), NOW, family='tr', kind='train-small')

        fresh_ev = RunV(
            'ev~1', 'ev1', 'a/0', 'a', 'line-b', 5, Req(12.0, 0.83, 4.0, 8.0),
            NOW - 60, est_s=3600.0, family='ev-heavy', kind='eval',
        )
        self.assertEqual(solver.solve(Snapshot(sl, hs, (tr,), (fresh_ev,)), NOW), [])

        settled_ev = RunV(
            'ev~1', 'ev1', 'a/0', 'a', 'line-b', 5, Req(12.0, 0.83, 4.0, 8.0),
            NOW - 900, est_s=3600.0, family='ev-heavy', kind='eval',
        )
        packed = _slots_of(solver.solve(Snapshot(sl, hs, (tr,), (settled_ev,), slot_util={'a/0': 0.55}), NOW))
        self.assertEqual(packed, {'tr1': 'a/0'})

    def test_no_regression_light_eval_scarce_reserve_and_full_pool_pack(self):
        sl, hs, runs, sutil = _shared_cluster(card3_run=True, card1_run=True, card1_util=0.50, card3_util=0.50)
        ev_light = TaskV(
            'light-ev-1', 'line-a', 5, Req(8.0, 0.0, 4.0, 4.0), NOW,
            pools=frozenset({'pool:shared'}), family='light-ev', kind='eval',
        )
        d1 = _slots_of(solver.solve(
            Snapshot(sl, hs, (ev_light,), runs, params=BASE_PARAMS, slot_util=sutil, fam_sm={'light-ev': 0.10}),
            NOW,
        ))
        self.assertIn(d1['light-ev-1'], ('gpu-shared/1', 'gpu-shared/3'))

        hs2 = {'a': HostV('a', 'pool:a', 32.0, 128.0)}
        sl2 = (SlotV('a/0', 'a', '0', '24g', 24.0), SlotV('a/1', 'a', '1', '24g', 24.0))
        r2 = (RunV('r0', 'old', 'a/0', 'a', 'line-a', 5, Req(8.0, 0.0, 4.0, 8.0), NOW - 3600, family='x', kind='train-small'),)
        ts2 = (
            TaskV('ev4', 'line-a', 1, Req(4.0, 0.0, 2.0, 4.0), NOW, family='ev4', kind='eval'),
            TaskV('tr8', 'line-a', 9, Req(8.0, 0.0, 4.0, 8.0), NOW, family='tr8', kind='train-small'),
        )
        d2 = _slots_of(solver.solve(Snapshot(sl2, hs2, ts2, r2, slot_util={'a/0': 0.50}), NOW))
        self.assertEqual(d2, {'ev4': 'a/0', 'tr8': 'a/1'})

        full_runs = runs + (
            RunV('r0~1', 'tr0', 'gpu-shared/0', 'gpu-shared', 'line-a', 5, Req(20.0, 0.6, 4.0, 8.0), NOW - 900, family='tr0', kind='train-small'),
            RunV('r2~1', 'tr2', 'gpu-shared/2', 'gpu-shared', 'line-a', 5, Req(16.0, 0.6, 4.0, 8.0), NOW - 900, family='tr2', kind='train-small'),
        )
        full_util = {'gpu-shared/0': 0.55, 'gpu-shared/1': 0.90, 'gpu-shared/2': 0.92, 'gpu-shared/3': 0.95}
        ev_hi = TaskV(
            'eval-p4', 'line-b', 5, Req(12.0, 0.0, 4.0, 8.0), NOW,
            pools=frozenset({'pool:shared'}), family='eval-fam', kind='eval',
        )
        d3 = _slots_of(solver.solve(
            Snapshot(sl, hs, (ev_hi,), full_runs, params=BASE_PARAMS, slot_util=full_util, fam_sm={'eval-fam': 0.92}),
            NOW,
        ))
        self.assertEqual(d3, {'eval-p4': 'gpu-shared/0'})


class TestReceiptGpuBusyEndToEnd(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = self._td.name
        self.hub, self.now = _make_hub(self.td)
        self._old_grace = PG.GRACE_DIGEST
        PG.GRACE_DIGEST = False

    def tearDown(self):
        PG.GRACE_DIGEST = self._old_grace
        self.hub.db.con.close()
        self._td.cleanup()

    def test_perf_gate_and_hub_propagate_receipt_gpu_busy_to_solver(self):
        rec_rel = 'receipts/eval_perf_receipt.txt'
        _write_receipt(self.td, rec_rel, gpu_busy_line='0.92 (K=5 chunk=240 simultaneous forward pass)')
        script = '\n'.join([
            '#!/usr/bin/env bash',
            '# line=line-b',
            '# kind=eval',
            '# gpu_gib=12',
            '# cpu=8',
            '# est_h=2.0',
            '# ckpts=4',
            f'# perf_receipt={rec_rel}',
            '# pools=pool:shared',
            '# pin_reason=shared_fs_pool',
            'echo ok',
        ]) + '\n'
        specs = [dict(name='eval-fam-p2', script=script, header={})]
        verdict = PG.enforce(specs, header, self.td, dry=True)
        self.assertEqual(verdict, 'ok')
        self.assertAlmostEqual(specs[0]['header']['receipt_gpu_busy'], 0.92, places=3)

        res = self.hub.op_submit(specs, self.now)
        self.assertEqual(res['accepted'], ['eval-fam-p2'])
        t = self.hub.tasks['eval-fam-p2']
        self.assertAlmostEqual(t.hdr['receipt_gpu_busy'], 0.92, places=3)

        snap = self.hub.build_snapshot(self.now)
        self.assertAlmostEqual(snap.fam_sm.get('eval-fam'), 0.92, places=3)
        self.hub.publish(self.now, 0.0, 0)
        self.assertAlmostEqual(self.hub.view['tasks']['eval-fam-p2']['receipt_gpu_busy'], 0.92, places=3)

        self.hub.card_util['gpu-shared/0'] = [(self.now - 5, 0.50)]
        self.hub.card_util['gpu-shared/1'] = [(self.now - 5, 0.50)]
        for i in (0, 1):
            tr_id = f'existing-tr-{i}'
            self.hub.op_submit([dict(
                name=tr_id,
                script='#!/bin/bash\n# kind=train-small\n# gpu_gib=20\n# cpu=4\n# pools=pool:shared\n# pin_reason=shared_fs_pool\nsleep 1\n',
            )], self.now - 900)
            tt = self.hub.tasks[tr_id]
            tt.state = 'running'
            att = Attempt(f'{tr_id}~1', tr_id, 'gpu-shared', f'gpu-shared/{i}', str(i), tt.req, 'running', self.now - 900, self.now - 900)
            self.hub.attempts[att.id] = att
        snap2 = self.hub.build_snapshot(self.now)
        decs = _slots_of(solver.solve(snap2, self.now))
        self.assertIn(decs['eval-fam-p2'], ('gpu-shared/2', 'gpu-shared/3'))

    def test_hub_fallback_reads_receipt_and_runtime_overrides_and_low_receipt_stays_conservative(self):
        hi_rel = 'receipts/hi_eval.txt'
        _write_receipt(self.td, hi_rel, gpu_busy_line='83% @ gpu-shared')
        res = self.hub.op_submit([dict(
            name='direct-eval-p1',
            script=f'#!/bin/bash\n# kind=eval\n# gpu_gib=12\n# perf_receipt={hi_rel}\necho hi\n',
        )], self.now)
        self.assertEqual(res['accepted'], ['direct-eval-p1'])
        self.assertAlmostEqual(self.hub.family_sm([]).get('direct-eval'), 0.83, places=3)

        self.hub.fam[('direct-eval', '80g')] = {'sm': [0.15, 0.18]}
        self.assertAlmostEqual(self.hub.family_sm([]).get('direct-eval'), 0.165, places=3)

        self.hub.fam[('one-hi', '80g')] = {'sm': [0.83]}
        self.hub.fam[('one-lo', '80g')] = {'sm': [0.10]}
        fsm = self.hub.family_sm([])
        self.assertAlmostEqual(fsm.get('one-hi'), 0.83, places=3)
        self.assertNotIn('one-lo', fsm)

        lo_rel = 'receipts/lo_eval.txt'
        _write_receipt(self.td, lo_rel, gpu_busy_line='0.12')
        self.hub.op_submit([dict(
            name='lo-rec-eval-p1',
            script=f'#!/bin/bash\n# kind=eval\n# gpu_gib=8\n# perf_receipt={lo_rel}\necho lo\n',
        )], self.now)
        self.assertNotIn('lo-rec-eval', self.hub.family_sm([]))

    def test_xctl_attach_receipt_busy_helper(self):
        rec_rel = 'receipts/xctl_rec.txt'
        _write_receipt(self.td, rec_rel, gpu_busy_line='0.87')
        specs = [dict(name='ev-xctl-p1', script=f'#!/bin/bash\n# kind=eval\n# perf_receipt={rec_rel}\necho ok\n', header={})]
        hs = PG.merged_headers(specs, header)
        xctl._attach_receipt_busy(specs, hs, PG, self.td)
        self.assertAlmostEqual(specs[0]['header']['receipt_gpu_busy'], 0.87, places=3)


if __name__ == '__main__':
    unittest.main()
