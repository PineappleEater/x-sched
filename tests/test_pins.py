"""Jobs that may only run on some nodes, and when that is lifted."""
import contextlib
import io
import json
import os
import unittest
from unittest import mock

from support.home import new_folder
from support.hubs import HubCase, add_host, round_, run_att, submit
from support.relay import RelayCase, write

from x_sched.client import hub_api
from x_sched.gates.directives import jobs_of
from x_sched.gates.pin_policy import debug_pins
from x_sched.kernel import hub as H, hub_http, schema, solver, xctl
from x_sched.kernel.schema import Artifact, Attempt, header, task_from_header


class PinTests(HubCase):
    def setUp(self):
        super().setUp()
        self.hub.cfg['pin_gate_mode'] = 'warn'

    def test_pin_without_reason_marked_and_unpinned_fit_found(self):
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


class DebugPinTests(unittest.TestCase):
    """What the strict profile says about a pin that the Hub is going to loosen."""

    def find(self, *jobs):
        specs = [dict(name=name, script='', header={'machines': ['a'], 'gpu_gib': 8, 'est_h': 0.5, **fields}) for name, fields in jobs]
        return [[text.split(' declared')[0] for text in texts] for texts in debug_pins(jobs_of(specs, header, '.', {}))]

    def test_it_is_for_a_short_run_or_two(self):
        debug = dict(pin_reason='debug_single_host: fails only on a')
        for name, fields, rejected in (('tune-debug', {}, False), ('tune-smoke-s1', {}, False), ('probe_tune', {}, False), ('tune', {}, True), ('debugger', {}, True), ('tune-debug', dict(est_h=1), False), ('tune-debug', dict(est_h=1.1), True),
                                       ('tune', dict(machines=None), False), ('tune', dict(machines=None, pools=['pool:a']), True), ('tune', dict(anywhere='1'), False), ('tune', dict(anywhere='1', pools=['pool:a']), True),
                                       ('tune', dict(pin_reason='debug_single_host,huge_data'), False), ('tune', dict(pin_reason='checkpoint_resume'), False), ('tune', dict(pin_reason='a debug_single_host'), False)):
            with self.subTest(name, **fields):
                self.assertEqual(self.find((name, {**debug, **fields})), [[name] if rejected else [], []])
        several = [(f'tune-smoke-{i}', debug) for i in range(3)]
        self.assertEqual([len(self.find(*several[:n])[0]) for n in (2, 3)], [0, 3])

    def test_a_small_model_fits_on_any_gpu(self):
        for fields, warned in ((dict(gpu_gib=22), True), (dict(gpu_gib=23), False), (dict(machines=None), False), (dict(pin_reason='vllm_whole_card'), False)):
            with self.subTest(fields):
                self.assertEqual(self.find(('tune', {'pin_reason': 'vram_physical_min', **fields})), [[], ['tune'] if warned else []])


class UnpinTests(HubCase):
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


class PortableCase(RelayCase):
    config = dict(portable_legacy_env=[['rl-eval-', 'env-x']])
    relay = dict(env_auto_build=True, link_bps={'pool:a': 400000}, link_max={'pool:a': 1})

    def setUp(self):
        envs = new_folder(self)
        write(os.path.join(envs, 'build_env.sh'), '#!/bin/bash\nset -e\nmkdir -p "$2/$1/bin"\nprintf "#!/bin/sh\\n" > "$2/$1/bin/python"\n'
                                                       'chmod +x "$2/$1/bin/python"\necho "ENV_OK $1 0123456789abcdef"\n')
        write(os.path.join(envs, 'env-x', 'lock.txt'), 'torch==2.8\n')
        self.relay = dict(self.relay, envs_src=envs)
        super().setUp()

    TRAIN = '#!/bin/bash\n# line=rl\n# outputs=ng/ck/m3-f0/train-v1/last_model.pth,ng/ck/m3-f0/train-v1/complete.json\ntrue\n'
    EVAL = ('#!/bin/bash\n# line=rl\n# code=ng\ncd "$XP_WORK"\nexec "$XP_PY" ng/export.py --output-dir "$XP_WORK/ng/exports/m3/mcd/f0" '
            '--checkpoint "$XP_WORK/ng/ck/m3-f0/train-v1/last_model.pth" --refs "$XP_WORK/frozen/score"\n')


class PortableTests(PortableCase):
    PR = '# pin_reason=data_local_only: checkpoints local to a\n'

    def legacy(self, name, script, **kw):
        """Legacy task queued before admission change: inserted directly into hub."""
        h = header(script)
        h.update(kw)
        t = task_from_header(name, script, h, self.now, self.hub.pool_of)
        self.hub.tasks[name] = t
        return t

    def test_rollout_prefix_then_all(self):
        p = self.legacy('rl-train-m3-f0', self.TRAIN)
        p.state = 'done'
        self.hub.done_host[p.id] = 'a'
        self.hub.artifacts['mcd'] = Artifact('mcd')
        self.hub.replicas['mcd'] = {'pool:a': '$XP_DATA/mcd', 'pool:b': '$XP_DATA/mcd'}
        self.hub.op_portable(dict(env_register=dict(tag='env-x', pool='pool:a', path='/opt/env-x')), self.now)
        write(os.path.join(self.dirs['pool:a']['work'], 'frozen/score/r'), 'r')
        ev = self.legacy('rl-eval-m3-f0-mcd', self.EVAL.replace('# line=rl\n', '# line=rl\n# machines=a\n# pin=hard\n' + self.PR) + '# needs=mcd\n',
                         after=['rl-train-m3-f0'])
        ev.hdr['dep_local'] = '1'
        other = self.legacy('rl-other', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        hw = self.legacy('rl-timing', '#!/bin/bash\n# line=rl\n# machines=a\n# pin_reason=hw_timing_fairness: same card\ntrue\n')
        r = self.hub.op_portable(dict(rollout=['rl-eval-']), self.now)
        self.assertEqual(r['unpinned_now'], 0, 'static inputs register first')
        self.hub.relay.pump()
        self.hub.portable_migrate(self.now, force=True)
        self.assertIsNone(ev.pools)
        self.assertEqual(ev.prefer, ['pool:a'])
        self.assertEqual(ev.hdr['pin_auto_dropped']['pools'], ['pool:a'])
        self.assertEqual((ev.hdr['dep_local'], ev.hdr['dep_prefer'], ev.hdr['env']), ('0', '1', 'env-x'))
        self.assertEqual(other.pools, ['pool:a'], 'outside rollout prefix')
        self.hub.op_portable(dict(rollout='all'), self.now)
        self.assertIsNone(other.pools)
        self.assertEqual(hw.pools, ['pool:a'], 'hw_timing_fairness never auto-unpins')
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == ev.id)
        self.assertIn('pool:a', tv.prefer)
        self.assertEqual(self.hub.portable_revert('rl-eval-'), [ev.id])
        self.assertEqual(ev.pools, ['pool:a'])

    def test_blocked_cases(self):
        self.hub.port['rollout'] = 'all'
        sealed = self.legacy('rl-s', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n', privacy='restricted')
        absp = self.legacy('rl-abs', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'cat /srv/storage/x\n')
        noenv = self.legacy('rl-eval-noenv', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        unreg = self.legacy('rl-unreg', '#!/bin/bash\n# line=rl\n# machines=a\n# needs=ghost\n' + self.PR + 'true\n')
        run = self.legacy('rl-run', '#!/bin/bash\n# line=rl\n# machines=a\n' + self.PR + 'true\n')
        self.hub.attempts['rl-run~1'] = Attempt('rl-run~1', 'rl-run', 'a', 'a/0', '0', run.req, 'running', self.now, self.now)
        self.hub.portable_migrate(self.now, force=True)
        for t in (sealed, absp, noenv, unreg, run):
            self.assertEqual(t.pools, ['pool:a'], t.id)
        self.assertIn('privacy', self.hub.port_block['rl-s'])
        self.assertIn('host absolute path', self.hub.port_block['rl-abs'])
        self.assertIn('env env-x not built yet', self.hub.port_block['rl-eval-noenv'])
        self.assertIn('ghost', self.hub.port_block['rl-unreg'])
        self.assertNotIn('rl-run', self.hub.port_block, 'running task untouched')


class ReasonTests(HubCase):
    config = dict(pin_soften=dict(enabled=True, debug_max_24h=2, debug_max_est_s=3600, vram_min_gib=22.0, hw_fairness_group=True))

    def test_pin_soften_rules_and_strict_pins_preserved(self):
        # 1. debug_single_host: first 2 short jobs per family in 24h keep hard pin; 3rd and long jobs auto-soften
        t1 = submit(self.hub, 'dbg-f0', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 1')
        t2 = submit(self.hub, 'dbg-f1', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 2')
        t3 = submit(self.hub, 'dbg-f2', self.now, gpu_gib=8, pools=['pool:a'], est_s=1800, pin_reason='debug_single_host: repro 3')
        t_long = submit(self.hub, 'dbglong-f0', self.now, gpu_gib=8, pools=['pool:a'], est_s=7200, pin_reason='debug_single_host: long')
        self.assertEqual(t1.pools, ['pool:a'])
        self.assertEqual(t2.pools, ['pool:a'])
        self.assertIsNone(t3.pools)
        self.assertIn('pool:a', t3.prefer)
        self.assertIsNone(t_long.pools)
        # 2. vram_physical_min: <=22G softens, >22G keeps hard pin
        tv_small = submit(self.hub, 'vsmall', self.now, gpu_gib=12, pools=['pool:a'], pin_reason='vram_physical_min: wants big card')
        tv_big = submit(self.hub, 'vbig', self.now, gpu_gib=23.5, pools=['pool:a'], pin_reason='vram_physical_min: needs >22G')
        self.assertIsNone(tv_small.pools)
        self.assertEqual(tv_big.pools, ['pool:a'])
        # 3. hw_timing_fairness: converted to fairness_group + soft preference
        tf = submit(self.hub, 'fair-s1', self.now, gpu_gib=12, pools=['pool:a'], pin_reason='hw_timing_fairness: seed compare')
        self.assertIsNone(tf.pools)
        self.assertIn('pool:a', tf.prefer)
        self.assertTrue(bool(tf.fairness_group))
        # 4. sealed_data / checkpoint_resume never soften
        ts = submit(self.hub, 'sealed-eval', self.now, gpu_gib=8, pools=['pool:a'], pin_reason='sealed_data: frozen test')
        self.assertEqual(ts.pools, ['pool:a'])
        # why() surfaces pin_softened details
        round_(self.hub, self.now)
        w = hub_http.why(self.hub, tf.id)
        self.assertIn('pin_softened', w)


class LastingPinTests(HubCase):
    nodes, config = {}, dict(stale_s=600, pools_of_host={}, pin_soften={'enabled': True})

    # ------------------------------------------------------------------ Fix 2: soften_pin & shared_fs_pool
    def test_soften_pin_keeps_hardcoded_shared_fs_paths_even_under_no_privacy_rules(self):
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.policy = {'no_privacy_rules': True, 'colab': {'enabled': True}}
        add_host(self.hub, 'v1', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0)
        add_host(self.hub, 'q1', 'pool:other', self.now, {'0': 24.0}, tier='80g', ram=128.0)
        add_host(self.hub, 'colab', 'pool:drive', self.now, {'0': 22.0}, tier='80g', ram=128.0, caps=['colab'])

        # 1) eval_holdout + hardcoded unaliased /storage/... absolute path MUST NOT soften (neither to pool:other nor Colab)
        hard_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=eval_holdout: shared fs paths\n'
            '/storage/env/bin/python -u extract.py --out-dir /storage/exp/out\n'
        )
        res = self.hub.op_submit([{'name': 'hard-path-eval', 'script': hard_script}], self.now)
        self.assertEqual(res['accepted'], ['hard-path-eval'])
        t = self.hub.tasks['hard-path-eval']
        self.assertEqual(t.pools, ['pool:shared'], 'unaliased host absolute path must prevent pin softening')
        self.assertNotIn('pin_softened', t.hdr)
        self.assertIn('pin_kept_why', t.hdr)

        # 2) shared_fs_pool enum is accepted by pin_gate and NEVER softened even without abs paths in bash wrapper
        sfs_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: reads shared cluster storage inside python\n'
            'python3 run_shared.py\n'
        )
        res2 = self.hub.op_submit([{'name': 'sfs-job', 'script': sfs_script}], self.now)
        self.assertEqual(res2['accepted'], ['sfs-job'])
        t2 = self.hub.tasks['sfs-job']
        self.assertEqual(t2.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t2.hdr)

        # 3) Portable eval_holdout job using ${XK_STAGE_DS:-/storage/ds} STILL softens cleanly!
        port_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# pools=pool:shared\n'
            '# pin_reason=eval_holdout: portable env fallback\n'
            'DATA="${XK_STAGE_DS:-/storage/ds}"\n'
            'python3 run.py --data "$DATA"\n'
        )
        res3 = self.hub.op_submit([{'name': 'portable-eval', 'script': port_script}], self.now)
        self.assertEqual(res3['accepted'], ['portable-eval'])
        t3 = self.hub.tasks['portable-eval']
        self.assertIsNone(t3.pools, 'portable ${XK_STAGE_*:-...} fallback must still allow pin softening')
        self.assertIn('pin_softened', t3.hdr)

    def test_host_credentials_pin_and_secret_script_never_soften_under_no_privacy_rules(self):
        """host_credentials enum + local secret refs stay hard-pinned; softened API/sealed job restores pin on first off-pool failure."""
        self.hub.cfg['no_privacy_rules'] = True
        self.hub.policy = {'no_privacy_rules': True, 'colab': {'enabled': True}}
        add_host(self.hub, 'node-1', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0)
        add_host(self.hub, 'other-1', 'pool:other', self.now, {'0': 80.0}, tier='80g', ram=128.0)

        hc_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=host_credentials: API secrets only on orchestrator\n'
            'python3 run_api.py\n'
        )
        r1 = self.hub.op_submit([{'name': 'api-hc', 'script': hc_script}], self.now)
        self.assertEqual(r1['accepted'], ['api-hc'])
        t1 = self.hub.tasks['api-hc']
        self.assertEqual(t1.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t1.hdr)

        sec_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# pools=pool:shared\n'
            '# pin_reason=sealed_data: local deepseek env\n'
            'source "$HOME/orch/.secrets/deepseek.env"\n'
            'python3 run_api.py\n'
        )
        r2 = self.hub.op_submit([{'name': 'api-sec-ref', 'script': sec_script}], self.now)
        self.assertEqual(r2['accepted'], ['api-sec-ref'])
        t2 = self.hub.tasks['api-sec-ref']
        self.assertEqual(t2.pools, ['pool:shared'])
        self.assertNotIn('pin_softened', t2.hdr)
        self.assertIn('host-local credential/secret path', t2.hdr.get('pin_kept_why', ''))

        soft_script = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# kind=api\n# gpu_gib=0\n# max_retries=3\n# pools=pool:shared\n'
            '# pin_reason=sealed_data: credentials loaded inside python helper\n'
            'python3 launch_wrapper.py\n'
        )
        r3 = self.hub.op_submit([{'name': 'api-soft-restore', 'script': soft_script}], self.now)
        self.assertEqual(r3['accepted'], ['api-soft-restore'])
        t3 = self.hub.tasks['api-soft-restore']
        self.assertIsNone(t3.pools)
        self.assertIn('pin_softened', t3.hdr)

        att = schema.Attempt(
            id='api-soft-restore~1', task='api-soft-restore', host='other-1', slot='other-1/cpu',
            state='running', dispatched_ts=self.now, started_ts=self.now + 1,
        )
        self.hub.attempts[att.id] = att
        t3.state = 'running'
        self.hub.end_attempt(att, 1, self.now + 12, 'exit=1: FileNotFoundError deepseek.env')
        self.assertEqual(t3.pools, ['pool:shared'])
        self.assertEqual(t3.state, 'pending')
        self.assertNotIn('pin_softened', t3.hdr)
        self.assertEqual(t3.hdr['pin_restored']['orig'], ['pool:shared'])
        self.assertEqual(t3.hdr['pin_restored']['failed_host'], 'other-1')


class HoldoutTests(HubCase):
    nodes, config = {'a': [40.0], 'b': [80.0], 'colab': [40.0]}, dict(pin_soften={'enabled': True})

    def test_eval_holdout_softens_to_private_non_colab_pools_while_sealed_stays_pinned(self):
        self.hub.op_stage({
            'register': {'id': 'ds-holdout', 'bytes': 1024, 'privacy_tier': 'normal', 'pool': 'pool:a', 'path': '/mnt/pool_a/holdout'}
        }, self.now)
        res_h = self.hub.op_submit([{
            'name': 'eval-h1',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=16\n# pools=pool:a\n# pin_reason=eval_holdout: holdout split\n# needs=ds-holdout\necho "$XK_STAGE_DS_HOLDOUT"\n',
        }], self.now)
        self.assertEqual(res_h['accepted'], ['eval-h1'])
        th = self.hub.tasks['eval-h1']
        self.assertIsNone(th.pools, 'eval_holdout must soften hard single-pool pin')
        self.assertIn('pool:a', th.prefer)
        self.assertEqual(th.privacy_tier, 'restricted', 'eval_holdout must forbid pool:drive/Colab')
        self.assertIn('pin_softened', th.hdr)

        # Verify solver effective_pools includes private pool:b and excludes pool:drive
        snap = self.hub.build_snapshot(self.now)
        tv = next(x for x in snap.tasks if x.id == 'eval-h1')
        ep = solver.effective_pools(snap, tv)
        self.assertIsNotNone(ep)
        self.assertIn('pool:a', ep)
        self.assertIn('pool:b', ep)
        self.assertNotIn('pool:drive', ep)

        # sealed_data MUST remain strictly hard-pinned
        res_s = self.hub.op_submit([{
            'name': 'eval-sealed',
            'script': '#!/bin/bash\n# line=line-a\n# gpu_gib=16\n# pools=pool:a\n# pin_reason=sealed_data: frozen test\n# needs=ds-holdout\necho "$XK_STAGE_DS_HOLDOUT"\n',
        }], self.now)
        self.assertEqual(res_s['accepted'], ['eval-sealed'])
        ts = self.hub.tasks['eval-sealed']
        self.assertEqual(ts.pools, ['pool:a'])
        self.assertNotIn('pin_softened', ts.hdr)


class InputTests(RelayCase):
    line = 'sm'

    def test_an_input_that_is_only_here_keeps_the_pin(self):
        self.hub.cfg['pin_soften'] = dict(enabled=True, hw_fairness_group=True)
        job = self.submit('keep-pin', line='rl', gpu_gib=8.0, pools=['pool:a'], pin_reason='hw_timing_fairness: 25gb local', needs=['unreg-25gb'])
        self.assertEqual(job.pools, ['pool:a'])

    def test_the_user_hears_that_a_pin_was_dropped(self):
        self.hub.cfg['pin_soften'] = dict(enabled=True, debug_max_est_s=3600.0, debug_max_24h=1)
        for n in range(2):
            header = dict(line='sm', gpu_gib=4.0, est_s=600, pools=['pool:a'], pin_reason=f'debug_single_host: s{n}')
            answer = self.hub.op_submit([dict(name=f'dbg-s{n}', script='sleep 1\n', header=header)], self.now + n)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as said:
            xctl.show_submit(answer, as_json=False)
        self.assertIn('WARNING dbg-s1: PIN_SOFTENED', said.getvalue())


class MoveTests(HubCase):
    nodes, config = {}, dict(stale_s=600, pools_of_host={}, pin_soften={'enabled': True})

    # ------------------------------------------------------------------ Fix 3: host-level migrate
    def test_migrate_machine_level_target_cpu_and_gpu_without_cache_collision(self):
        # Multi-host pool:shared with 3 nodes: node-2 is completely idle/huge, node-1 is slightly busier
        add_host(self.hub, 'node-1', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0, load1m=8.0)
        add_host(self.hub, 'node-2', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0, cpu=64)
        add_host(self.hub, 'node-3', 'pool:shared', self.now, {'0': 80.0}, tier='80g', ram=128.0, cpu=64)
        add_host(self.hub, 'other-1', 'pool:other', self.now, {'0': 80.0}, tier='80g', ram=128.0, cpu=64)

        cpu_sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=0\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: multi-host shared fs\n'
            'python3 run.py\n'
        )
        gpu_sc = (
            '#!/usr/bin/env bash\n'
            '# line=line-a\n# gpu_gib=8\n# cpu=4\n# pools=pool:shared\n'
            '# pin_reason=shared_fs_pool: multi-host shared fs\n'
            'python3 train.py\n'
        )
        self.hub.op_submit([
            {'name': 'cpu-pin', 'script': cpu_sc},
            {'name': 'cpu-sib', 'script': cpu_sc},
            {'name': 'gpu-pin', 'script': gpu_sc},
        ], self.now)

        # Migrate cpu-pin & gpu-pin to single machine node-1 (--replace)
        r1 = self.hub.op_update('cpu-pin', {'pools_set': ['node-1']})
        r2 = self.hub.op_update('gpu-pin', {'pools_set': ['host:node-1']})
        self.assertEqual(r1['pools'], ['pool:shared'])
        self.assertEqual(r1['hdr']['target_hosts'], ['node-1'])
        self.assertEqual(r2['pools'], ['pool:shared'])
        self.assertEqual(r2['hdr']['target_hosts'], ['node-1'])

        snap = self.hub.build_snapshot(self.now)
        decs = {d.task: d.slot for d in solver.solve(snap, self.now) if d.kind == 'run'}
        # cpu-pin & gpu-pin MUST land strictly on node-1 even though node-2/node-3 have lower CPU cost
        self.assertEqual(decs['cpu-pin'], 'node-1/cpu')
        self.assertEqual(decs['gpu-pin'], 'node-1/0')
        # cpu-sib (same pool, no target_hosts) must NOT suffer best_fast/elig cache collision and takes idle node-2 or node-3
        self.assertIn(decs['cpu-sib'], ('node-2/cpu', 'node-3/cpu'))

        # why() exposes target_hosts and per-host rejection reason
        self.hub.snap = snap
        self.hub.publish(self.now, 0.0, 0)
        w = hub_http.why(self.hub, 'cpu-pin', unpin=True)
        self.assertEqual(w.get('target_hosts'), ['node-1'])
        n2_row = next(r for r in w['hosts'] if r['host'] == 'node-2')
        self.assertIn('not in target hosts', n2_row['reason'])

        # pools_add on host-pinned task appends node-3 while keeping node-2 excluded
        r3 = self.hub.op_update('cpu-pin', {'pools_add': ['node-3']})
        self.assertEqual(r3['hdr']['target_hosts'], ['node-1', 'node-3'])

        # pools_set with pool:shared clears target_hosts back to full pool
        r4 = self.hub.op_update('cpu-pin', {'pools_set': ['pool:shared']})
        self.assertEqual(r4['pools'], ['pool:shared'])
        self.assertNotIn('target_hosts', r4['hdr'])

        # Mixed target: node-1 + pool:other -> expands pool:other hosts cleanly
        r5 = self.hub.op_update('cpu-pin', {'pools_set': ['node-1', 'pool:other']})
        self.assertEqual(r5['pools'], ['pool:other', 'pool:shared'])
        self.assertEqual(r5['hdr']['target_hosts'], ['node-1', 'other-1'])

        # Unknown host raises ValueError
        with self.assertRaises(ValueError):
            self.hub.op_update('cpu-pin', {'pools_set': ['host:does-not-exist']})

    def test_xctl_migrate_output_includes_hosts_when_pinned(self):
        fake_host_resp = {'pools': ['pool:shared'], 'hdr': {'target_hosts': ['node-1']}}
        fake_pool_resp = {'pools': ['pool:shared'], 'hdr': {}}
        with mock.patch.object(hub_api, 'post', return_value=fake_host_resp), \
             mock.patch('builtins.print') as mprint:
            xctl.main(['migrate', 'job-a', '--to', 'node-1', '--replace'])
            out = json.loads(mprint.call_args[0][0])
            self.assertEqual(out['job-a'], {'pools': ['pool:shared'], 'hosts': ['node-1']})

        with mock.patch.object(hub_api, 'post', return_value=fake_pool_resp), \
             mock.patch('builtins.print') as mprint:
            xctl.main(['migrate', 'job-a', '--to', 'pool:shared', '--replace'])
            out = json.loads(mprint.call_args[0][0])
            self.assertEqual(out['job-a'], ['pool:shared'])


class AfterTests(HubCase):
    def test_nodes_with_a_shared_file_system_are_one_place(self):
        add_host(self.hub, 'c', 'pool:c', self.now)
        submit(self.hub, 'train', self.now).state = 'done'
        self.hub.done_host['train'] = 'b'
        submit(self.hub, 'evaluate', self.now, after=['train'], pools=['pool:a', 'pool:b', 'pool:c'], pin_reason='sealed_data: a test')
        places = lambda: {job.id: job.pools for job in round_(self.hub, self.now).tasks}['evaluate']
        self.assertEqual(places(), {'pool:b'})
        self.hub.cfg['relay'] = {'shared_fs': [{'pools': ['pool:a', 'pool:b', 'pool:elsewhere']}]}
        self.assertEqual(places(), {'pool:a', 'pool:b'})


class GateTests(HubCase):
    config = dict(pin_soften=dict(enabled=True, debug_max_24h=2, debug_max_est_s=3600, vram_min_gib=22.0, hw_fairness_group=True))

    def test_pure_gate_after_relaxes_dep_local_while_data_after_stays_local(self):
        # 1. Pure gate parent (preflight) runs on pool:a; downstream shards without --anywhere must not be locked to pool:a
        p_gate = submit(self.hub, 'vision-crop-preflight-01', self.now, gpu_gib=8, pools=['pool:a'],
                        pin_reason='debug_single_host: preflight')
        p_gate.state = 'done'
        self.hub.done_host[p_gate.id] = 'a'
        self.hub.db.put_task(p_gate)
        # Fill pool:a cards while leaving pool:b idle
        a_busy = submit(self.hub, 'fill-a', self.now, gpu_gib=20, pools=['pool:a'],
                        pin_reason='debug_single_host: occupy a')
        run_att(self.hub, a_busy, 'a/0', self.now)
        child_gate = submit(self.hub, 'vision-crop-shard-01', self.now + 1, gpu_gib=12, after=[p_gate.id])
        s = round_(self.hub, self.now + 2)
        decs = H.solver.solve(s, self.now + 2)
        placed = {d.task: d.slot for d in decs}
        self.assertIn(child_gate.id, placed, 'pure-gate --after child should fan out to idle pool:b')
        self.assertTrue(placed[child_gate.id].startswith('b/'))
        # 2. Real train -> eval chain (non-gate parent) retains dep_local=1 so it stays with parent outputs
        p_train = submit(self.hub, 'sm-sft-v1', self.now, gpu_gib=8, pools=['pool:a'],
                         pin_reason='checkpoint_resume: local')
        p_train.state = 'done'
        self.hub.done_host[p_train.id] = 'a'
        self.hub.db.put_task(p_train)
        child_eval = submit(self.hub, 'sm-eval-v1', self.now + 1, gpu_gib=12, after=[p_train.id])
        s2 = round_(self.hub, self.now + 3)
        decs2 = H.solver.solve(s2, self.now + 3)
        self.assertNotIn(child_eval.id, {d.task for d in decs2}, 'non-gate child should keep dep_local and not cross pools')
        # 3. Gate parent whose child explicitly reads parent output path still keeps dep_local=1
        child_gate.state = 'done'
        self.hub.db.put_task(child_gate)
        p_probe = submit(self.hub, 'sm-probe-01', self.now, gpu_gib=8, pools=['pool:a'],
                         pin_reason='debug_single_host: p', outputs=['runs/probe_cfg.json'])
        p_probe.state = 'done'
        self.hub.done_host[p_probe.id] = 'a'
        self.hub.db.put_task(p_probe)
        r3 = self.hub.op_submit([dict(
            name='sm-main-01',
            script='#!/usr/bin/env bash\npython3 run.py --cfg runs/probe_cfg.json\n',
            header=dict(gpu_gib=12, after=[p_probe.id]),
        )], self.now + 1)
        self.assertEqual(r3['accepted'], ['sm-main-01'])
        child_reads = self.hub.tasks['sm-main-01']
        s3 = round_(self.hub, self.now + 4)
        decs3 = H.solver.solve(s3, self.now + 4)
        self.assertNotIn(child_reads.id, {d.task for d in decs3}, 'child reading parent output path must retain dep_local')
