"""Nodes that are started when a job needs them."""
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from support.home import new_folder
from support.hubs import new_cloud_hub
from support.wait import wait_until

from x_sched.kernel.schema import Decision, Slot
from x_sched.providers import Provider, ProviderRegistry, ShellProvider, build_shell_providers

NOW = 1_760_000_000.0


class RegistryTests(unittest.TestCase):
    def test_register_lookup_priority_and_prepare_run_chaining(self):
        class GenericProvider(Provider):
            name = 'generic'
            pool = ''

            def matches_slot(self, slot):
                return True

            def prepare_run(self, task, slot, cmd):
                cmd['trace'] = list(cmd.get('trace', [])) + ['generic']
                return cmd

        class RunPodProvider(Provider):
            name = 'runpod'
            pool = 'pool:runpod'

            def prepare_run(self, task, slot, cmd):
                cmd['trace'] = list(cmd.get('trace', [])) + ['runpod']
                cmd['provider_tag'] = 'runpod-v1'
                return cmd

        reg = ProviderRegistry()
        gen = GenericProvider()
        rp = RunPodProvider()
        reg.register(gen)
        reg.register(rp)

        self.assertIn('runpod', reg)
        self.assertEqual(len(reg), 2)
        self.assertEqual(reg.names(), ('generic', 'runpod'))
        self.assertEqual(reg.for_pool('pool:runpod'), [rp])
        self.assertEqual(reg.for_pool('pool:missing'), [])

        with self.assertRaises(ValueError):
            reg.register(rp, replace=False)

        slot_rp = Slot('rp-0/0', 'rp-0', '0', 'h100', 80.0, 'pool:runpod', 'acquirable')
        slot_other = Slot('node-a/0', 'node-a', '0', '4090', 24.0, 'pool:a', 'up')

        # Exact pool match beats generic provider even though generic was registered first.
        self.assertIs(reg.for_slot(slot_rp), rp)
        self.assertIs(reg.for_slot(slot_other), gen)

        cmd = reg.prepare_run(None, slot_rp, {'cmd': 'run'})
        self.assertEqual(cmd['trace'], ['runpod', 'generic'])
        self.assertEqual(cmd['provider_tag'], 'runpod-v1')

        # Default base Provider acquire/release return structured failure dicts.
        self.assertFalse(rp.acquire(slot_rp)['ok'])
        self.assertFalse(rp.release(slot_rp)['ok'])

        self.assertIs(reg.unregister('runpod'), rp)
        self.assertIsNone(reg.get('runpod'))


class ShellProviderTests(unittest.TestCase):
    def test_mock_acquire_and_release_from_booking_virtual_slots_and_providers_cfg(self):
        td = new_folder(self)
        log_file = os.path.join(td, 'events.log')
        py = sys.executable
        acq_tmpl = f'{py} -c "import sys; open({log_file!r}, \'a\').write(\'ACQ {{host}} {{index}} {{pool}}\\n\'); print(\'booted {{slot}}\')"'
        rel_tmpl = f'{py} -c "import sys; open({log_file!r}, \'a\').write(\'REL {{host}} {{index}} {{pool}}\\n\'); print(\'released {{slot}}\')"'

        cfg = {
            'providers': {
                'runpod': {
                    'type': 'shell',
                    'pool': 'pool:runpod',
                    'acquire_cmd': acq_tmpl,
                    'release_cmd': rel_tmpl,
                },
                'slurm-gpu': {
                    'type': 'shell',
                    'pool': 'pool:slurm',
                    'acquire_cmd': f'{py} -c "import sys; print(\'quota full\'); sys.exit(2)"',
                    'release_cmd': f'{py} -c "print(\'ok\')"',
                },
            },
            'booking': {
                'lambda-0': {
                    'acquire_cmd': acq_tmpl,
                    'release_cmd': rel_tmpl,
                },
            },
            'virtual_slots': [
                {
                    'host': 'vnode',
                    'index': '0',
                    'pool': 'pool:virt',
                    'acquire_cmd': acq_tmpl,
                    'release_cmd': rel_tmpl,
                },
            ],
        }

        provs = build_shell_providers(cfg)
        reg = ProviderRegistry(provs)
        self.assertIn('runpod', reg)
        self.assertIn('slurm-gpu', reg)
        self.assertIn('shell', reg)

        rp_slot = Slot('rp-a/0', 'rp-a', '0', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='rp')
        lam_slot = Slot('lambda-0/1', 'lambda-0', '1', 'h100', 80.0, 'pool:lambda', 'acquirable', quota_group='lam')
        v_slot = Slot('vnode/0', 'vnode', '0', 'l4', 22.0, 'pool:virt', 'acquirable')
        slurm_slot = Slot('slurm-0/0', 'slurm-0', '0', 'a100', 80.0, 'pool:slurm', 'acquirable', quota_group='slurm')

        self.assertEqual(reg.for_slot(rp_slot).name, 'runpod')
        self.assertEqual(reg.for_slot(lam_slot).name, 'shell')
        self.assertEqual(reg.for_slot(v_slot).name, 'shell')
        self.assertEqual(reg.for_slot(slurm_slot).name, 'slurm-gpu')

        r1 = reg.for_slot(rp_slot).acquire(rp_slot)
        self.assertTrue(r1['ok'])
        self.assertEqual(r1['rc'], 0)
        self.assertIn('booted rp-a/0', r1['out'])

        r2 = reg.for_slot(lam_slot).release(lam_slot)
        self.assertTrue(r2['ok'])
        self.assertIn('released lambda-0/1', r2['out'])

        r3 = reg.for_slot(v_slot).acquire(v_slot)
        self.assertTrue(r3['ok'])

        r4 = reg.for_slot(slurm_slot).acquire(slurm_slot)
        self.assertFalse(r4['ok'])
        self.assertEqual(r4['rc'], 2)
        self.assertIn('quota full', r4['out'])

        lines = Path(log_file).read_text().splitlines()
        self.assertEqual(
            lines,
            [
                'ACQ rp-a 0 pool:runpod',
                'REL lambda-0 1 pool:lambda',
                'ACQ vnode 0 pool:virt',
            ],
        )

    def test_shell_provider_timeout_and_quota_group_serialization(self):
        overlap = []
        active = 0
        mu = threading.Lock()

        def fake_runner(cmd: str, timeout: float):
            nonlocal active
            if 'slow' in cmd:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            with mu:
                active += 1
                overlap.append(active)
            time.sleep(0.05)
            with mu:
                active -= 1
            return 0, 'done'

        prov = ShellProvider(
            name='runpod',
            pool='pool:runpod',
            acquire_cmd='boot {slot}',
            release_cmd='stop {slot}',
            timeout_s=5.0,
            runner=fake_runner,
        )
        s0 = Slot('rp/0', 'rp', '0', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='qg1')
        s1 = Slot('rp/1', 'rp', '1', 'a100', 80.0, 'pool:runpod', 'acquirable', quota_group='qg1')

        results = []
        t0 = threading.Thread(target=lambda: results.append(prov.acquire(s0)))
        t1 = threading.Thread(target=lambda: results.append(prov.acquire(s1)))
        t0.start()
        t1.start()
        t0.join()
        t1.join()

        self.assertEqual(len(results), 2)
        self.assertTrue(all(r['ok'] for r in results))
        self.assertEqual(max(overlap), 1, 'calls in the same quota_group must be serialized')

        tout_res = prov.run_command('slow-cmd', lock_key='t')
        self.assertFalse(tout_res['ok'])
        self.assertEqual(tout_res['rc'], -9)
        self.assertIn('timeout', tout_res['out'])

        unconfigured = ShellProvider(name='empty', pool='pool:none')
        miss = unconfigured.acquire(Slot('x/0', 'x', '0', 'a100', 80.0, 'pool:none', 'acquirable'))
        self.assertFalse(miss['ok'])
        self.assertEqual(miss['rc'], -2)

    def test_hub_dispatches_shell_provider_on_acquire_and_release(self):
        td = new_folder(self)
        marker = Path(td, 'ran.txt')
        write = lambda what: f'{sys.executable} -c "open({str(marker)!r}, \'a\').write(\'{what}:{{slot}}\\n\')"'
        runpod = dict(type='shell', pool='pool:runpod', acquire_cmd=write('acq'), release_cmd=write('rel'))
        hub = new_cloud_hub(td, providers={'runpod': runpod}, virtual_slots=[dict(host='rp-0', index='0', tier='a100', vram_gib=80, pool='pool:runpod', quota_group='rp')])
        self.assertIn('runpod', hub.providers)
        hub.apply(Decision('acquire', slot='rp-0/0', reason='demand'), NOW)
        hub.apply(Decision('release', slot='rp-0/0', reason='idle'), NOW + 10)
        wait_until(lambda: marker.exists() and len(marker.read_text().splitlines()) == 2)
        self.assertEqual(sorted(marker.read_text().splitlines()), ['acq:rp-0/0', 'rel:rp-0/0'])
