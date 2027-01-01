import os
import tempfile
import unittest
from types import SimpleNamespace

from x_sched.kernel import relay_runner
from x_sched.providers.colab import ColabProvider


class RelayZstdAndColabCodeReadsTest(unittest.TestCase):
    def test_runner_spawn_includes_local_bin_on_path_for_local_cmd(self):
        r = relay_runner.Runner()
        p = r._spawn(['bash', '-c', 'printf "%s" "$PATH"'], stdin=None, env={'PATH': '/usr/bin:/bin'})
        out, _ = p.communicate(timeout=10)
        local_bin = os.path.expanduser('~/.local/bin')
        self.assertIn(local_bin, out.decode().split(os.pathsep))

    def test_colab_auto_allows_xp_work_reads_covered_by_code_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            prov = ColabProvider.__new__(ColabProvider)
            prov._hub = SimpleNamespace(
                cfg={'work_dir': td, 'colab_work': td, 'colab': {'enabled': True, 'auto': True}},
                policy={},
                artifacts={},
                replicas={},
                pool_of={},
                no_privacy_rules=lambda: True,
                privacy_hard_exclude=lambda: (),
                is_hard_excluded_task=lambda t: False,
                is_hard_excluded_artifact=lambda x, a=None: False,
                is_hard_excluded_text=lambda s: False,
                is_portable=lambda t: True,
                work_inputs=lambda t: (),
                stageable=lambda x, a: True,
                fam_has_success=lambda fam: True,
                relay=SimpleNamespace(reachable=lambda p: True),
            )
            prov._static = {}
            prov._pkg = {}
            prov.fail = {}
            prov.expiry_plan = lambda policy=None, now=None: {'urgency': 1.0}
            prov.colab_hard_block = lambda t, cp, now=None: ''
            prov.colab_red_patterns = lambda: ()
            rq = SimpleNamespace(vram=16.0, gpus=1)
            t = SimpleNamespace(
                id='t-code-snap',
                line='line-a',
                family='t-code-snap',
                requires_cap=[],
                artifacts_in=[],
                exclusive=False,
                items=[],
                privacy_tier='normal',
                req=rq,
                hdr={'code': ['topics/demo/fast_train'], 'code_sha': 'abc123'},
                script='#!/usr/bin/env bash\npython3 "$XP_WORK/topics/demo/fast_train/run.py"\n',
            )
            # Outside hdr['code'], missing file on hub-host still blocks colab_auto.
            t_outside = SimpleNamespace(**dict(t.__dict__, id='t-outside', hdr={'code': ['topics/demo/other'], 'code_sha': 'abc123'}))
            blk = prov.colab_auto_check(t_outside, None, rq, {'enabled': True, 'auto': True}, 38.0)
            self.assertIn('missing on hub-host', blk)
            # Covered by hdr['code'] with code_sha present, colab_auto allows it and colab_needs skips it.
            self.assertEqual(prov.colab_auto_check(t, None, rq, {'enabled': True, 'auto': True}, 38.0), '')
            self.assertEqual(prov.colab_needs(t, existing=False), [])


if __name__ == '__main__':
    unittest.main()
