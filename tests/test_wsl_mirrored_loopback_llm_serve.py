import unittest
from types import SimpleNamespace

from x_sched.kernel import hub_snapshot
from x_sched.kernel.solver_plugins import HostCapsFilter, EvalCtx


class WslMirroredLoopbackLlmServeTest(unittest.TestCase):
    def test_unpinned_llm_serve_with_127_0_0_1_is_flagged(self):
        t = SimpleNamespace(
            hdr={'kind': 'llm-serve'},
            pools=None,
            script='#!/bin/bash\nvllm serve --host 127.0.0.1 --port 19584\n',
        )
        self.assertTrue(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t))

    def test_llm_serve_using_xp_local_host_or_127_0_0_2_is_allowed(self):
        for body in (
            'vllm serve --host "${XP_LOCAL_HOST:-127.0.0.1}" --port 19584\n',
            'vllm serve --host 127.0.0.2 --port 19584\n',
        ):
            t = SimpleNamespace(hdr={'kind': 'llm-serve'}, pools=None, script=body)
            self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t))

    def test_non_llm_serve_or_explicitly_pinned_is_not_flagged(self):
        t_train = SimpleNamespace(hdr={'kind': 'train-small'}, pools=None, script='curl http://127.0.0.1:8000\n')
        t_pinned = SimpleNamespace(hdr={'kind': 'llm-serve'}, pools=['pool:gpu-node-a'], script='vllm serve --host 127.0.0.1\n')
        self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t_train))
        self.assertFalse(hub_snapshot._llm_serve_hardcodes_127_0_0_1(t_pinned))

    def test_host_caps_filter_blocks_wsl_mirrored_only_and_allows_normal_linux(self):
        f = HostCapsFilter('host_caps')
        task = SimpleNamespace(requires_cap=frozenset({'loopback_127_0_0_1'}))
        wsl_ctx = SimpleNamespace(host=SimpleNamespace(caps=frozenset({'wsl_mirrored_loopback'})))
        lin_ctx = SimpleNamespace(host=SimpleNamespace(caps=frozenset()))
        reason = f.check(None, task, wsl_ctx)
        self.assertIsNotNone(reason)
        self.assertIn('127.0.0.2', reason)
        self.assertIsNone(f.check(None, task, lin_ctx))

    def test_exec_wrapper_proxy_never_tagged_wsl_mirrored_loopback(self):
        from x_sched.kernel import agent
        a = agent.Agent.__new__(agent.Agent)
        a.cfg = {'exec_wrapper': ['python3', 'colab.py']}
        self.assertFalse(a._is_wsl_mirrored_loopback('/proc/version', '/'))


if __name__ == '__main__':
    unittest.main()
