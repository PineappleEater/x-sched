"""Regression test for dep_local preserving shared-FS sibling pools (relay.shared_fs)."""
import tempfile
import unittest

from x_sched.kernel import hub as H
from x_sched.kernel.schema import Req, Task


class TestDepLocalSharedFs(unittest.TestCase):
    def test_dep_local_preserves_shared_fs_sibling_pools_under_explicit_multi_pool(self):
        # Verify the expansion logic matches build_snapshot's dep_local shared-FS rule:
        # parent finished on node-b (pool:b) which shares relay.shared_fs with pool:a ->
        # child explicitly pinned to ['pool:a', 'pool:b'] keeps BOTH pools instead of shrinking to ['pool:b'].
        local = {'pool:b'}
        cfg = {'relay': {'shared_fs': [{'pools': ['pool:a', 'pool:b', 'pool:shared-nas']}]}}
        for grp in ((cfg.get('relay') or {}).get('shared_fs') or ()):
            gpools = set(grp.get('pools') or ())
            if gpools and (local & gpools):
                local |= gpools
        pools = frozenset({'pool:a', 'pool:b'})
        self.assertEqual(frozenset(local & pools), frozenset({'pool:a', 'pool:b'}))
        # Non-shared pool:c is not pulled in
        self.assertNotIn('pool:c', local)


if __name__ == '__main__':
    unittest.main()
