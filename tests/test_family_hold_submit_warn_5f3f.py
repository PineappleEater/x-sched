import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from x_sched.kernel import hub_breaker, xctl


class FamilyHoldSubmitWarningTest(unittest.TestCase):
    def test_helper_warns_only_for_held_family(self):
        holds = {'exp-v2-fam': {'reason': 'rc=1 quick fail', 'since': 100.0}}
        w = hub_breaker._family_hold_submit_warning('exp-v2-fam', holds)
        self.assertIn('FAMILY_HOLD_ACTIVE', w)
        self.assertIn('xctl family resume exp-v2-fam', w)
        self.assertEqual(hub_breaker._family_hold_submit_warning('clean-fam', holds), '')

    def test_show_submit_prints_warning_to_stderr(self):
        res = {
            'accepted': ['exp-v2-fam-v2'],
            'rejected': {},
            'warnings': {'exp-v2-fam-v2': hub_breaker._family_hold_submit_warning('exp-v2-fam', {'exp-v2-fam': {'reason': 'boom'}})},
        }
        out_s, err_s = io.StringIO(), io.StringIO()
        with redirect_stdout(out_s), redirect_stderr(err_s):
            xctl.show_submit(res, as_json=False)
        self.assertIn('submitted exp-v2-fam-v2', out_s.getvalue())
        self.assertIn('FAMILY_HOLD_ACTIVE', err_s.getvalue())


if __name__ == '__main__':
    unittest.main()
