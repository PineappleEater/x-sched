"""Submission boundary cases for GPU-step linting and affirmative runtime receipts."""
import pathlib
import tempfile
import unittest

from x_sched.gates import perf_gate as pg


class ZeroValleyBoundaryTests(unittest.TestCase):
    def rules(self, source):
        return {p[0] for p in pg._zero_valley_ast_problems(source)}

    def test_epoch_batch_periodic_logging_is_allowed(self):
        source = '''def train(loader, model, opt):
    for epoch in range(3):
        for step, batch in enumerate(loader):
            loss = model(batch).mean()
            loss.backward()
            opt.step()
            if step % 50 == 0:
                print(loss.item())
'''
        self.assertNotIn('inner_step_gpu_sync', self.rules(source))

    def test_nonlogging_else_branch_is_checked(self):
        source = '''def train(loader, model, opt):
    for step, batch in enumerate(loader):
        loss = model(batch).mean()
        loss.backward()
        if step % 50 == 0:
            print(loss.detach())
        else:
            val = loss.item()
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_microbatch_periodic_logging_remains_a_blocker(self):
        source = '''def train(loader, model, opt):
    for step, chunks in enumerate(loader):
        for mb in chunks:
            loss = model(mb).mean()
            loss.backward()
            if step % 50 == 0:
                print(loss.item())
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_nonlogging_modulo_condition_is_not_an_exemption(self):
        source = '''def train(loader, model, opt):
    for step, batch in enumerate(loader):
        loss = model(batch).mean()
        loss.backward()
        if step % 2:
            val = loss.item()
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_sync_in_branch_condition_is_checked(self):
        source = '''def train(loader, model, opt):
    for batch in loader:
        loss = model(batch).mean()
        loss.backward()
        if loss.item() > 0:
            pass
        opt.step()
'''
        self.assertIn('inner_step_gpu_sync', self.rules(source))

    def test_sync_and_multiple_backward_in_exception_handler_are_checked(self):
        source = '''def train(loader, model, opt):
    for batch in loader:
        try:
            loss = model(batch).mean()
        except ValueError:
            fallback = model(batch).sum()
            fallback.backward()
            another = model(batch).mean()
            another.backward()
            print(fallback.item())
        opt.step()
'''
        rules = self.rules(source)
        self.assertIn('inner_step_gpu_sync', rules)
        self.assertIn('unfused_multi_backbone_backward', rules)

    def test_receipt_requires_affirmative_token_record(self):
        invalid = [
            '# ZERO_SYNC_GUARD_OK\nsync_guard: false\n',
            'sync_guard: ZERO_SYNC_GUARD_OK=false\n',
            'notes: ZERO_SYNC_GUARD_OK not measured\n',
            'example: sync_guard: ZERO_SYNC_GUARD_OK\n',
        ]
        valid = ['sync_guard: ZERO_SYNC_GUARD_OK\n', 'ZERO_SYNC_GUARD_OK\n']
        with tempfile.TemporaryDirectory() as td:
            receipt = pathlib.Path(td, 'probe.txt')
            for text in invalid + valid:
                with self.subTest(text=text):
                    receipt.write_text(text)
                    self.assertEqual(pg.receipt_has_zero_sync_guard('probe.txt', td), text in valid)

    def test_formal_lint_does_not_waive_sync_for_a_commented_token(self):
        with tempfile.TemporaryDirectory() as td:
            pathlib.Path(td, 'train.py').write_text('''def train(loader, model, opt):
    for batch in loader:
        loss = model(batch).mean()
        loss.backward()
        val = loss.item()
        opt.step()
''')
            pathlib.Path(td, 'probe.txt').write_text('# ZERO_SYNC_GUARD_OK\nsync_guard: false\n')
            script = '# kind=train-large\n# perf_receipt=probe.txt\npython3 train.py\n'
            problems, _ = pg.static_antipattern_problems(
                'train-job', script, pg.job_directives(script), td, h={'gpu_gib': 40})
            self.assertTrue(any('inner_step_gpu_sync' in p for p in problems), problems)


if __name__ == '__main__':
    unittest.main()
