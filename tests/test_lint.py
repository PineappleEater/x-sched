"""Mistakes in the code of a job that waste a GPU."""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from support.home import new_folder

from x_sched.cluster import cluster_json
from x_sched.gates import lint, perf_gate
from x_sched.gates.directives import jobs_of
from x_sched.gates.training_step import slow_training_steps
from x_sched.kernel.schema import header


class LintCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(new_folder(self))
        config = self.root / 'cluster.json'
        config.write_text(json.dumps(dict(extra_abs_roots=['/lab/'])))
        for patch in (mock.patch.dict(os.environ, {'XK_CLUSTER_CONFIG': str(config)}), mock.patch.object(lint.runstats, 'measured_before', side_effect=lambda name, exact: self.before)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(cluster_json.reset_profile_cache)
        cluster_json.reset_profile_cache()
        self.before = {}

    def find(self, script, files=None, others=None, **said):
        """({rule: where} for the problems, the same for the warnings, the rules that were skipped)"""
        for name, text in (files or {}).items():
            (self.root / name).write_text(text)
        job, = jobs_of([dict(name='j', script=script, header={'gpu_gib': 20, **{k: v for k, v in said.items() if k in ('gpu_gib', 'needs', 'after', 'pools', 'code', 'exclusive_gpu')}})],
                       header, str(self.root), {})
        job.d.update({k: str(v) for k, v in said.items()})
        found = perf_gate.Findings()
        lint.check(job, found, others or {})
        return [[self.rule(text) for text in texts] for texts in (found.problems, found.warnings)] + [[rule for rule, _ in found.exempts]]

    @staticmethod
    def rule(text):
        return text.split('[', 1)[1].split(']')[0]


class PatternTests(LintCase):
    def test_what_a_script_or_its_code_must_not_do(self):
        for rule, text in (('no_bytecode', 'export PYTHONDONTWRITEBYTECODE=1'), ('video_auto_threads', 'stream.thread_type = "AUTO"'), ('video_auto_threads', "stream.thread_type = 'FRAME'"),
                           ('fullframe_rgb48_rot90', 'a = frame.to_ndarray(format="rgb48le")\na = np.rot90(a)'), ('fullframe_rgb48_rot90', 'a = np.rot90(a); save(a, "rgb48le")'),
                           ('nas_cp_tree', 'cp -a /storage/toolbox /tmp/x'), ('nas_cp_tree', 'cp -r $HOME/.venv /tmp/x'), ('nas_cp_tree', 'cp -R /lab/env /tmp/x')):
            with self.subTest(text):
                self.assertEqual(self.find(text), [[rule], [], []])
                self.assertEqual(self.find('python3 tool.py', {'tool.py': text}), [[rule], [], []], 'the same in a file that the script names')
                self.assertEqual(self.find(text, perf_lint_exempt='as in the paper'), [[], [], [f'perf_lint_exempt({rule})']])
                self.assertEqual(self.find(text, perf_lint_exempt='1'), [[rule], [], []])
                self.assertEqual(self.find('# ' + text.replace('\n', '\n# ')), [[], [], []], 'a comment does nothing')
        for text in ('PYTHONDONTWRITEBYTECODE=0', 'stream.thread_type = "SLICE"', 'cp /storage/a.tar /tmp/x', 'cp -a ./mine /tmp/x', 'python3 gone.py'):
            with self.subTest(text):
                self.assertEqual(self.find(text), [[], [], []])
        self.assertEqual(self.find('python3 huge.py', {'huge.py': 'PYTHONDONTWRITEBYTECODE=1' + ' ' * 262144}), [[], [], []])

    def test_a_vllm_server_that_shares_its_gpu_says_how_much_it_takes(self):
        rule = 'vllm_shared_no_kv_bytes'
        for script, files, said, expected in (('vllm serve m', {}, {}, [rule]), ('python3 run.py', {'run.py': 'llm = vllm.LLM(m)'}, {}, [rule]), ('vllm serve m --kv-cache-memory-bytes 9G', {}, {}, []),
                                              ('vllm serve m', {}, {'exclusive_gpu': '1'}, []), ('vllm serve m', {}, {'gpu_gib': 0}, []),
                                              ('python3 run.py', {'run.py': 'cmd = build_vllm_cmd(m)\nvllm.LLM(m)'}, {}, [])):
            with self.subTest(script, files=files, **said):
                self.assertEqual(self.find(script, files, **said)[0], expected)


class WarningTests(LintCase):
    def test_data_that_a_job_asks_for_and_does_not_use(self):
        env, path = 'LINT_NEEDS_STAGE_ENV', 'LINT_NEEDS_HARDCODED_PATH'
        files = {'a.yaml': 'data: /storage/me/x.npy', 'b.yaml': 'data: x.npy'}
        for script, said, expected in (('run', {}, []), ('run', {'needs': ['ds']}, [env]), ('run $XK_STAGE_DS', {'needs': ['ds']}, []), ('run $XP_DATA', {'needs': ['ds']}, []),
                                       ('run --config a.yaml', {'needs': ['ds']}, [env, path]), ('run --config b.yaml', {'needs': ['ds']}, [env]), ('run --config gone.yaml', {'needs': ['ds']}, [env]),
                                       ('run', {'needs': ['ds'], 'code': ['b.yaml', 'a.yaml', 'src']}, [env, path]), ('run', {'needs': ['ds'], 'perf_lint_exempt': 'the image has it'}, [])):
            with self.subTest(script, **said):
                self.assertEqual(self.find(script, files, **said), [[], expected, []])

    def test_outputs_that_stay_where_the_first_job_ran(self):
        rule, first = 'LINT_AFTER_POOL_OR_NEEDS', dict(outputs=['out/'], pools=['pool:a'])
        for said, others, expected in (({'after': ['first']}, {'first': first}, [rule]), ({'after': ['first']}, {}, []), ({'after': ['first']}, {'first': dict(outputs=['out/'])}, []),
                                       ({'after': ['first']}, {'first': dict(pools=['pool:a'])}, []), ({'after': ['first']}, {'first': dict(outputs='out/, log/', pins='a')}, [rule]), ({'after': 'zero, first'}, {'first': dict(outputs=['out/'], machines=['a'])}, [rule]),
                                       ({'after': ['first'], 'needs': ['ds']}, {'first': first}, []),
                                       ({'after': ['first'], 'pools': ['pool:a']}, {'first': first}, []), ({}, {'first': first}, [])):
            with self.subTest(said, others=others):
                self.assertEqual(self.find('run $XP_DATA', others=others, **said), [[], expected, []])

    def test_videos_that_the_cpu_decodes_for_an_evaluation(self):
        rule, why = 'LINT_EVAL_PYAV_DECODE', dict(cpu_phase_ok='it cannot be split')
        for text, said, expected in (('import av', {'kind': 'eval'}, [rule]), ('from av import open', {'kind': 'eval'}, [rule]), ('av.open(p)', {'kind': 'eval', **why}, [rule]), ('import av', {'kind': 'train-large'}, []),
                                     ('import av', {'kind': 'eval', 'gpu_gib': 0}, []), ('import this', {'kind': 'eval'}, []), ('import av\nfrom x_sched.perf_kit import video_roi', {'kind': 'eval'}, [])):
            with self.subTest(text, **said):
                self.assertEqual(self.find('python3 e.py', {'e.py': text}, **said)[1], expected)

    def test_work_for_the_cpu_while_the_job_has_a_gpu(self):
        rule, code = 'LINT_GPU_CPU_PHASE', {'e.py': 'ci = bootstrap_ci(x)'}
        for busy, expected in ((None, [[], [rule], []]), (0.3, [[rule], [], []]), (0.5, [[], [], []])):
            self.before = dict(gpu_busy=dict(p50=busy))
            with self.subTest(busy):
                self.assertEqual(self.find('python3 e.py', code), expected)
                self.assertEqual(self.find('python3 e.py', code, gpu_gib=0), [[], [], []])
                self.assertEqual(self.find('python3 e.py', code, cpu_phase_ok='it cannot be split'), [[], [], ['cpu_phase_ok']])
                self.assertEqual(self.find('python3 e.py', code, perf_lint_exempt='it cannot be split'), [[], [], ['cpu_phase_ok']])
        self.before = dict(gpu_busy=dict(p50=0.3))
        job, = jobs_of([dict(name='j', script='av.open(p)', header={'gpu_gib': 20})], header, str(self.root), {})
        found = perf_gate.Findings()
        lint.check(job, found, {})
        self.assertIn('Family measured GPU busy P50 is 30%. Split CPU work', found.problems[0])
        self.before = {}
        for text, found in (('av.open(p)', True), ('cv2.VideoCapture(p)', True), ('ProcessPoolExecutor(8)', True), ('ffmpeg -c:v libx264', True), ('for i in range(n_boot):', True), ('stats.permutation_test(a, b)', True),
                            ('for i in range(n):', False), ('# av.open(p)', False)):
            with self.subTest(text):
                self.assertEqual(self.find(text)[1], [rule] if found else [])

    def test_calls_that_could_be_one(self):
        rule = 'LINT_SERIAL_BATCH'
        for call, found in (('np.argsort(x)', True), ('roc_auc_score(y, x)', True), ('requests.post(u, x)', True), ('httpx.get(x)', True), ('client.chat.completions.create(m=x)', True), ('model(x[None])', True),
                            ('self.net(x.unsqueeze(0))', True), ('model(x.unsqueeze(1))', False), ('model(x.unsqueeze())', False), ('model(x.unsqueeze(d))', False), ('model(x.squeeze(0))', False), ('model(f(0))', False),
                            ('model(x[0])', False), ('model(x[i])', False), ('model(x)', False), ('tool(x[None])', False), ('tool.create(x)', False), ('await client.responses.create(x)', False)):
            loop = {'e.py': f'async def f(xs):\n  for x in xs:\n    {call}\n'}
            with self.subTest(call):
                self.assertEqual(self.find('python3 e.py', loop)[1], [rule] if found else [])
                self.assertEqual(self.find('python3 e.py', {'e.py': f'async def f(x):\n  {call}\n'})[1], [], 'once is all right')
        loop = {'e.py': 'for x in xs:\n    np.argsort(x)\n'}
        for code in ('while xs:\n    np.argsort(x)\n', 'for x in xs:\n    if x:\n        y = f(np.argsort(x))\n'):
            self.assertEqual(self.find('python3 e.py', {'e.py': code})[1], [rule])
        for code in ('for x in xs:\n    pass\nelse:\n    np.argsort(x)\n', 'for x in xs:\n    def f():\n        np.argsort(x)\n', 'for x in np.argsort(xs):\n    pass\n'):
            self.assertEqual(self.find('python3 e.py', {'e.py': code})[1], [])
        for said in ({'serial_ok': 'only three of them'}, {'perf_lint_exempt': 'only three of them'}):
            self.assertEqual(self.find('python3 e.py', loop, **said), [[], [], ['serial_ok']])
        self.assertEqual(self.find('python3 e.py', loop, gpu_gib=0)[1], [])
        self.assertEqual(self.find('python3 e.py', loop, gpu_gib=0, kind='cpu')[1], [rule])
        self.assertEqual(len(self.find('python3 e.py', {'e.py': 'for x in xs:\n' + '    np.argsort(x)\n' * 9})[1]), 4)
        for idle_s, expected in ((301, [[rule], [], []]), (300, [[], [rule], []])):
            self.before = dict(gpu_zero_tail_s=dict(p50=idle_s))
            self.assertEqual(self.find('python3 e.py', loop), expected)
            self.assertEqual(self.find('python3 e.py', loop, gpu_gib=0, kind='cpu'), [[], [rule], []])


def steps(*lines, before=()):
    """The code of a training loop that does this in each step."""
    return '\n'.join(['def train(loader, model, opt):', '  for epoch in range(3):', *(f'    {line}' for line in before), '    for step, batch in enumerate(loader):', *(f'      {line}' for line in lines), ''])


class TrainingStepTests(LintCase):
    learn, update = ('loss = model(batch).mean()', 'loss.backward()'), ('opt.step()',)

    def rules(self, code):
        compile(code, 'code', 'exec')
        return [rule for rule, _, _ in slow_training_steps(code)]

    def test_a_step_does_not_wait_for_the_gpu(self):
        for lines in (('v = loss.item()',), ('v = loss.tolist()',), ('if step % 50 == 0:', '  print(loss)', 'else:', '  v = loss.item()'), ('for mb in batch:', '  if step % 50 == 0:', '    print(loss.item())'), ('for mb in batch:', '  if a:', '    if step % 50 == 0:', '      print(loss.item())'),
                      ('if step % 2:', '  v = loss.item()'), ('if step % 2:', '  print(loss.item())'), ('if step % 50 == 1:', '  print(loss.item())'), ('if step % 1 == 0:', '  print(loss.item())'), ('if step % n == 0:', '  print(loss.item())'),
                      ('if step % 50 == 0:', '  v = loss.item()'), ('if step % 50 == 0:', '  print(loss.item())', '  opt.step()'), ('if step % 50 > 0:', '  print(loss.item())'),
                      ('if step // 50 == 0:', '  print(loss.item())'), ('if step % 50 == 0.5:', '  print(loss.item())'), ('if 5 == step % 50:', '  print(loss.item())'), ('if steps_to_log == 0:', '  print(loss.item())'), ('if loss.item() > 0:', '  pass'), ('while loss.item() > 0:', '  pass'), ('for v in loss.tolist():', '  pass'),
                      ('with autocast():', '  v = loss.item()'), ('with scope(loss.item()):', '  pass'), ('try:', '  v = loss.item()', 'finally:', '  pass'), ('try:', '  pass', 'except E:', '  v = loss.item()'),
                      ('try:', '  pass', 'except E:', '  pass', 'else:', '  v = loss.item()'), ('try:', '  pass', 'finally:', '  v = loss.item()')):
            with self.subTest(lines):
                self.assertEqual(self.rules(steps(*self.learn, *lines, *self.update)), ['inner_step_gpu_sync'])
                self.assertEqual(slow_training_steps(steps(*self.learn, *lines, *self.update), may_sync=True), [])
        for lines in (('if step % 50 == 0:', '  print(loss.item())'), ('if 0 == step % log_every:', '  log.info(loss.item())'), ('if is_log_step:', '  writer.add_scalar(loss.item())'), ('if step % 50 == 0 and rank == 0:', '  print(loss.item())'), ('if (step + 1) % args.log_interval == 0:', '  print(loss.item())'), ('if 0 == step % 50:', '  print(loss.item())'),
                      ('def report():', '  return loss.item()'), ('v = row.item("a")',), ('v = row.item(key="a")',), ('v = loss.detach()',)):
            with self.subTest(lines):
                self.assertEqual(self.rules(steps(*self.learn, *lines, *self.update)), [])
        self.assertIn('inner_step_gpu_sync', self.rules(steps(*self.learn, 'if step % 50 == 0:', '  print(loss.item())', '  other.backward()')))
        self.assertEqual(self.rules(steps('v = loss.item()')), [], 'this loop does not train')
        self.assertEqual(self.rules(steps('for mb in batch:', '  model(mb).backward()', 'v = loss.item()', *self.update)), ['inner_step_gpu_sync'], 'a step with parts of the batch')
        self.assertEqual(self.rules(steps(*self.learn, 'v = loss.item()')), ['inner_step_gpu_sync'], 'the optimizer is somewhere else')

    def test_a_step_goes_back_through_the_model_once(self):
        for lines, found in ((('other.backward()',), True), (('if a:', '  other.backward()', 'else:', '  third.backward()'), True), (('with autocast():', '  other.backward()'), True), (('scaler.scale(other).backward()',), True),
                             (('try:', '  other.backward()', 'except E:', '  pass'), True), (('try:', '  pass', 'except E:', '  other.backward()'), True), (('try:', '  pass', 'finally:', '  other.backward()'), True),
                             (('for mb in batch:', '  other.backward()'), False), (('with autocast():', '  for mb in batch:', '    other.backward()'), False), (('def f():', '  other.backward()'), False)):
            with self.subTest(lines):
                self.assertEqual(self.rules(steps(*self.learn, *lines, *self.update)), ['unfused_multi_backbone_backward'] if found else [])
        self.assertEqual(self.rules(steps('with autocast():', '  loss.backward()', *self.update)), [])
        self.assertEqual(self.rules(steps('if scaler:', '  scaler.scale(loss).backward()', 'else:', '  loss.backward()', *self.update)), [], 'only one of them happens')
        self.assertEqual(self.rules(steps('try:', '  loss.backward()', 'except E:', '  other.backward()', *self.update)), [], 'only one of them counts')
        for update, found in (('scaler.step(opt)', True), ('self.optimizer.step()', True), ('lr_sched.step()', False), ('scheduler.step()', False), ('env.step()', False), ('def f():\n        opt.step()', False)):
            with self.subTest(update):
                self.assertEqual(self.rules(steps(*self.learn, 'other.backward()', update)), ['unfused_multi_backbone_backward'] if found else [])
        self.assertIn('executes 3 standalone', slow_training_steps(steps(*self.learn, 'b.backward()', 'c.backward()', *self.update))[0][2])

    def test_a_model_gets_all_items_at_once(self):
        rule = 'per_item_module_or_fft_loop'
        for code, found in (('[torch.fft.rfft(x) for x in xs]', True), ('[fft.fft2(x) for x in xs]', True), ('[rfft(x) for x in xs]', False), ('[torch.fft.fftfreq(x) for x in xs]', False), ('{k: self.enc(v) for k, v in xs.items()}', True),
                            ('{self.enc(x) for x in xs}', True), ('list(self.enc(x) for x in xs)', True), ('[self.enc(x=x) for x in xs]', True), ('[self.enc(xs[0]) for x in xs]', True), ('[self.enc(y) for x in xs]', False),
                            ('[self.log(x) for x in xs]', False), ('[self._enc(x) for x in xs]', False), ('[self.helper(x) for x in xs]', False), ('[m.encoder(x) for x in xs]', True), ('[encoder(x) for x in xs]', True), ('[tool(x) for x in xs]', False),
                            ('[funcs[0](x) for x in xs]', False), ('[np.clean(x) for x in xs]', False), ('[m.rfft(x) for x in xs]', False), ('[x.fft.sum() for x in xs]', False), ('torch.fft.rfft(xs)', False)):
            with self.subTest(code):
                self.assertEqual(self.rules(f'class M:\n  def helper(self, x): pass\n  def run(self, xs):\n    y = {code}\n'), [rule] if found else [])
        for loop, body, found in (('for i in range(9)', 'y = self.enc(xs[i])', True), ('for x in xs', 'y = self.enc(x)', True), ('while xs', 'y = self.enc(xs.pop())', True), ('for i in range(9)', 'xs = self.enc(xs)', False),
                                  ('for x in xs', 'def f(): self.enc(x)', False)):
            with self.subTest(loop, body=body):
                code = 'class M:\n  def {}(self, xs):\n    {}:\n      {}\n'
                self.assertEqual([self.rules(code.format(name, loop, body)) for name in ('forward', 'run')], [[rule] if found else [], []])
        self.assertEqual(self.rules('def f(xs):\n  for x in xs:\n    pass\n  else:\n    y = [encoder(x) for x in xs]\n'), [rule])
        for lines, found in ((('for x in batch:', '  encoder(x)'), True), (('for x in batch:', '  def f():', '    encoder(x)'), False), (('for x in batch:', '  encoder(x).backward()'), False), (('for x in batch:', '  encoder(x)', '  opt.step()'), False), (('while xs:', '  encoder(batch)'), True),
                             (('for x in batch:', '  pass', 'else:', '  y = encoder(batch)'), False)):
            with self.subTest(lines):
                self.assertEqual(self.rules('\n'.join(['def f(loader):', '  for batch in loader:', *(f'    {line}' for line in lines)])), [rule] if found else [])
        self.assertEqual(self.rules(steps('spec = torch.fft.rfft(batch)', *self.learn, *self.update)), [])

    def test_where_it_is_and_who_may(self):
        code = steps(*self.learn, 'v = loss.item()', 'w = loss.item()', *self.update)
        self.assertEqual([line for _, line, _ in slow_training_steps(code)], [6], 'each rule is there once')
        self.assertEqual(slow_training_steps('not python'), [])
        for said, receipt, expected in (({'kind': 'train-large'}, '', ['inner_step_gpu_sync']), ({'kind': 'eval', 'gpu_gib': 0}, '', ['inner_step_gpu_sync']), ({'kind': 'cpu', 'gpu_gib': 0}, '', []),
                                        ({}, 'sync_guard: ZERO_SYNC_GUARD_OK', []), ({}, '# ZERO_SYNC_GUARD_OK\nsync_guard: false', ['inner_step_gpu_sync'])):
            with self.subTest(said, receipt=receipt):
                self.assertEqual(self.find('python3 t.py', {'t.py': code, 'r.md': receipt}, perf_receipt='r.md', **said)[0], expected)
        self.assertEqual(self.find('python3 t.py', {'t.py': code}, perf_lint_exempt='only to debug'), [[], [], ['perf_lint_exempt(inner_step_gpu_sync)']])


if __name__ == '__main__':
    unittest.main()
