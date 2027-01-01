"""A job on Colab from start to end. A directory stands for the machine, and the programs that go there run on this computer."""
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from support import fake_rclone
from support.agents import bare_agent
from support.home import new_folder
from support.wait import wait_until

from x_sched.kernel import colab, colab_bundle, colab_vm

ROOT = Path(__file__).resolve().parents[1]

BRIDGE = '''
import os, shutil, subprocess, sys
from pathlib import Path
VM = Path(os.environ['PRETEND_VM'])


class ColabBackend:
    def __init__(self, workspace):
        pass

    def upload(self, name, src, dst):
        shutil.copy(src, VM / dst.lstrip('/'))

    def download(self, name, src, dst, optional=False, timeout=None, retries=None):
        src = VM / src.lstrip('/')
        if not src.is_file() and optional:
            return False
        shutil.copy(src, dst)
        return True

    def execute(self, name, path, timeout):
        text = Path(path).read_text().replace('/content', str(VM / 'content')).replace('time.sleep(10)', 'time.sleep(.1)')
        subprocess.run([sys.executable, '-c', text], check=True, timeout=timeout)
'''

REQUESTS = '''
import os, time
from pathlib import Path


class Answer:
    def __init__(self, path):
        self.path = path

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.path.read_bytes()


def get(url, headers, **how):
    """A file of $FAKE_DRIVE, with the id that fake_rclone made for it."""
    assert headers == {'Authorization': 'Bearer OLD'}, headers
    path, = Path(os.environ['FAKE_DRIVE']).rglob(url.split('/files/id-of-')[1].split('?')[0])
    with open(os.environ['FAKE_DRIVE'] + '.sent', 'a') as f:
        f.write(path.name + ' ')
    while os.path.exists(os.environ['FAKE_DRIVE'] + '.hold'):
        time.sleep(.05)
    return Answer(path)
'''

SAMPLE_VLLM_LOG = """
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371]   File "/content/xk/qwen3_tc_reasoning.py", line 10, in <module>
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371]     from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
(APIServer pid=17414) ERROR 12-30 11:37:40 [abs_reasoning_parsers.py:371] ModuleNotFoundError: No module named 'vllm.reasoning.qwen3_reasoning_parser'
(APIServer pid=17414)   File "/content/envs/vllm/vllm/reasoning/abs_reasoning_parsers.py", line 245, in get_reasoning_parser
(APIServer pid=17414)     raise KeyError(
(APIServer pid=17414) KeyError: "Reasoning parser 'qwen3_tc' not found. Available parsers: qwen3"
"""


class ColabJobTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory(prefix='xs-colab-', ignore_cleanup_errors=True)
        self.addCleanup(td.cleanup)
        self.dir = Path(os.path.realpath(td.name))
        self.work, self.vm, self.state = (self.dir / d for d in ('work', 'vm', 'state/colab'))
        for d in (self.work, self.vm, self.state, self.dir / 'bridge'):
            d.mkdir(parents=True)
        (self.dir / 'bridge/colab_bridge.py').write_text(BRIDGE)
        (self.state / 'sessions.json').write_text(json.dumps({'0': dict(session='s0', gpu='L4', stage='up', started=time.time(), last_busy=0)}))
        self.env = {**os.environ, 'PYTHONPATH': f"{self.dir / 'bridge'}{os.pathsep}{ROOT}", 'PRETEND_VM': str(self.vm), 'XK_COLAB_DIR': str(self.state),
                    'XK_STATE_DIR': str(self.dir / 'state'), 'XK_CLUSTER_CONFIG': 'none', 'HOME': str(self.dir), 'XP_WORK': str(self.work),
                    'CUDA_VISIBLE_DEVICES': '0', 'XK_TASK': 'job', 'XP_GPU_GIB': '8', 'XK_EST_S': '60', 'PYTHONDONTWRITEBYTECODE': '1'}
        self.attempts = 0

    def start(self, script, **env):
        self.attempts += 1
        path = self.dir / 'job.sh'
        path.write_text(textwrap.dedent(script))
        return subprocess.Popen([sys.executable, '-u', '-c', 'import sys; from x_sched.kernel import colab; sys.exit(colab.run(sys.argv[1], poll_s=.2))', str(path)],
                                cwd=self.work, env={**self.env, 'XK_ATTEMPT': f'job~{self.attempts}', **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def finish(self, p):
        out, _ = p.communicate(timeout=60)
        return p.returncode, out

    def run_job(self, script, **env):
        return self.finish(self.start(script, **env))

    def test_inputs_go_there_and_results_come_back(self):
        (self.work / 'data').mkdir()
        (self.work / 'data/in.txt').write_text('7\n')
        rc, out = self.run_job("""\
            # needs_files=data/in.txt
            # outputs=out/*.json
            mkdir -p out; printf '{"x": %s}' $(cat data/in.txt) > out/r.json; echo more > out/log.txt; echo "task $XK_TASK on $XP_GPU_GIB GiB"
            """)
        self.assertEqual(rc, 0, out)
        self.assertIn('task job on 8 GiB', out)
        self.assertEqual((self.work / 'out/r.json').read_text(), '{"x": 7}')
        self.assertFalse((self.work / 'out/log.txt').exists(), 'only what # outputs= names comes back')
        made = json.loads((self.state / 'outputs/job.json').read_text())
        self.assertEqual((made['outputs'], made['auto']), (['out/r.json'], False))
        left = json.loads((self.state / 'sessions.json').read_text())['0']
        self.assertEqual((left['drivers'], left['job'], left['jobs']), ({}, None, ['job']))

    def test_without_outputs_every_new_file_comes_back(self):
        (self.work / 'conf.txt').write_text('mine')
        rc, out = self.run_job("""\
            # needs_files=conf.txt
            echo changed > conf.txt; mkdir -p runs/a; echo 1 > runs/a/m.csv; echo 2 > notes.txt
            """)
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.work / 'conf.txt').read_text(), 'mine', 'an input is not replaced')
        self.assertEqual(((self.work / 'runs/a/m.csv').read_text(), (self.work / 'notes.txt').read_text()), ('1\n', '2\n'))
        self.assertEqual(json.loads((self.state / 'outputs/job.json').read_text())['outputs'], ['notes.txt', 'runs'])

    def test_data_that_is_on_drive(self):
        """Each of `# needs=` is a directory with the same name and variable as on other nodes."""
        drive = self.dir / 'drive'
        (drive / 'mydata').mkdir(parents=True)
        for name, mode, files in (('images.tar.gz', 'w:gz', ('images/a.txt', 'images/b/c.txt')), ('masks.tar', 'w', ('d.txt', 'e/f.txt'))):         # with and without a directory of its own
            with tarfile.open(drive / 'mydata' / name, mode) as packed:
                for file in files:
                    row = tarfile.TarInfo(file)
                    row.size = len(file) + 1
                    packed.addfile(row, io.BytesIO(f'{file}\n'.encode()))
        (drive / 'mydata/model.pt').write_text('weights\n')
        (self.dir / 'bridge/requests.py').write_text(REQUESTS)
        program, conf = fake_rclone.install(self.dir, 50)
        env = dict(XK_RCLONE=program, XK_RCLONE_CONF=conf, FAKE_DRIVE=str(drive), XK_STAGE_PATHS=json.dumps({'images-v2': 'data/images', 'masks': 'data/masks', 'model': 'data/model'}),
                   XK_DRIVE_INPUTS='mydata/images.tar.gz:data/images,mydata/masks.tar:data/masks,mydata/model.pt:data/model')
        for _ in range(2):
            rc, out = self.run_job("""\
                # outputs=seen.txt
                (cd data; find . -type f | sort) > seen.txt
                cat "$XK_STAGE_IMAGES_V2/a.txt" "$XK_STAGE_MASKS/e/f.txt" "$XK_STAGE_MODEL/model.pt" >> seen.txt
                python3 -c 'import json, os; print(*(os.path.relpath(p, os.environ["XP_DATA"]) for p in json.loads(os.environ["XK_STAGE_PATHS"]).values()))' >> seen.txt
                """, **env)
            self.assertEqual(rc, 0, out)
            self.assertEqual((self.work / 'seen.txt').read_text().split(), ['./images/a.txt', './images/b/c.txt', './masks/d.txt', './masks/e/f.txt', './model/model.pt',
                                                                            'images/a.txt', 'e/f.txt', 'weights', 'images', 'masks', 'model'])
        self.assertCountEqual(Path(f'{drive}.sent').read_text().split(), ['images.tar.gz', 'masks.tar', 'model.pt'], 'the second job finds them on the machine')

    def test_a_failure_keeps_its_exit_code_and_says_why(self):
        rc, out = self.run_job("""\
            echo half > part.txt
            python3 -c 'import no_such_module'
            exit 3
            """)
        self.assertEqual(rc, 3, out)
        self.assertIn("failure summary rc=3: ModuleNotFoundError: No module named 'no_such_module'", out)
        self.assertTrue((self.work / 'part.txt').exists())
        rc, out = self.run_job('# outputs=never.txt\ntrue\n')
        self.assertEqual(rc, 0, out)
        rc, out = self.run_job('# outputs=never.txt\nexit 4\n')
        self.assertEqual(rc, 4, out)
        self.assertIn('missing outputs: never.txt', out)

    def test_what_cannot_start(self):
        self.assertEqual(self.run_job('# needs_files=gone.csv\ntrue\n')[0], 2)
        self.assertEqual(self.run_job('# outputs=../up\ntrue\n')[0], 2)
        self.assertEqual(self.run_job('# env=torch\ntrue\n')[0], 79, 'no recipe for this environment')
        self.assertEqual(self.run_job('true\n', CUDA_VISIBLE_DEVICES='1')[0], 75, 'this machine is not up')

    def test_a_stopped_job_stops_there_too(self):
        p = self.start("""\
            trap 'echo stopped > {}; exit 1' TERM
            echo up > here; for i in $(seq 300); do sleep .1; done
            """.format(self.dir / 'stopped'))
        wait_until((self.vm / 'content/xk/job~1/work/here').exists)
        p.send_signal(signal.SIGTERM)
        rc, out = self.finish(p)
        self.assertEqual(rc, 143, out)
        wait_until((self.dir / 'stopped').exists)

    def test_a_job_that_is_stopped_before_it_begins_does_not_begin(self):
        drive, hold = self.dir / 'drive', self.dir / 'drive.hold'
        drive.mkdir()
        (drive / 'model.pt').write_text('weights')
        hold.touch()
        (self.dir / 'bridge/requests.py').write_text(REQUESTS)
        program, conf = fake_rclone.install(self.dir, 50)
        p = self.start('touch {}\n'.format(self.dir / 'began'), XK_RCLONE=program, XK_RCLONE_CONF=conf, FAKE_DRIVE=str(drive), XK_DRIVE_INPUTS='model.pt:data/model')
        wait_until((self.dir / 'drive.sent').exists)
        p.send_signal(signal.SIGTERM)
        self.assertEqual(self.finish(p)[0], 143)
        hold.unlink()
        there = self.vm / 'content/xk/job~1'
        wait_until(lambda: json.loads((there / 'status.json').read_text())['state'] == 'done')
        self.assertEqual(json.loads((there / 'status.json').read_text())['rc'], 143)
        self.assertEqual([(there / 'drive.token').exists(), (self.dir / 'began').exists()], [False, False])


class DownloadTests(unittest.TestCase):
    def test_download_optional_handles_timeout_and_legacy_signature(self):
        class TimeoutBe:
            def download(self, name, src, dst, optional=False, timeout=None, retries=None):
                raise RuntimeError('cli-download-timeout')

        class LegacyBe:
            def __init__(self):
                self.calls = []

            def download(self, name, src, dst, optional=False):
                self.calls.append((name, src, optional))
                Path(dst).write_text('{"state":"running"}')
                return True

        td = new_folder(self)
        dst = Path(td) / 'status.json'
        self.assertFalse(colab._download_optional(TimeoutBe(), 's1', '/r/status.json', dst, timeout=60, label='status.json'))
        leg = LegacyBe()
        self.assertTrue(colab._download_optional(leg, 's1', '/r/status.json', dst, timeout=60, retries=1, label='status.json'))
        self.assertEqual(leg.calls, [('s1', '/r/status.json', True)])

    def test_classify_artifact_fetch_rc(self):
        self.assertEqual(colab._classify_artifact_fetch_rc(0, 'OperationError: cli-download-timeout'), 75)
        self.assertEqual(colab._classify_artifact_fetch_rc(0, 'sha256 mismatch'), 1)
        self.assertEqual(colab._classify_artifact_fetch_rc(1, 'OperationError: cli-download-timeout'), 1)


class FailureTests(unittest.TestCase):
    def test_extract_first_error_prioritizes_root_import_over_secondary_keyerror(self):
        first, last = colab.extract_first_error_summary(SAMPLE_VLLM_LOG)
        self.assertEqual(first, "ModuleNotFoundError: No module named 'vllm.reasoning.qwen3_reasoning_parser'")
        self.assertIn("KeyError:", last)
        self.assertIn("qwen3_tc", last)

    def test_retain_failure_log_skips_colab_timing_json_for_last_line_and_excerpt(self):
        td = new_folder(self)
        a = bare_agent(root=td, work=td, host='colab')
        timing_json = '[colab] timing ' + ('{"x": "' + 'a' * 900 + '"}')
        log_text = SAMPLE_VLLM_LOG.strip() + '\n' + timing_json + '\n'
        a.job_log_tail = lambda j, nbytes=16384: log_text
        saved, excerpt, last_line, _ = a.retain_failure_log({'attempt': 't1~1', 'name': 't1', 't0': 1.0}, 1, '')
        self.assertTrue(Path(saved).is_file())
        self.assertNotIn('[colab] timing ', last_line)
        self.assertNotIn('[colab] timing ', excerpt)
        self.assertIn("KeyError:", last_line)
        self.assertIn("ModuleNotFoundError:", excerpt)

    def test_timing_records_are_skipped_whatever_language_their_label_is_in(self):
        for label in ('timing', '\u8ba1\u65f6'):
            record = f'[colab] {label} ' + '{"note": "ValueError: not the real failure"}'
            log_text = 'RuntimeError: real failure\n' + record + '\n'
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                self.assertEqual(colab.extract_first_error_summary(log_text),
                                 ('RuntimeError: real failure', 'RuntimeError: real failure'))
                a = bare_agent()
                a.root = a.work = td
                a.host = 'colab'
                a.job_log_tail = lambda j, nbytes=16384: log_text
                _, excerpt, last_line, _ = a.retain_failure_log({'attempt': 't2~1', 'name': 't2', 't0': 1.0}, 1, '')
                self.assertEqual(last_line, 'RuntimeError: real failure')
                self.assertNotIn('ValueError', excerpt)

    def test_what_x_sched_says_is_not_the_reason(self):
        note = '[x-sched] No code came with this job. It uses the files that are in /w/p.\n'
        for log, reason in ((note, ''), (note + 'killed\n', 'killed'), ('done\n' + note, 'done'),
                            ('/h/.xkernel/agent-a/scripts/t3~1.sh: line 2: foo: command not found\n', 'foo: command not found')):
            with self.subTest(log), tempfile.TemporaryDirectory() as td:
                a = bare_agent(root=td, work=td, host='node', job_log_tail=lambda j, nbytes=16384: log)
                self.assertEqual(a.retain_failure_log({'attempt': 't3~1', 'name': 't3', 't0': 1.0}, 1, '')[2], reason)


class ResultTests(unittest.TestCase):
    def test_result_download_timeout_is_at_least_600s_and_scales(self):
        self.assertEqual(colab.result_download_timeout(0), 600)
        self.assertEqual(colab.result_download_timeout(12 * 1024 * 1024), 600)
        self.assertGreater(colab.result_download_timeout(200 * 1024 * 1024), 600)
        self.assertLessEqual(colab.result_download_timeout(10 * 1024 ** 3), 1800)

    def test_sup_uses_gzip_archive_and_cleans_up_job_process_group(self):
        self.assertIn("result.tar.gz", colab_vm.SUP)
        self.assertIn("'w:gz',compresslevel=1", colab_vm.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGTERM)", colab_vm.SUP)
        self.assertIn("os.killpg(p.pid,_sig.SIGKILL)", colab_vm.SUP)

    def test_refresh_extracted_mtimes_clamps_old_fixture_timestamps(self):
        td = new_folder(self)
        src = Path(td) / 'src'
        dst = Path(td) / 'dst'
        src.mkdir()
        dst.mkdir()
        old_f = src / 'fixture.json'
        new_f = src / 'summary.json'
        old_f.write_text('{"a": 1}')
        new_f.write_text('{"ok": true}')
        stale_pre = dst / 'out' / 'stale_unrelated.txt'
        stale_pre.parent.mkdir(parents=True, exist_ok=True)
        stale_pre.write_text('leftover')
        now_ts = time.time()
        old_ts = now_ts - 7200.0
        os.utime(old_f, (old_ts, old_ts))
        os.utime(stale_pre, (old_ts, old_ts))
        arc = Path(td) / 'result.tar.gz'
        with tarfile.open(arc, 'w:gz') as tf:
            tf.add(old_f, arcname='out/fixture.json')
            tf.add(new_f, arcname='out/summary.json')
        with tarfile.open(arc, 'r:*') as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            tf.extractall(dst, members=members, filter='data')
        self.assertLess((dst / 'out/fixture.json').stat().st_mtime, now_ts - 3600.0)
        updated = colab_bundle._refresh_extracted_mtimes(dst, members, floor_ts=now_ts - 10.0)
        self.assertEqual(updated, 1)
        self.assertGreaterEqual((dst / 'out/fixture.json').stat().st_mtime, now_ts - 10.0)
        self.assertGreaterEqual((dst / 'out/summary.json').stat().st_mtime, now_ts - 10.0)
        self.assertLess(stale_pre.stat().st_mtime, now_ts - 3600.0)
