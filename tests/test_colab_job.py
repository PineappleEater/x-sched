"""A job on Colab from start to end. A directory stands for the machine, and the programs that go there run on this computer."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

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
                    'CUDA_VISIBLE_DEVICES': '0', 'XK_ATTEMPT': 'job~1', 'XK_TASK': 'job', 'XP_GPU_GIB': '8', 'XK_EST_S': '60', 'PYTHONDONTWRITEBYTECODE': '1'}

    def start(self, script, **env):
        path = self.dir / 'job.sh'
        path.write_text(textwrap.dedent(script))
        return subprocess.Popen([sys.executable, '-u', '-c', 'import sys; from x_sched.kernel import colab; sys.exit(colab.run(sys.argv[1], poll_s=.2))', str(path)],
                                cwd=self.work, env={**self.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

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
        end = time.time() + 30
        while time.time() < end and not (self.vm / 'content/xk/job~1/work/here').exists():
            time.sleep(.05)
        p.send_signal(signal.SIGTERM)
        rc, out = self.finish(p)
        self.assertEqual(rc, 143, out)
        while time.time() < end and not (self.dir / 'stopped').exists():
            time.sleep(.05)
        self.assertTrue((self.dir / 'stopped').exists())


if __name__ == '__main__':
    unittest.main()
