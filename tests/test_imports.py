"""No module may depend on what was imported before it: two modules that import each other fail only for those who import them in the wrong order."""
import os
import subprocess
import sys
import unittest

import x_sched

PACKAGE = os.path.dirname(x_sched.__file__)
OPTIONAL = {'cv2', 'numpy', 'torch'}        # perf_kit: copied into projects that have them
CHECK = '''
import importlib, sys
for name in sys.argv[1:]:
    for m in [m for m in sys.modules if m.partition('.')[0] == 'x_sched']:
        del sys.modules[m]
    try:
        importlib.import_module(name)
    except ImportError as e:
        print(name, e.name, e, sep='|')
'''


def modules():
    for folder, _, files in os.walk(PACKAGE):
        rel = os.path.relpath(folder, os.path.dirname(PACKAGE)).replace(os.sep, '.')
        if not rel.startswith('x_sched.agent_src'):        # the sources of kernel/agent.py, which are not modules
            yield from (f'{rel}.{f[:-3]}' for f in files if f.endswith('.py') and f not in ('__init__.py', '__main__.py'))


class ImportTests(unittest.TestCase):
    def test_every_module_can_be_the_first_one(self):
        names = sorted(modules())
        self.assertGreater(len(names), 90)
        r = subprocess.run([sys.executable, '-c', CHECK, *names], cwd=os.path.dirname(PACKAGE), capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        broken = [x for x in r.stdout.splitlines() if x.split('|')[1] not in OPTIONAL]
        self.assertEqual(broken, [])


if __name__ == '__main__':
    unittest.main()
