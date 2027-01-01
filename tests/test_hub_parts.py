"""The class Hub is spread over several files. These tests keep the parts apart (docs/architecture.md, section 3)."""
import ast
import collections
import glob
import os
import unittest

from x_sched.kernel import hub

KERNEL = os.path.dirname(hub.__file__)


class HubPartsTests(unittest.TestCase):
    def test_no_two_parts_define_the_same_name(self):
        where = collections.defaultdict(list)
        for cls in hub.Hub.__mro__[:-1]:
            for name in vars(cls):
                if not name.startswith('__') or name == '__init__':
                    where[name].append(cls.__name__)
        self.assertGreater(len(where), 150)
        self.assertEqual({k: v for k, v in where.items() if len(v) > 1}, {}, 'one of them would silently replace the other')

    def test_no_part_imports_the_hub(self):
        parts = glob.glob(os.path.join(KERNEL, 'hub_*.py'))
        self.assertGreater(len(parts), 15)
        for path in parts:
            with open(path, encoding='utf-8') as f:
                tree = ast.parse(f.read())
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    self.assertFalse(n.module == 'hub' or n.module is None and any(a.name == 'hub' for a in n.names), os.path.basename(path))


if __name__ == '__main__':
    unittest.main()
