"""Keep a test module out of the ~/.xkernel of whoever runs the tests: `from own_home import setUpModule  # noqa: F401`."""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock


def setUpModule() -> None:
    home = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(home.cleanup)
    env = mock.patch.dict(os.environ, HOME=home.name)
    env.start()
    unittest.addModuleCleanup(env.stop)
