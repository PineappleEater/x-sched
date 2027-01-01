"""Folders for tests. `from support.home import setUpModule  # noqa: F401` keeps a module out of the ~/.xkernel of whoever runs it."""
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


def new_folder(case: unittest.TestCase) -> str:
    """An empty directory, which is gone after the test."""
    folder = tempfile.TemporaryDirectory()
    case.addCleanup(folder.cleanup)
    return folder.name
