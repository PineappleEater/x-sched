"""Tests for modular x_sched/agent_src and deterministic single-file agent.py bundler."""
from __future__ import annotations

import ast
import builtins
import dis
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

from x_sched.agent_src.core import Agent as SrcAgent
from x_sched.kernel import agent as BundledAgentModule

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_agent.py"
AGENT_BUNDLE = REPO_ROOT / "x_sched" / "kernel" / "agent.py"
AGENT_SRC_DIR = REPO_ROOT / "x_sched" / "agent_src"


class AgentBundleTests(unittest.TestCase):
    def test_build_agent_check_passes(self):
        proc = subprocess.run(
            [sys.executable, str(BUILD_SCRIPT), "--check"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("up to date", proc.stdout)

    def test_build_agent_check_detects_drift(self):
        with tempfile.TemporaryDirectory(prefix="xsched-agent-drift-") as td:
            fake_root = Path(td)
            shutil.copytree(AGENT_SRC_DIR, fake_root / "x_sched" / "agent_src")
            target = fake_root / "x_sched" / "kernel" / "agent.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(AGENT_BUNDLE, target)

            ok_proc = subprocess.run(
                [sys.executable, str(BUILD_SCRIPT), "--check", "--root", str(fake_root)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(ok_proc.returncode, 0, msg=ok_proc.stdout + ok_proc.stderr)

            target.write_text(target.read_text(encoding="utf-8") + "\n# manual drift\n", encoding="utf-8")
            bad_proc = subprocess.run(
                [sys.executable, str(BUILD_SCRIPT), "--check", "--root", str(fake_root)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(bad_proc.returncode, 0, msg="Expected --check to fail on drifted agent.py")
            self.assertIn("OUT OF DATE", bad_proc.stdout)

    def test_build_refuses_parts_that_do_not_fit_into_one_file(self):
        def build(name, old, new):
            with tempfile.TemporaryDirectory(prefix="xsched-agent-parts-") as td:
                parts = Path(td) / "x_sched" / "agent_src"
                shutil.copytree(AGENT_SRC_DIR, parts)
                text = (parts / name).read_text(encoding="utf-8") if (parts / name).exists() else ""
                self.assertIn(old, text)
                (parts / name).write_text(text.replace(old, new, 1) if old else text + new, encoding="utf-8")
                proc = subprocess.run([sys.executable, str(BUILD_SCRIPT), "--check", "--root", td], capture_output=True, text=True, timeout=30)
                self.assertNotEqual(proc.returncode, 0)
                return proc.stderr.strip().splitlines()[-1]

        self.assertIn("fsha is defined in files.py and in hub_client.py", build("hub_client.py", "", "\ndef fsha(path):\n    return path\n"))
        self.assertIn("parts that import each other: core -> hub_client -> core", build("hub_client.py", "import json\n", "import json\nfrom .core import Agent\n"))
        self.assertIn("no part of the agent imports extra", build("extra.py", "", "X = 1\n"))
        self.assertIn("without `as`", build("files.py", "import json\n", "import json as j\n"))
        self.assertIn("requests is not in the standard library", build("files.py", "import json\n", "import json\nimport requests\n"))
        self.assertIn("the standard library and other parts", build("files.py", "import json\n", "import json\nfrom ..kernel import schema\n"))

    def test_bundle_header_and_zero_xsched_or_relative_imports(self):
        text = AGENT_BUNDLE.read_text(encoding="utf-8")
        lines = text.splitlines()
        self.assertEqual(lines[0], "#!/usr/bin/env python3")
        self.assertIn("# GENERATED FROM x_sched/agent_src/", lines[1])

        tree = ast.parse(text, filename=str(AGENT_BUNDLE))
        stdlib = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertNotEqual(top, "x_sched", f"agent.py imports {alias.name}")
                    if stdlib:
                        self.assertIn(top, stdlib, f"agent.py imports non-stdlib module {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, f"agent.py contains relative import at line {node.lineno}")
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                self.assertNotEqual(top, "x_sched", f"agent.py imports from {mod}")
                if stdlib and top:
                    self.assertIn(top, stdlib, f"agent.py imports non-stdlib module from {mod}")

    def test_standalone_execution_and_import_outside_repo(self):
        with tempfile.TemporaryDirectory(prefix="xsched-standalone-") as td:
            standalone = Path(td) / "standalone_agent.py"
            shutil.copy2(AGENT_BUNDLE, standalone)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

            help_proc = subprocess.run(
                [sys.executable, "-I", "-S", str(standalone), "--help"],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(help_proc.returncode, 0, msg=help_proc.stdout + help_proc.stderr)
            self.assertIn("usage:", help_proc.stdout.lower())

            import_code = (
                "import importlib.util, sys\n"
                "assert 'x_sched' not in sys.modules\n"
                "try:\n"
                "    import x_sched\n"
                "    raise AssertionError('x_sched should not be importable in isolated mode')\n"
                "except ModuleNotFoundError:\n"
                "    pass\n"
                f"spec = importlib.util.spec_from_file_location('standalone_agent', {str(standalone)!r})\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                "assert hasattr(mod, 'Agent') and hasattr(mod, 'Client') and hasattr(mod, 'fsha')\n"
                "sig = mod.sign(b'k', 'GET', '/v1/poll', b'', '123')\n"
                "assert len(sig) == 64\n"
                "print('STANDALONE_OK')\n"
            )
            imp_proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", import_code],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(imp_proc.returncode, 0, msg=imp_proc.stdout + imp_proc.stderr)
            self.assertIn("STANDALONE_OK", imp_proc.stdout)

    def test_agent_src_modules_import_every_name_they_use(self):
        def used_globals(code):
            for ins in dis.get_instructions(code):
                if ins.opname == "LOAD_GLOBAL":
                    yield ins.argval
            for const in code.co_consts:
                if isinstance(const, types.CodeType):
                    yield from used_globals(const)

        for path in sorted(AGENT_SRC_DIR.glob("*.py")):
            module = importlib.import_module("x_sched.agent_src" if path.stem == "__init__" else f"x_sched.agent_src.{path.stem}")
            code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
            missing = {n for n in used_globals(code) if n not in vars(module) and not hasattr(builtins, n)}
            self.assertEqual(missing, set(), f"{path.name} relies on names only the bundled agent.py provides")

    def test_bundled_agent_matches_agent_src_surface(self):
        src_attrs = {a for a in dir(SrcAgent) if not a.startswith("__")}
        bundled_attrs = {a for a in dir(BundledAgentModule.Agent) if not a.startswith("__")}
        self.assertEqual(src_attrs, bundled_attrs)
        self.assertTrue(callable(BundledAgentModule.fsha))
        self.assertTrue(callable(BundledAgentModule._read_proc))
        self.assertEqual(
            BundledAgentModule.sign(b"secret", "POST", "/v1/poll", b"{}", "100"),
            BundledAgentModule.sign(b"secret", "POST", "/v1/poll", b"{}", "100"),
        )

    def test_nvidia_smi_empty_exe_fallback_no_permission_error(self):
        from unittest import mock

        with tempfile.TemporaryDirectory(prefix="xsched-nosmi-") as td:
            key = Path(td) / "k.key"
            key.write_text("secret\n", encoding="utf-8")
            cfg = Path(td) / "agent.json"
            cfg.write_text(
                '{"host":"cpu-node","id":"cpu-node","hub":"http://127.0.0.1:1","key_file":"'
                + str(key)
                + '","root":"'
                + td
                + '","work":"'
                + td
                + '","gpu_source":"nvidia-smi:"}',
                encoding="utf-8",
            )
            ag = BundledAgentModule.Agent(str(cfg))
            with mock.patch.object(BundledAgentModule.shutil, "which", return_value=None):
                self.assertEqual(ag.gpu_state(), {})
                self.assertEqual(ag._gpu_basic(), ([], {}))
                self.assertEqual(ag._gproc({"GPU-0": "0"}), {})


if __name__ == "__main__":
    unittest.main()
